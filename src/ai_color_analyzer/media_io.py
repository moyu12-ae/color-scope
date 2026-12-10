"""Unified full-resolution, wide-gamut ACES AP0 camera RAW & 16-bit TIFF/raster media I/O."""

from __future__ import annotations

import base64
import io
import struct
from pathlib import Path
from typing import Any

import numpy as np
import rawpy
from PIL import Image, ImageOps

from .color_math import (
    _AP0_TO_LINEAR_SRGB,
    _SRGB_TO_XYZ,
    VALID_COLOR_SPACES,
    convert_color_space,
    detect_space_from_icc,
    xyz_to_xy_uv,
)

RAW_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".3fr",
        ".arw",
        ".cr2",
        ".cr3",
        ".dcr",
        ".dng",
        ".erf",
        ".fff",
        ".iiq",
        ".kdc",
        ".mef",
        ".mos",
        ".mrw",
        ".nef",
        ".nrw",
        ".orf",
        ".pef",
        ".raf",
        ".raw",
        ".rw2",
        ".rwl",
        ".sr2",
        ".srf",
        ".srw",
        ".x3f",
    }
)

_RAW_HIGHLIGHT_MODES = {
    "blend": rawpy.HighlightMode.Blend,
    "clip": rawpy.HighlightMode.Clip,
    "ignore": rawpy.HighlightMode.Ignore,
    "headroom": rawpy.HighlightMode.Ignore,
}

# Single-slot cache for decoded linear ACES AP0 RAW float32 arrays + stats
_RAW_CACHE: dict[tuple[str, int, int, str], tuple[np.ndarray, dict[str, Any]]] = {}


def is_raw_file(path: str | Path) -> bool:
    """Return True if file extension is a supported camera RAW format."""
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def clear_raw_cache() -> None:
    """Clear the cached decoded RAW array to free memory."""
    _RAW_CACHE.clear()


def _downsample_float_rgb(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Area/bilinear-like float downsampling without dropping float precision."""
    h, w, _ = arr.shape
    if max_dim <= 0 or max(h, w) <= max_dim:
        return arr
    scale = max_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    channels = []
    for c in range(3):
        ch_img = Image.fromarray(arr[..., c].astype(np.float32), mode="F")
        ch_resized = ch_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        channels.append(np.asarray(ch_resized, dtype=arr.dtype))
    return np.stack(channels, axis=-1)


def _decode_raw_aces_ap0(
    p: Path,
    *,
    raw_highlight_mode: str = "blend",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode camera RAW to linear ACES AP0 float32 preserving wide-gamut & optional +2 EV headroom."""
    if raw_highlight_mode not in _RAW_HIGHLIGHT_MODES:
        raise ValueError(
            f"Unsupported raw_highlight_mode={raw_highlight_mode!r}; choose from {tuple(_RAW_HIGHLIGHT_MODES)}"
        )

    st = p.stat()
    resolved = str(p.resolve())
    cache_key = (resolved, st.st_mtime_ns, st.st_size, raw_highlight_mode)
    use_cache = st.st_size >= 65536
    if use_cache and cache_key in _RAW_CACHE:
        return _RAW_CACHE[cache_key]

    hm = _RAW_HIGHLIGHT_MODES[raw_highlight_mode]
    is_headroom = raw_highlight_mode == "headroom"
    bright_scale = 0.25 if is_headroom else 1.0
    post_kwargs: dict[str, Any] = {
        "use_camera_wb": True,
        "no_auto_bright": True,
        "output_bps": 16,
        "output_color": rawpy.ColorSpace.ACES,
        "gamma": (1, 1),
        "highlight_mode": hm,
    }
    if is_headroom:
        # Allocate 2 EV highlight headroom inside 16-bit demosaic output before scaling back to float32
        post_kwargs["bright"] = bright_scale

    with rawpy.imread(str(p)) as raw:
        rgb16 = raw.postprocess(**post_kwargs)

    inv_scale = float(1.0 / (65535.0 * bright_scale))
    ap0_f32 = rgb16.astype(np.float32) * np.float32(inv_scale)

    # Estimate wide-gamut, highlight headroom, and true native ACES AP0 CIE 1931 xy via fast stride sample
    flat = ap0_f32.reshape(-1, 3)
    step = max(1, len(flat) // 250_000)
    sample_ap0 = flat[::step]
    sample_lin709 = sample_ap0 @ _AP0_TO_LINEAR_SRGB.astype(np.float32).T
    oob_mask = (np.min(sample_lin709, axis=1) < -0.001) | (np.max(sample_lin709, axis=1) > 1.001)
    oob_pct = round(float(np.mean(oob_mask) * 100.0), 2)
    headroom_pct = round(float(np.mean(np.max(sample_ap0, axis=1) > 1.001) * 100.0), 3)
    peak_linear = round(float(np.max(ap0_f32)), 4)

    xyz_s = np.maximum(sample_lin709, 0.0) @ _SRGB_TO_XYZ.astype(np.float32).T
    cx, cy, _, _ = xyz_to_xy_uv(xyz_s)
    Y = xyz_s[..., 1]
    sum_Y = float(np.sum(Y))
    if sum_Y > 1e-8:
        raw_xy = [round(float(np.sum(cx * Y) / sum_Y), 5), round(float(np.sum(cy * Y) / sum_Y), 5)]
    else:
        raw_xy = [0.31271, 0.32902]

    raw_stats: dict[str, Any] = {
        "out_of_srgb_gamut_pct": oob_pct,
        "headroom_pixels_pct": headroom_pct,
        "raw_peak_linear": peak_linear,
        "raw_cie1931_xy": raw_xy,
    }

    if use_cache:
        _RAW_CACHE.clear()
        _RAW_CACHE[cache_key] = (ap0_f32, raw_stats)
    return ap0_f32, raw_stats


def _write_rgb16_tiff(
    path: Path,
    rgb_u16: np.ndarray,
    *,
    icc_profile: bytes | None = None,
) -> None:
    """Write standard uncompressed 16-bit little-endian baseline RGB TIFF with optional ICC profile (tag 34675)."""
    h, w, c = rgb_u16.shape
    if c != 3:
        raise ValueError(f"Expected 3-channel RGB array, got shape {rgb_u16.shape}")
    raw = np.ascontiguousarray(rgb_u16, dtype="<u2").tobytes()
    has_icc = bool(icc_profile)
    icc_bytes = icc_profile or b""
    icc_pad = (4 - (len(icc_bytes) % 4)) % 4 if has_icc else 0

    ifd_start = 8
    n_ent = 13 if has_icc else 12
    extra_start = ifd_start + 2 + n_ent * 12 + 4
    bps_offset = extra_start
    xres_offset = extra_start + 6
    yres_offset = extra_start + 14
    icc_offset = extra_start + 22
    data_offset = icc_offset + len(icc_bytes) + icc_pad
    entries = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 3, bps_offset),
        (259, 3, 1, 1),
        (262, 3, 1, 2),
        (273, 4, 1, data_offset),
        (277, 3, 1, 3),
        (278, 4, 1, h),
        (279, 4, 1, len(raw)),
        (282, 5, 1, xres_offset),
        (283, 5, 1, yres_offset),
        (296, 3, 1, 2),
    ]
    if has_icc:
        entries.append((34675, 7, len(icc_bytes), icc_offset))

    buf = bytearray(struct.pack("<2sHI", b"II", 42, ifd_start))
    buf += struct.pack("<H", n_ent)
    for t, ty, cnt, val in entries:
        buf += struct.pack("<HHII", t, ty, cnt, val)
    buf += struct.pack("<I", 0)
    buf += struct.pack("<3H", 16, 16, 16)
    buf += struct.pack("<II", 72, 1)
    buf += struct.pack("<II", 72, 1)
    if has_icc:
        buf += icc_bytes + (b"\x00" * icc_pad)
    path.write_bytes(bytes(buf) + raw)


def _try_read_rgb16_tiff(path: Path) -> tuple[np.ndarray, bytes | None] | None:
    """Read uncompressed 16-bit baseline RGB TIFF and optional embedded ICC profile (tag 34675)."""
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"II*\x00":
        return None
    ifd_offset = struct.unpack_from("<I", data, 4)[0]
    n_ent = struct.unpack_from("<H", data, ifd_offset)[0]
    tags: dict[int, tuple[int, int, int]] = {}
    for idx in range(n_ent):
        off = ifd_offset + 2 + idx * 12
        t, ty, cnt, val = struct.unpack_from("<HHII", data, off)
        tags[t] = (ty, cnt, val)
    if tags.get(259, (0, 0, 0))[2] != 1 or tags.get(277, (0, 0, 0))[2] != 3:
        return None
    bps_info = tags.get(258)
    if not bps_info or bps_info[1] != 3:
        return None
    bps = struct.unpack_from("<3H", data, bps_info[2])
    if bps != (16, 16, 16):
        return None
    w = tags[256][2]
    h = tags[257][2]
    data_offset = tags[273][2]
    byte_count = w * h * 3 * 2
    if data_offset + byte_count > len(data):
        return None
    icc_bytes: bytes | None = None
    if 34675 in tags:
        _, icc_len, icc_off = tags[34675]
        if icc_off + icc_len <= len(data):
            icc_bytes = data[icc_off : icc_off + icc_len]
    arr = np.frombuffer(data, dtype="<u2", count=w * h * 3, offset=data_offset).reshape(h, w, 3)
    return arr, icc_bytes


def save_image(
    output_path: str | Path,
    arr_0_1: np.ndarray,
    *,
    quality: int = 95,
    bit_depth: int | None = None,
    icc_profile: bytes | None = None,
) -> int:
    """Save normalized [0, 1] display RGB image as 16-bit TIFF or 8-bit JPEG/PNG/WEBP with optional ICC profile."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower()

    if ext in (".tif", ".tiff"):
        target_depth = 16 if bit_depth is None else int(bit_depth)
        if target_depth == 16:
            u16 = np.clip(np.round(arr_0_1 * 65535.0), 0, 65535).astype(np.uint16)
            _write_rgb16_tiff(dst, u16, icc_profile=icc_profile)
            return 16
        elif target_depth != 8:
            raise ValueError(f"Unsupported bit_depth={target_depth} for TIFF; choose 8 or 16.")
    elif bit_depth is not None and int(bit_depth) == 16:
        raise ValueError(f"16-bit output is only supported for .tif/.tiff (got {ext!r}); use .tiff or omit bit_depth.")

    u8 = np.clip(np.round(arr_0_1 * 255.0), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(u8, mode="RGB")
    save_kwargs: dict[str, Any] = {}
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    if ext in (".jpg", ".jpeg"):
        out_img.save(dst, format="JPEG", quality=quality, subsampling=0, **save_kwargs)
    elif ext == ".webp":
        out_img.save(dst, format="WEBP", quality=quality, **save_kwargs)
    else:
        out_img.save(dst, **save_kwargs)
    return 8


def load_image(
    image_path: str | Path,
    *,
    max_dim: int = 0,
    working_space: str = "srgb_display",
    dtype: Any = np.float64,
    raw_highlight_mode: str = "blend",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load raster, 16-bit TIFF (with ICC detection), or camera RAW image in any supported color space."""
    if working_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported working_space={working_space!r}; choose from {VALID_COLOR_SPACES}")

    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    raw_flag = is_raw_file(p)
    raw_stats: dict[str, Any] = {}
    if raw_flag:
        ap0_f32, raw_stats = _decode_raw_aces_ap0(p, raw_highlight_mode=raw_highlight_mode)
        orig_h, orig_w, _ = ap0_f32.shape
        orig_mode = "RAW_16_ACES_HEADROOM" if raw_highlight_mode == "headroom" else "RAW_16_ACES"
        source_space = "aces_ap0"
        bit_depth = 16
        arr = ap0_f32.astype(dtype, copy=False)
        if max_dim > 0 and max(orig_w, orig_h) > max_dim:
            arr = _downsample_float_rgb(arr, max_dim)
        if working_space != "aces_ap0":
            clip_target = working_space in ("srgb_display", "display_p3")
            arr = convert_color_space(
                arr,
                "aces_ap0",
                working_space,
                clip_output=clip_target,
                gamut_compress=True,
                compress_negatives=True,
            ).astype(dtype, copy=False)
    else:
        tiff_res = _try_read_rgb16_tiff(p) if p.suffix.lower() in (".tif", ".tiff") else None
        if tiff_res is not None:
            u16_tiff, icc_bytes = tiff_res
            orig_h, orig_w, _ = u16_tiff.shape
            orig_mode = "RGB_16"
            bit_depth = 16
            arr = u16_tiff.astype(dtype) / 65535.0
            if max_dim > 0 and max(orig_w, orig_h) > max_dim:
                arr = _downsample_float_rgb(arr, max_dim)
        else:
            with Image.open(p) as img:
                icc_bytes = img.info.get("icc_profile")
                img = ImageOps.exif_transpose(img)
                orig_w, orig_h = img.size
                orig_mode = img.mode
                rgb_img = img.convert("RGB")
                if max_dim > 0 and max(orig_w, orig_h) > max_dim:
                    scale = max_dim / float(max(orig_w, orig_h))
                    new_w = max(1, int(round(orig_w * scale)))
                    new_h = max(1, int(round(orig_h * scale)))
                    rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
                arr = np.asarray(rgb_img, dtype=dtype) / 255.0
            bit_depth = 8
        source_space = detect_space_from_icc(icc_bytes) or "srgb_display"
        if working_space != source_space:
            clip_target = working_space in ("srgb_display", "display_p3")
            arr = convert_color_space(
                arr,
                source_space,
                working_space,
                clip_output=clip_target,
                gamut_compress=True,
            ).astype(dtype, copy=False)

    new_h, new_w, _ = arr.shape
    meta: dict[str, Any] = {
        "file_name": p.name,
        "file_path": str(p.resolve()),
        "is_raw": raw_flag,
        "bit_depth": bit_depth,
        "source_space": source_space,
        "working_space": working_space,
        "original_resolution": [int(orig_w), int(orig_h)],
        "original_mode": orig_mode,
        "analyzed_resolution": [int(new_w), int(new_h)],
        "pixel_count_analyzed": int(new_w * new_h),
    }
    if raw_flag:
        meta["raw_highlight_mode"] = raw_highlight_mode
        meta.update(raw_stats)
    return arr, meta


def make_preview_thumbnail_data_url(
    rgb_srgb: np.ndarray,
    *,
    max_edge: int = 560,
    quality: int = 85,
) -> str:
    """Create a compressed JPEG base64 data URL strictly for visual inspection / HTML report."""
    thumb_pil = Image.fromarray(np.clip(np.round(rgb_srgb * 255.0), 0, 255).astype(np.uint8))
    thumb_pil.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb_pil.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
