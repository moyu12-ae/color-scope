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

from .color_math import _AP0_TO_LINEAR_SRGB, VALID_COLOR_SPACES, convert_color_space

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
}

# Single-slot cache for decoded 16-bit ACES AP0 RAW arrays to speed up iterative Numeric-Gate runs
_RAW_CACHE: dict[tuple[str, int, int, str], tuple[np.ndarray, float]] = {}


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


def _decode_raw_aces_ap0_u16(
    p: Path,
    *,
    raw_highlight_mode: str = "blend",
) -> tuple[np.ndarray, float]:
    """Decode camera RAW to 16-bit linear ACES AP0 with wide-gamut & highlight headroom preserved."""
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
    with rawpy.imread(str(p)) as raw:
        rgb16 = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.ACES,
            gamma=(1, 1),
            highlight_mode=hm,
        )

    # Estimate percentage of sensor pixels falling outside Rec.709/sRGB gamut (via fast stride sample)
    flat = rgb16.reshape(-1, 3)
    step = max(1, len(flat) // 250_000)
    sample_ap0 = flat[::step].astype(np.float32) / 65535.0
    sample_lin709 = sample_ap0 @ _AP0_TO_LINEAR_SRGB.astype(np.float32).T
    oob_mask = (np.min(sample_lin709, axis=1) < -0.001) | (np.max(sample_lin709, axis=1) > 1.001)
    oob_pct = round(float(np.mean(oob_mask) * 100.0), 2)

    if use_cache:
        _RAW_CACHE.clear()
        _RAW_CACHE[cache_key] = (rgb16, oob_pct)
    return rgb16, oob_pct


def _write_rgb16_tiff(path: Path, rgb_u16: np.ndarray) -> None:
    """Write standard uncompressed 16-bit little-endian baseline RGB TIFF (zero external deps)."""
    h, w, c = rgb_u16.shape
    if c != 3:
        raise ValueError(f"Expected 3-channel RGB array, got shape {rgb_u16.shape}")
    raw = np.ascontiguousarray(rgb_u16, dtype="<u2").tobytes()
    ifd_start = 8
    n_ent = 12
    extra_start = ifd_start + 2 + n_ent * 12 + 4
    bps_offset = extra_start
    xres_offset = extra_start + 6
    yres_offset = extra_start + 14
    data_offset = extra_start + 22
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
    buf = bytearray(struct.pack("<2sHI", b"II", 42, ifd_start))
    buf += struct.pack("<H", n_ent)
    for t, ty, cnt, val in entries:
        buf += struct.pack("<HHII", t, ty, cnt, val)
    buf += struct.pack("<I", 0)
    buf += struct.pack("<3H", 16, 16, 16)
    buf += struct.pack("<II", 72, 1)
    buf += struct.pack("<II", 72, 1)
    path.write_bytes(bytes(buf) + raw)


def _try_read_rgb16_tiff(path: Path) -> np.ndarray | None:
    """Read uncompressed 16-bit baseline RGB TIFF written by _write_rgb16_tiff."""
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
    return np.frombuffer(data, dtype="<u2", count=w * h * 3, offset=data_offset).reshape(h, w, 3)


def save_image(
    output_path: str | Path,
    arr_0_1: np.ndarray,
    *,
    quality: int = 95,
    bit_depth: int | None = None,
) -> int:
    """Save normalized [0, 1] display RGB image as 16-bit TIFF or 8-bit JPEG/PNG/WEBP. Returns written bit_depth."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower()

    if ext in (".tif", ".tiff"):
        target_depth = 16 if bit_depth is None else int(bit_depth)
        if target_depth == 16:
            u16 = np.clip(np.round(arr_0_1 * 65535.0), 0, 65535).astype(np.uint16)
            _write_rgb16_tiff(dst, u16)
            return 16

    u8 = np.clip(np.round(arr_0_1 * 255.0), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(u8, mode="RGB")
    if ext in (".jpg", ".jpeg"):
        out_img.save(dst, format="JPEG", quality=quality, subsampling=0)
    elif ext == ".webp":
        out_img.save(dst, format="WEBP", quality=quality)
    else:
        out_img.save(dst)
    return 8


def load_image(
    image_path: str | Path,
    *,
    max_dim: int = 0,
    working_space: str = "srgb_display",
    dtype: Any = np.float64,
    raw_highlight_mode: str = "blend",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load raster, 16-bit TIFF, or camera RAW image as a normalized float array (H, W, 3)."""
    if working_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported working_space={working_space!r}; choose from {VALID_COLOR_SPACES}")

    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    raw_flag = is_raw_file(p)
    oob_pct = 0.0
    if raw_flag:
        rgb16, oob_pct = _decode_raw_aces_ap0_u16(p, raw_highlight_mode=raw_highlight_mode)
        orig_h, orig_w, _ = rgb16.shape
        orig_mode = "RAW_16_ACES"
        source_space = "aces_ap0"
        bit_depth = 16
        arr = rgb16.astype(dtype) / 65535.0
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
            ).astype(dtype, copy=False)
    else:
        u16_tiff = _try_read_rgb16_tiff(p) if p.suffix.lower() in (".tif", ".tiff") else None
        if u16_tiff is not None:
            orig_h, orig_w, _ = u16_tiff.shape
            orig_mode = "RGB_16"
            bit_depth = 16
            arr = u16_tiff.astype(dtype) / 65535.0
            if max_dim > 0 and max(orig_w, orig_h) > max_dim:
                arr = _downsample_float_rgb(arr, max_dim)
        else:
            with Image.open(p) as img:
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
        source_space = "srgb_display"
        if working_space != "srgb_display":
            arr = convert_color_space(arr, "srgb_display", working_space, clip_output=False).astype(dtype, copy=False)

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
        meta["out_of_srgb_gamut_pct"] = oob_pct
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
