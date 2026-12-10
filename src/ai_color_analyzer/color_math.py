"""Objective color space conversions and perceptual color science utilities."""

from __future__ import annotations

import io
import struct
from functools import lru_cache

import numpy as np
from PIL import ImageCms

# Rec.709 / sRGB luminance coefficients
REC709_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

# sRGB (D65) -> CIE XYZ (2-degree standard observer)
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)

# D65 reference white point in CIE XYZ
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# Linear sRGB -> Oklab LMS (Björn Ottosson)
_RGB_TO_OKLAB_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

_OKLAB_LMS_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)


# Blackmagic DaVinci Wide Gamut <-> Linear sRGB (derived from published D65 primaries)
_LINEAR_SRGB_TO_DWG = np.array(
    [
        [0.5627675, 0.3235166, 0.1137160],
        [0.0777546, 0.7495773, 0.1726680],
        [0.0646692, 0.1919987, 0.7433321],
    ],
    dtype=np.float64,
)

_DWG_TO_LINEAR_SRGB = np.array(
    [
        [1.8986149, -0.7921762, -0.1064387],
        [-0.1689488, 1.4889758, -0.3200270],
        [-0.1215392, -0.3156759, 1.4372150],
    ],
    dtype=np.float64,
)

_DI_A = 0.0075
_DI_B = 7.0
_DI_C = 0.07329248
_DI_M = 10.44426855
_DI_LIN_CUT = 0.00262409
_DI_LOG_CUT = 0.02740668

# Academy ACES AP1 <-> Linear sRGB (D65 via Bradford chromatic adaptation, matching OCIO BuiltinTransform)
_LINEAR_SRGB_TO_AP1 = np.array(
    [
        [0.61309740, 0.33952317, 0.04737945],
        [0.07019372, 0.91635390, 0.01345240],
        [0.02061559, 0.10956977, 0.86981463],
    ],
    dtype=np.float64,
)

_AP1_TO_LINEAR_SRGB = np.array(
    [
        [1.70505100, -0.62179214, -0.08325887],
        [-0.13025641, 1.14080480, -0.01054832],
        [-0.02400336, -0.12896897, 1.15297230],
    ],
    dtype=np.float64,
)

_ACESCCT_X_BRK = 0.0078125
_ACESCCT_Y_BRK = 0.155251141552511
_ACESCCT_A = 10.5402377416545
_ACESCCT_B = 0.0729055341958355

# Academy ACES2065-1 (AP0, D60) <-> Linear sRGB (Rec.709 D65, via OCIO BuiltinTransform BFD)
_LINEAR_SRGB_TO_AP0 = np.array(
    [
        [0.43970291, 0.38297987, 0.17733577],
        [0.08979081, 0.81342067, 0.09676091],
        [0.01754397, 0.11154396, 0.87070337],
    ],
    dtype=np.float64,
)

_AP0_TO_LINEAR_SRGB = np.array(
    [
        [2.52128543, -1.13395076, -0.38749361],
        [-0.27648660, 1.37275088, -0.09624134],
        [-0.01538175, -0.15301201, 1.16863372],
    ],
    dtype=np.float64,
)

# Display P3 (D65) <-> Linear sRGB (D65)
_LINEAR_SRGB_TO_P3 = np.array(
    [
        [0.8224620, 0.1775380, 0.0000000],
        [0.0331942, 0.9668058, 0.0000000],
        [0.0170826, 0.0723974, 0.9105199],
    ],
    dtype=np.float64,
)

_P3_TO_LINEAR_SRGB = np.array(
    [
        [1.2249402, -0.2249402, 0.0000000],
        [-0.0420570, 1.0420570, 0.0000000],
        [-0.0196376, -0.0786360, 1.0982736],
    ],
    dtype=np.float64,
)

VALID_COLOR_SPACES = (
    "srgb_display",
    "linear_srgb",
    "dwg_intermediate",
    "acescct",
    "display_p3",
    "aces_ap0",
)

# Normalized CIE Y luminance weights per working space's linear primaries (rows sum to 1.0)
_SPACE_TO_LINEAR_SRGB: dict[str, np.ndarray | None] = {
    "srgb_display": None,
    "linear_srgb": None,
    "dwg_intermediate": _DWG_TO_LINEAR_SRGB,
    "acescct": _AP1_TO_LINEAR_SRGB,
    "display_p3": _P3_TO_LINEAR_SRGB,
    "aces_ap0": _AP0_TO_LINEAR_SRGB,
}

_LINEAR_SRGB_TO_SPACE: dict[str, np.ndarray | None] = {
    "srgb_display": None,
    "linear_srgb": None,
    "dwg_intermediate": _LINEAR_SRGB_TO_DWG,
    "acescct": _LINEAR_SRGB_TO_AP1,
    "display_p3": _LINEAR_SRGB_TO_P3,
    "aces_ap0": _LINEAR_SRGB_TO_AP0,
}

_SPACE_PRIMARIES: dict[str, str] = {
    "srgb_display": "srgb",
    "linear_srgb": "srgb",
    "dwg_intermediate": "dwg",
    "acescct": "ap1",
    "display_p3": "p3",
    "aces_ap0": "ap0",
}

_ICC_DESCRIPTION_FOR_SPACE: dict[str, str] = {
    "srgb_display": "sRGB IEC61966-2.1",
    "display_p3": "Display P3",
    "aces_ap0": "ACES2065-1 AP0 Linear",
}

# Bradford chromatic adaptation matrix D65 (0.95047, 1.0, 1.08883) -> ICC PCS D50 (0.9642, 1.0, 0.8249)
_BRADFORD_D65_TO_D50 = np.array(
    [
        [1.0478112, 0.0228866, -0.0501270],
        [0.0295424, 0.9904844, -0.0170491],
        [-0.0092345, 0.0150436, 0.7521316],
    ],
    dtype=np.float64,
)


def space_luma_weights(space: str) -> np.ndarray:
    """Return normalized CIE Y luminance weights (sum == 1.0) in the native linear primaries of `space`."""
    if space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported color space {space!r}; choose from {VALID_COLOR_SPACES}")
    m = _SPACE_TO_LINEAR_SRGB[space]
    if m is None:
        return REC709_LUMA_WEIGHTS
    # Row 1 of _SRGB_TO_XYZ is CIE Y (~Rec.709 Y)
    w = _SRGB_TO_XYZ[1] @ m
    s = float(np.sum(w))
    return (w / s) if s > 1e-8 else REC709_LUMA_WEIGHTS


def to_working_linear(arr: np.ndarray, space: str) -> np.ndarray:
    """Strip the transfer curve of `space` while staying in its native linear primaries (unclipped)."""
    if space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported color space {space!r}; choose from {VALID_COLOR_SPACES}")
    src = np.asarray(arr)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    v = src.astype(dt, copy=False)
    if space in ("linear_srgb", "aces_ap0"):
        return v
    if space in ("srgb_display", "display_p3"):
        return srgb_to_linear(v)
    if space == "dwg_intermediate":
        return np.where(
            v <= dt(_DI_LOG_CUT),
            v / dt(_DI_M),
            (dt(2.0) ** (v / dt(_DI_C) - dt(_DI_B))) - dt(_DI_A),
        ).astype(dt, copy=False)
    # acescct
    return np.where(
        v <= dt(_ACESCCT_Y_BRK),
        (v - dt(_ACESCCT_B)) / dt(_ACESCCT_A),
        dt(2.0) ** (v * dt(17.52) - dt(9.72)),
    ).astype(dt, copy=False)


def from_working_linear(lin: np.ndarray, space: str, *, clip: bool = False) -> np.ndarray:
    """Apply the transfer curve of `space` from its native linear primaries."""
    if space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported color space {space!r}; choose from {VALID_COLOR_SPACES}")
    src = np.asarray(lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    v = src.astype(dt, copy=False)
    if space in ("linear_srgb", "aces_ap0"):
        out = v
    elif space in ("srgb_display", "display_p3"):
        out = linear_to_srgb(v, clip=clip)
    elif space == "dwg_intermediate":
        out = np.where(
            v <= dt(_DI_LIN_CUT),
            v * dt(_DI_M),
            (np.log2(np.maximum(v + dt(_DI_A), dt(1e-12))) + dt(_DI_B)) * dt(_DI_C),
        ).astype(dt, copy=False)
    else:  # acescct
        out = np.where(
            v <= dt(_ACESCCT_X_BRK),
            dt(_ACESCCT_A) * v + dt(_ACESCCT_B),
            (np.log2(np.maximum(v, dt(_ACESCCT_X_BRK))) + dt(9.72)) / dt(17.52),
        ).astype(dt, copy=False)
    return np.clip(out, dt(0.0), dt(1.0)).astype(dt, copy=False) if clip else out


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB to linear RGB without clipping HDR headroom."""
    arr = np.asarray(rgb)
    dt = np.float32 if arr.dtype == np.float32 else np.float64
    x = arr.astype(dt, copy=False)
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.0) + 0.055) / 1.055) ** 2.4).astype(dt, copy=False)


def linear_to_srgb(rgb_lin: np.ndarray, *, clip: bool = True) -> np.ndarray:
    """Convert linear RGB to normalized sRGB. Set clip=False to preserve HDR > 1.0 values."""
    src = np.asarray(rgb_lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    arr = src.astype(dt, copy=False)
    if clip:
        arr = np.clip(arr, 0.0, 1.0)
    return np.where(
        arr <= 0.0031308,
        arr * 12.92,
        1.055 * (np.maximum(arr, 0.0) ** (1.0 / 2.4)) - 0.055,
    ).astype(dt, copy=False)


def linear_srgb_to_dwg_intermediate(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert unclipped linear sRGB (D65) to DaVinci Wide Gamut / DaVinci Intermediate."""
    src = np.asarray(rgb_lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    dwg_lin = (src.astype(dt, copy=False) @ _LINEAR_SRGB_TO_DWG.astype(dt).T).astype(dt, copy=False)
    return from_working_linear(dwg_lin, "dwg_intermediate", clip=False)


def dwg_intermediate_to_linear_srgb(rgb_dwg: np.ndarray) -> np.ndarray:
    """Convert DaVinci Wide Gamut / DaVinci Intermediate back to linear sRGB (D65)."""
    src = np.asarray(rgb_dwg)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    dwg_lin = to_working_linear(src.astype(dt, copy=False), "dwg_intermediate")
    return (dwg_lin @ _DWG_TO_LINEAR_SRGB.astype(dt).T).astype(dt, copy=False)


def linear_srgb_to_acescct(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert unclipped linear sRGB (D65) to ACES AP1 / ACEScct (D60 adapted)."""
    src = np.asarray(rgb_lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    ap1 = (src.astype(dt, copy=False) @ _LINEAR_SRGB_TO_AP1.astype(dt).T).astype(dt, copy=False)
    return from_working_linear(ap1, "acescct", clip=False)


def acescct_to_linear_srgb(rgb_acct: np.ndarray) -> np.ndarray:
    """Convert ACES AP1 / ACEScct back to linear sRGB (D65)."""
    src = np.asarray(rgb_acct)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    ap1 = to_working_linear(src.astype(dt, copy=False), "acescct")
    return (ap1 @ _AP1_TO_LINEAR_SRGB.astype(dt).T).astype(dt, copy=False)


def compress_gamut_aces13(
    rgb_lin: np.ndarray,
    *,
    threshold: float = 0.92,
) -> np.ndarray:
    """Hue-preserving ACES-style C1 hyperbolic gamut compression in target linear RGB.

    Pixels strictly inside `threshold` of the gamut boundary remain bit-exact identity;
    negative out-of-gamut lobes smoothly fold inside [0, +inf) along constant-hue lines
    toward the pixel achromatic axis `max(R, G, B)`.
    """
    src = np.asarray(rgb_lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    arr = src.astype(dt, copy=False)
    if float(np.min(arr)) >= 0.0:
        return arr

    ach = np.max(arr, axis=-1, keepdims=True)
    safe_ach = np.maximum(ach, dt(1e-6))
    dist = (ach - arr) / safe_ach  # 1.0 at gamut boundary, > 1.0 when channel < 0
    s_th = dt(threshold)
    s_span = dt(max(1e-4, 1.0 - threshold))

    above = (dist > s_th) & (ach > dt(1e-6))
    excess = np.maximum(dist - s_th, dt(0.0))
    comp_dist = s_th + s_span * (excess / (excess + s_span + dt(1e-8)))
    new_dist = np.where(above, comp_dist, dist)
    out = ach * (dt(1.0) - new_dist)
    return np.where(ach > dt(1e-6), out, dt(0.0)).astype(dt, copy=False)


def convert_color_space(
    arr: np.ndarray,
    src_space: str,
    dst_space: str,
    *,
    clip_output: bool = False,
    gamut_compress: bool = True,
    compress_negatives: bool = False,
) -> np.ndarray:
    """Convert float RGB arrays cleanly across sRGB, Linear sRGB, DWG Intermediate, ACEScct, Display P3, and ACES AP0."""
    if src_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported source color space {src_space!r}; choose from {VALID_COLOR_SPACES}")
    if dst_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported target color space {dst_space!r}; choose from {VALID_COLOR_SPACES}")

    src = np.asarray(arr)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    out = src.astype(dt, copy=False)
    if src_space == dst_space:
        if compress_negatives:
            lin = compress_gamut_aces13(to_working_linear(out, dst_space))
            out = from_working_linear(lin, dst_space, clip=clip_output)
        return np.clip(out, dt(0.0), dt(1.0)).astype(dt, copy=False) if clip_output else out

    src_lin = to_working_linear(out, src_space)
    if _SPACE_PRIMARIES[src_space] == _SPACE_PRIMARIES[dst_space]:
        dst_lin = src_lin
    else:
        m_src = _SPACE_TO_LINEAR_SRGB[src_space]
        srgb_lin = src_lin if m_src is None else (src_lin @ m_src.astype(dt).T).astype(dt, copy=False)
        m_dst = _LINEAR_SRGB_TO_SPACE[dst_space]
        dst_lin = srgb_lin if m_dst is None else (srgb_lin @ m_dst.astype(dt).T).astype(dt, copy=False)

    if gamut_compress and (clip_output or compress_negatives):
        dst_lin = compress_gamut_aces13(dst_lin)

    return from_working_linear(dst_lin, dst_space, clip=clip_output).astype(dt, copy=False)


@lru_cache(maxsize=8)
def build_icc_profile_bytes(space: str) -> bytes | None:
    """Build a standard spec-compliant ICC v2.4 RGB matrix+TRC profile derived from single-source matrices."""
    if space not in _ICC_DESCRIPTION_FOR_SPACE:
        return None
    m_to_srgb = _SPACE_TO_LINEAR_SRGB[space]
    xyz_d65_cols = _SRGB_TO_XYZ if m_to_srgb is None else (_SRGB_TO_XYZ @ m_to_srgb)
    # Adapt D65 primaries into ICC PCS D50 illuminant (all spaces share D65-adapted AP1/P3/sRGB matrices)
    xyz_d50_cols = _BRADFORD_D65_TO_D50 @ xyz_d65_cols
    white_d65 = _D65_WHITE

    def s15f16(val: float) -> bytes:
        return struct.pack(">i", int(round(float(val) * 65536.0)))

    def xyz_tag(xyz: np.ndarray) -> bytes:
        return b"XYZ " + b"\x00\x00\x00\x00" + s15f16(xyz[0]) + s15f16(xyz[1]) + s15f16(xyz[2])

    if space in ("srgb_display", "display_p3"):
        x = np.linspace(0.0, 1.0, 1024)
        y = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        u16 = np.clip(np.round(y * 65535.0), 0, 65535).astype(">u2")
        trc = b"curv\x00\x00\x00\x00" + struct.pack(">I", 1024) + u16.tobytes()
    else:  # linear (aces_ap0)
        trc = b"curv\x00\x00\x00\x00" + struct.pack(">I", 0)

    desc_ascii = _ICC_DESCRIPTION_FOR_SPACE[space].encode("ascii") + b"\x00"
    desc_payload = b"desc\x00\x00\x00\x00" + struct.pack(">I", len(desc_ascii)) + desc_ascii + b"\x00" * 11 + b"\x00" * 69
    cprt_payload = b"text\x00\x00\x00\x00MIT / AI Color Scope\x00"

    tags = [
        (b"desc", desc_payload),
        (b"wtpt", xyz_tag(white_d65)),
        (b"rXYZ", xyz_tag(xyz_d50_cols[:, 0])),
        (b"gXYZ", xyz_tag(xyz_d50_cols[:, 1])),
        (b"bXYZ", xyz_tag(xyz_d50_cols[:, 2])),
        (b"rTRC", trc),
        (b"gTRC", trc),
        (b"bTRC", trc),
        (b"cprt", cprt_payload),
    ]
    offset = 128 + 4 + 12 * len(tags)
    table = bytearray(struct.pack(">I", len(tags)))
    body = bytearray()
    for sig, payload in tags:
        table += struct.pack(">4sII", sig, offset, len(payload))
        pad = (4 - (len(payload) % 4)) % 4
        body += payload + b"\x00" * pad
        offset += len(payload) + pad
    total_size = 128 + len(table) + len(body)
    hdr = struct.pack(
        ">I4sI4s4s4sHHHHHH4s4sI4s4sQI3i4s16s28s",
        total_size,
        b"lcms",
        0x02400000,
        b"mntr",
        b"RGB ",
        b"XYZ ",
        2026,
        1,
        1,
        0,
        0,
        0,
        b"acsp",
        b"APPL",
        0,
        b"none",
        b"\x00\x00\x00\x00",
        0,
        0,
        int(round(0.9642 * 65536)),
        int(round(1.0 * 65536)),
        int(round(0.8249 * 65536)),
        b"none",
        b"\x00" * 16,
        b"\x00" * 28,
    )
    return bytes(hdr) + bytes(table) + bytes(body)


def detect_space_from_icc(icc_bytes: bytes | None) -> str | None:
    """Identify one of our known color spaces from embedded ICC profile bytes."""
    if not icc_bytes:
        return None
    try:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        desc = (ImageCms.getProfileDescription(prof) or "").lower()
    except Exception:
        return None
    if "display p3" in desc or "p3" in desc and "d65" in desc:
        return "display_p3"
    if "aces2065" in desc or "ap0" in desc:
        return "aces_ap0"
    if "srgb" in desc or "iec61966" in desc:
        return "srgb_display"
    return None


def compute_rec709_luma(rgb: np.ndarray) -> np.ndarray:
    """Compute Rec.709 Luma Y' from normalized sRGB (..., 3), preserving float32 if input is float32."""
    arr = np.asarray(rgb)
    dt = np.float32 if arr.dtype == np.float32 else np.float64
    w = REC709_LUMA_WEIGHTS.astype(dt, copy=False)
    return (arr[..., 0] * w[0] + arr[..., 1] * w[1] + arr[..., 2] * w[2]).astype(dt, copy=False)


def fast_quantiles(
    values: np.ndarray,
    percentiles: list[float] | tuple[float, ...],
    vmin: float,
    vmax: float,
    *,
    bins: int = 4096,
    sort_threshold: int = 2_000_000,
) -> list[float]:
    """Compute exact np.percentile for <=2M elements, or 4096-bin O(N) CDF quantiles above 2M."""
    flat = np.asarray(values).ravel()
    if flat.size == 0:
        return [0.0 for _ in percentiles]
    if flat.size <= sort_threshold:
        res = np.percentile(flat, percentiles)
        return [float(x) for x in np.atleast_1d(res)]

    counts, edges = np.histogram(flat, bins=bins, range=(float(vmin), float(vmax)))
    total = int(counts.sum())
    if total <= 0:
        res = np.percentile(flat, percentiles)
        return [float(x) for x in np.atleast_1d(res)]
    cdf = np.cumsum(counts, dtype=np.float64) / float(total)
    # Linearly interpolate against bin right-edges [edges[0] .. edges[-1]]
    xp = np.concatenate(([0.0], cdf))
    targets = np.asarray(percentiles, dtype=np.float64) / 100.0
    vals = np.interp(targets, xp, edges)
    return [float(x) for x in vals]


def srgb_to_xyz(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB (..., 3) to CIE XYZ (D65)."""
    lin = srgb_to_linear(rgb)
    return lin @ _SRGB_TO_XYZ.T


def xyz_to_xy_uv(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert CIE XYZ (..., 3) to CIE 1931 (x, y) and CIE 1976 (u', v')."""
    X = xyz[..., 0]
    Y = xyz[..., 1]
    Z = xyz[..., 2]
    denom_xy = X + Y + Z
    safe_xy = np.where(denom_xy > 1e-12, denom_xy, 1.0)
    x = np.where(denom_xy > 1e-12, X / safe_xy, 0.31271)
    y = np.where(denom_xy > 1e-12, Y / safe_xy, 0.32902)

    denom_uv = X + 15.0 * Y + 3.0 * Z
    safe_uv = np.where(denom_uv > 1e-12, denom_uv, 1.0)
    u_prime = np.where(denom_uv > 1e-12, (4.0 * X) / safe_uv, 0.19784)
    v_prime = np.where(denom_uv > 1e-12, (9.0 * Y) / safe_uv, 0.46832)
    return x, y, u_prime, v_prime


def xy_to_cct_and_duv(x: float, y: float) -> tuple[float, float]:
    """Estimate Correlated Color Temperature (CCT, K) via McCamy and Duv via Planckian locus."""
    # McCamy's cubic approximation
    n = (x - 0.3320) / (0.1858 - y) if abs(0.1858 - y) > 1e-9 else 0.0
    cct = 449.0 * (n**3) + 3525.0 * (n**2) + 6823.3 * n + 5520.33
    cct = float(np.clip(cct, 1000.0, 25000.0))

    # Ohno / Robertson-style approximate Planckian u', v' for Duv
    u = (4.0 * x) / (-2.0 * x + 12.0 * y + 3.0)
    v = (6.0 * y) / (-2.0 * x + 12.0 * y + 3.0)
    k = (
        (0.860117757 + 1.54118254e-4 * cct + 1.28641212e-7 * cct**2)
        / (1.0 + 8.42420235e-4 * cct + 7.08145163e-7 * cct**2),
        (0.317398726 + 4.22806245e-5 * cct + 4.20481691e-8 * cct**2)
        / (1.0 - 2.89741816e-5 * cct + 1.61456053e-7 * cct**2),
    )
    du = u - k[0]
    dv = v - k[1]
    dist = float(np.hypot(du, dv))
    duv = dist if dv >= 0 else -dist
    return round(cct, 1), round(duv, 5)


def srgb_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB (..., 3) to CIELAB (L*, a*, b*)."""
    xyz = srgb_to_xyz(rgb)
    scaled = xyz / _D65_WHITE
    delta = 6.0 / 29.0
    f = np.where(scaled > delta**3, np.cbrt(scaled), scaled / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB (..., 3) to Oklab (L, a, b)."""
    lin = srgb_to_linear(rgb)
    lms = lin @ _RGB_TO_OKLAB_M1.T
    lms_cbrt = np.cbrt(np.maximum(lms, 0.0))
    return lms_cbrt @ _OKLAB_LMS_TO_LAB.T


def srgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0, 1] -> HSV (H in [0, 360), S in [0, 1], V in [0, 1]), preserving float32 if input is float32."""
    rgb_arr = np.asarray(rgb)
    dt = np.float32 if rgb_arr.dtype == np.float32 else np.float64
    rgb = rgb_arr.astype(dt, copy=False)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax, dtype=dt)
    mask = delta > 1e-6
    r_eq = mask & (cmax == r)
    g_eq = mask & (cmax == g) & ~r_eq
    b_eq = mask & ~r_eq & ~g_eq

    h[r_eq] = 60.0 * (((g[r_eq] - b[r_eq]) / delta[r_eq]) % 6.0)
    h[g_eq] = 60.0 * (((b[g_eq] - r[g_eq]) / delta[g_eq]) + 2.0)
    h[b_eq] = 60.0 * (((r[b_eq] - g[b_eq]) / delta[b_eq]) + 4.0)
    h = h % 360.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), dt(0.0)).astype(dt, copy=False)
    v = cmax
    return np.stack([h, s, v], axis=-1)


def srgb_to_hsl(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0, 1] -> HSL (H in [0, 360), S in [0, 1], L in [0, 1])."""
    hsv = srgb_to_hsv(rgb)
    h = hsv[..., 0]
    s_hsv = hsv[..., 1]
    v = hsv[..., 2]
    l = v * (1.0 - s_hsv / 2.0)
    denom = np.minimum(l, 1.0 - l)
    s_hsl = np.where(denom > 1e-8, (v - l) / np.maximum(denom, 1e-8), 0.0)
    return np.stack([h, s_hsl, l], axis=-1)


def rgb_tuple_to_all_spaces(r: int, g: int, b: int) -> dict:
    """Convert a single 8-bit RGB color to HEX, RGB, HSL, HSB(HSV), CIELAB, Oklab."""
    arr = np.array([r / 255.0, g / 255.0, b / 255.0], dtype=np.float64)
    hsv = srgb_to_hsv(arr)
    hsl = srgb_to_hsl(arr)
    lab = srgb_to_cielab(arr)
    oklab = srgb_to_oklab(arr)
    return {
        "hex": f"#{r:02X}{g:02X}{b:02X}",
        "rgb": [int(r), int(g), int(b)],
        "hsl": [round(float(hsl[0]), 1), round(float(hsl[1] * 100), 1), round(float(hsl[2] * 100), 1)],
        "hsb": [round(float(hsv[0]), 1), round(float(hsv[1] * 100), 1), round(float(hsv[2] * 100), 1)],
        "cielab": [round(float(lab[0]), 2), round(float(lab[1]), 2), round(float(lab[2]), 2)],
        "oklab": [round(float(oklab[0]), 4), round(float(oklab[1]), 4), round(float(oklab[2]), 4)],
    }
