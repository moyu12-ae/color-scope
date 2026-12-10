"""Objective color space conversions and perceptual color science utilities."""

from __future__ import annotations

import numpy as np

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
    dwg_lin = src.astype(dt, copy=False) @ _LINEAR_SRGB_TO_DWG.astype(dt).T
    return np.where(
        dwg_lin <= _DI_LIN_CUT,
        dwg_lin * _DI_M,
        (np.log2(np.maximum(dwg_lin + _DI_A, 1e-12)) + _DI_B) * _DI_C,
    ).astype(dt, copy=False)


def dwg_intermediate_to_linear_srgb(rgb_dwg: np.ndarray) -> np.ndarray:
    """Convert DaVinci Wide Gamut / DaVinci Intermediate back to linear sRGB (D65)."""
    src = np.asarray(rgb_dwg)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    v = src.astype(dt, copy=False)
    dwg_lin = np.where(
        v <= _DI_LOG_CUT,
        v / _DI_M,
        (2.0 ** (v / _DI_C - _DI_B)) - _DI_A,
    ).astype(dt, copy=False)
    return (dwg_lin @ _DWG_TO_LINEAR_SRGB.astype(dt).T).astype(dt, copy=False)


def linear_srgb_to_acescct(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert unclipped linear sRGB (D65) to ACES AP1 / ACEScct (D60 adapted)."""
    src = np.asarray(rgb_lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    ap1 = src.astype(dt, copy=False) @ _LINEAR_SRGB_TO_AP1.astype(dt).T
    return np.where(
        ap1 <= _ACESCCT_X_BRK,
        _ACESCCT_A * ap1 + _ACESCCT_B,
        (np.log2(np.maximum(ap1, _ACESCCT_X_BRK)) + 9.72) / 17.52,
    ).astype(dt, copy=False)


def acescct_to_linear_srgb(rgb_acct: np.ndarray) -> np.ndarray:
    """Convert ACES AP1 / ACEScct back to linear sRGB (D65)."""
    src = np.asarray(rgb_acct)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    v = src.astype(dt, copy=False)
    ap1 = np.where(
        v <= _ACESCCT_Y_BRK,
        (v - _ACESCCT_B) / _ACESCCT_A,
        2.0 ** (v * 17.52 - 9.72),
    ).astype(dt, copy=False)
    return (ap1 @ _AP1_TO_LINEAR_SRGB.astype(dt).T).astype(dt, copy=False)


def compress_gamut_aces13(
    rgb_lin: np.ndarray,
    *,
    threshold: float = 0.92,
    limit: float = 1.45,
) -> np.ndarray:
    """Hue-preserving ACES 1.3 style hyperbolic chromatic gamut compression in target linear RGB.

    Pixels strictly inside `threshold` of the gamut boundary remain bit-exact identity;
    negative out-of-gamut lobes (down to `1 - limit`) smoothly fold back inside [0, +inf)
    along constant-hue lines toward the pixel achromatic axis `max(R, G, B)`.
    """
    src = np.asarray(rgb_lin)
    dt = np.float32 if src.dtype == np.float32 else np.float64
    arr = src.astype(dt, copy=False)
    ach = np.max(arr, axis=-1, keepdims=True)
    need = np.min(arr, axis=-1) < 0.0
    if not np.any(need):
        return arr

    safe_ach = np.maximum(ach, dt(1e-6))
    dist = (ach - arr) / safe_ach  # 1.0 at gamut boundary, > 1.0 when rgb < 0
    s_th = dt(threshold)
    s_span = dt(1.0 - threshold)
    s_lim = dt(max(1e-4, limit - 1.0))

    above = (dist > s_th) & (ach > dt(1e-6))
    # Asymptotic hyperbolic curve matching slope=1 at dist=threshold and approaching 1.0 at dist=limit
    excess = np.maximum(dist - s_th, dt(0.0))
    scale = (s_span * s_lim) / (dt(1.0) - s_th)
    # Use classic simple rational: th + (1 - th) * (excess / (excess + ((1 - th)*(limit - th)) / ...))
    # Even simpler C1 asymptote from th toward 1.0: th + (1-th) * excess / (excess + (1-th))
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
        return np.clip(out, 0.0, 1.0) if clip_output else out

    # Step 1: src -> linear_srgb
    if src_space == "srgb_display":
        lin = srgb_to_linear(out)
    elif src_space == "dwg_intermediate":
        lin = dwg_intermediate_to_linear_srgb(out)
    elif src_space == "acescct":
        lin = acescct_to_linear_srgb(out)
    elif src_space == "aces_ap0":
        lin = (out @ _AP0_TO_LINEAR_SRGB.astype(dt).T).astype(dt, copy=False)
    elif src_space == "display_p3":
        p3_lin = srgb_to_linear(out)
        lin = (p3_lin @ _P3_TO_LINEAR_SRGB.astype(dt).T).astype(dt, copy=False)
    else:
        lin = out

    # Step 2: linear_srgb -> dst
    if dst_space == "linear_srgb":
        res = compress_gamut_aces13(lin) if (clip_output and gamut_compress) else lin
    elif dst_space == "srgb_display":
        lin_mapped = compress_gamut_aces13(lin) if (clip_output and gamut_compress) else lin
        res = linear_to_srgb(lin_mapped, clip=clip_output)
    elif dst_space == "display_p3":
        p3_lin = (lin @ _LINEAR_SRGB_TO_P3.astype(dt).T).astype(dt, copy=False)
        if clip_output and gamut_compress:
            p3_lin = compress_gamut_aces13(p3_lin)
        res = linear_to_srgb(p3_lin, clip=clip_output)
    elif dst_space == "dwg_intermediate":
        res = linear_srgb_to_dwg_intermediate(lin)
    elif dst_space == "acescct":
        res = linear_srgb_to_acescct(lin)
    else:  # aces_ap0
        res = (lin @ _LINEAR_SRGB_TO_AP0.astype(dt).T).astype(dt, copy=False)

    return np.clip(res, 0.0, 1.0) if clip_output else res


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
