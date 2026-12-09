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


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB [0, 1] to linear RGB [0, 1]."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] to normalized sRGB [0, 1]."""
    rgb_lin = np.clip(np.asarray(rgb_lin, dtype=np.float64), 0.0, 1.0)
    return np.where(
        rgb_lin <= 0.0031308,
        rgb_lin * 12.92,
        1.055 * (rgb_lin ** (1.0 / 2.4)) - 0.055,
    )


def compute_rec709_luma(rgb: np.ndarray) -> np.ndarray:
    """Compute Rec.709 Luma Y' from normalized sRGB (..., 3) in [0, 1]."""
    return np.tensordot(rgb, REC709_LUMA_WEIGHTS, axes=([-1], [0]))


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
    """Vectorized sRGB [0, 1] -> HSV (H in [0, 360), S in [0, 1], V in [0, 1])."""
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-8
    r_eq = mask & (cmax == r)
    g_eq = mask & (cmax == g) & ~r_eq
    b_eq = mask & ~r_eq & ~g_eq

    h[r_eq] = 60.0 * (((g[r_eq] - b[r_eq]) / delta[r_eq]) % 6.0)
    h[g_eq] = 60.0 * (((b[g_eq] - r[g_eq]) / delta[g_eq]) + 2.0)
    h[b_eq] = 60.0 * (((r[b_eq] - g[b_eq]) / delta[b_eq]) + 4.0)
    h = h % 360.0

    s = np.where(cmax > 1e-8, delta / np.maximum(cmax, 1e-8), 0.0)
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
