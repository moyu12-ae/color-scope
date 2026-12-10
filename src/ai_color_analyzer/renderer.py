"""On-demand FFmpeg 4-in-1 DaVinci-style scopes monitor renderer."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .media_io import is_raw_file, load_image


def render_ffmpeg_scopes(
    image_path: str | Path,
    output_path: str | Path,
    tile_width: int = 640,
    tile_height: int = 360,
) -> dict[str, str]:
    """Render a 2x2 quad scope image (Luma Waveform, RGB Parade, Vectorscope, CIE Scope) via FFmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg executable not found in PATH.")

    src = Path(image_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input image not found: {src}")

    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ffmpeg_input = src
        if is_raw_file(src):
            arr, _ = load_image(src, max_dim=0, working_space="srgb_display", dtype=np.float32)
            tmp_png = Path(tmpdir) / f"{src.stem}.png"
            Image.fromarray(np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8), mode="RGB").save(tmp_png)
            ffmpeg_input = tmp_png

        # FFmpeg filter_complex generating 4 scopes and stacking into a 2x2 grid:
        # Top-left: Luma Waveform (lowpass)
        # Top-right: RGB Parade
        # Bottom-left: Vectorscope (color4)
        # Bottom-right: CIE 1931 Scope (sRGB gamut)
        filter_complex = (
            f"[0:v]split=4[v1][v2][v3][v4];"
            f"[v1]format=yuv444p,waveform=mode=column:display=overlay:filter=lowpass:graticule=green:opacity=0.8,"
            f"scale={tile_width}:{tile_height}:flags=bicubic,setsar=1[w];"
            f"[v2]format=gbrp,waveform=mode=column:display=parade:components=7:graticule=green:opacity=0.8,"
            f"scale={tile_width}:{tile_height}:flags=bicubic,setsar=1[p];"
            f"[v3]format=yuv444p,vectorscope=mode=color4:graticule=green:envelope=instant,"
            f"scale={tile_width}:{tile_height}:flags=bicubic,setsar=1[vec];"
            f"[v4]format=rgb24,ciescope=system=rec709:cie=xyy:gamuts=rec709,"
            f"scale={tile_width}:{tile_height}:flags=bicubic,setsar=1[cie];"
            f"[w][p]hstack=inputs=2[top];"
            f"[vec][cie]hstack=inputs=2[bot];"
            f"[top][bot]vstack=inputs=2[out]"
        )

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(ffmpeg_input),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            str(dst),
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg scope rendering failed: {proc.stderr.strip()}")

    return {
        "source": str(src),
        "output": str(dst),
        "layout": "2x2 (TopLeft: Luma Waveform, TopRight: RGB Parade, BottomLeft: Vectorscope, BottomRight: CIE 1931 Scope)",
    }
