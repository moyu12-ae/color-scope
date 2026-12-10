# Third-Party Notices & Acknowledgements

`color-scope` (`ai-color-analyzer`) is licensed under the **MIT License** (see [LICENSE](LICENSE)).

## Runtime Dependencies

1. **OpenColorIO (`PyOpenColorIO`)** — BSD-3-Clause License  
   Academy Software Foundation (ASWF) / Sony Pictures Imageworks. Powers our primary lift/gamma/gain, B-Spline RGB curves, 8-axis Hue curves, and 3x3 matrix transforms.
2. **NumPy** — BSD-3-Clause License  
   Vectorized numerical arrays, histogramming, MMCQ clustering, and color-space matrix transforms.
3. **Pillow (`PIL`)** — MIT-CMU / HPND License  
   Raster image decoding/encoding, EXIF orientation normalization, and thumbnail generation for HTML visual previews.
4. **rawpy** — MIT License (wraps **LibRaw**, LGPL-2.1 / CDDL-1.0)  
   16-bit camera RAW decoding (`.dng`, `.cr2`, `.cr3`, `.nef`, `.arw`, `.raf`, `.orf`, `.rw2`, etc.) into scene-linear sRGB. Dynamically linked via `rawpy` wheels without embedding LibRaw source in this repository.
5. **Model Context Protocol Python SDK (`mcp`)** — MIT License  
   Standard `stdio` MCP server transport and schema registration.
6. **FFmpeg** *(optional external CLI executable invoked via `subprocess` in `renderer.py`)* — LGPL-2.1+ / GPL  
   Optional 2x2 broadcast scope quad PNG rendering (`waveform`, `vectorscope`, `ciescope`). Not bundled or statically linked.

## Conceptual Inspiration

- **[qingshangongzai/Color_Card](https://github.com/qingshangongzai/Color_Card)** (GPL-3.0): Conceptual inspiration for MMCQ dominant swatches, Ansel Adams 9-zone tonal classification, and harmony reporting. All code in `color-scope` was implemented independently from scratch under the MIT License without copying GPL source code.
- **Blackmagic Design — DaVinci Wide Gamut / DaVinci Intermediate**: Transfer function and chromaticity primaries implemented from Blackmagic Design's published technical specification.
- **Björn Ottosson — Oklab**: Perceptual color space matrices used in objective Oklab analysis and Color Warper projections.
