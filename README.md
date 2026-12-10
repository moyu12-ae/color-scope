# AI Color Scope (`color-scope`)

专为 AI Agent 设计的无头（Headless）**达芬奇级专业色彩科学测量与 OpenColorIO 调色引擎**（**CLI + MCP Server 双形态**）：支持 **“示波器测量 → 纯数字门控迭代 → 全分辨率成片渲染 + `.cube` 3D LUT 烘焙 + 交互式 HTML 可视化报告”** 完整闭环。

---

## 效果演示（Showcase）

以下三个跨场景电影仿色案例均**完全脱离外部调色软件**，由 AI 仅通过 `color-scope` 客观示波器与 `color-grade`（OpenColorIO 2.6 + Beer-Lambert 光学减色法 + C1 柔性高光滚降 + Lightroom 8 色相 HSL）按 **Numeric-Gate（数值门控）** 闭环调色完成，并同步导出 33³ `.cube` 3D LUT：

### 原图（Coffee Shop Input）
<img src="docs/assets/source_cafe.jpg" width="680" alt="Source Cafe Image" />

### 案例一：复古胶片青橙色调（麦田参考迁移）
> 将偏蓝冷调的室内街景窗（`210°`）精准迁入 `180°` 复古电影青，吧台与皮椅转入金棕琥珀调，同时将吊灯高光柔和肩部滚降在 `81.3 IRE`（零撞顶）。

| 参考风格图 | 独立引擎仿色成片 | FFmpeg 四合一示波器验证 |
| :---: | :---: | :---: |
| <img src="docs/assets/demo_wheat_ref.jpg" width="280" /> | <img src="docs/assets/demo_wheat_graded.jpg" width="320" /> | <img src="docs/assets/demo_wheat_scopes.jpg" width="300" /> |

- **复现命令**：`uv run color-scope grade docs/assets/source_cafe.jpg --spec examples/wheat_teal_orange.json -o out_wheat.jpg --cube out_wheat.cube`

### 案例二：《星际穿越》冰星银灰钢青色调（跨场景极致收束）
> 全局饱和度精准收束至 `15.4%`（对齐参考图 `14.3%`），暗部冷钢青与高光暖沙米白实现双向反向分离，高光压平在 `88.8 IRE` 下且零死黑。

| 参考风格图 | 独立引擎仿色成片 | FFmpeg 四合一示波器验证 |
| :---: | :---: | :---: |
| <img src="docs/assets/demo_interstellar_ref.jpg" width="280" /> | <img src="docs/assets/demo_interstellar_graded.jpg" width="320" /> | <img src="docs/assets/demo_interstellar_scopes.jpg" width="300" /> |

- **复现命令**：`uv run color-scope grade docs/assets/source_cafe.jpg --spec examples/interstellar_mann.json -o out_interstellar.jpg --cube out_interstellar.cube`

### 案例三：《小丑（Joker）》深青暗部 × 暖琥珀夜景分离（ACEScct 全连续 `log` 管线）
> 全程在 `ACEScct` 广色域工作空间中仅用平滑连续的 `log` 全局节点（无局部硬遮罩）+ `subtractive` 光学减色密度 + `soft_clip`（`high_knee=0.62, high_ceil=0.90, highlight_desat=0.38`）完成：将雨夜老街沉入 Kodak 2383 风格的深冷青蓝暗部（`lift rg=-2.76, bg=+0.56`），同时保留路灯与湿滑路面的暖琥珀高光与自然暖白灯芯过渡；RGB 三通道 `≥99%` 裁切均为 **`0.00%`**，矢量图主色排序（`cyan 18.9% > azure 15.6% > orange 8.7% > spring 4.2%`）与参考图完全一致。

| 雨夜原图（Rainy Night Input） | *Joker* 参考风格图 |
| :---: | :---: |
| <img src="docs/assets/source_rainy_street.jpg" width="420" alt="Rainy Night Source Image" /> | <img src="docs/assets/demo_joker_ref.jpg" width="420" alt="Joker Reference Frame" /> |

| `ACEScct` 独立引擎仿色成片 | FFmpeg 四合一示波器验证 |
| :---: | :---: |
| <img src="docs/assets/demo_joker_graded.jpg" width="420" alt="Joker Graded Night Street" /> | <img src="docs/assets/demo_joker_scopes.jpg" width="420" alt="Joker Graded Quad Scopes" /> |

- **复现命令**：`uv run color-scope grade docs/assets/source_rainy_street.jpg --spec examples/joker_rainy_street.json --working-space acescct -o out_joker.jpg --cube out_joker.cube`

### 与 DaVinci Resolve 专业节点链无缝协作（`.cube` 3D LUT）
> 调色后同步烘焙的标准 `33³` / `65³` `.cube` 3D LUT 可直接导入 DaVinci Resolve（如下图 `03` 号 LUT 节点），与 `LensNode` 等第三方 OFX 插件（`02`）及后续手工精细校正节点（`04`）自由串联协作。

<img src="docs/assets/demo_davinci_collab.jpg" width="880" alt="DaVinci Resolve Node Graph Collaboration with .cube 3D LUT" />

---

## 核心特点

- **纯客观科学测量**：只输出精确测量数值与客观 Delta 差值，不做主观调色指令偏置，将分析与决策完全交由 AI。
- **对标 DaVinci Resolve 示波器体系**：
  1. **Luma Waveform（亮度波形）**：IRE 0–100 分布、关键分位数（含 `p99_9` / `p0_1` / `max_ire` / `min_ire` 顶棚底脚监控）、动态范围（P99–P01）、黑/白裁切率、水平 8 列空间亮度轮廓。
  2. **RGB Parade（RGB 分量）**：全局与 **Lift (0–25%) / Gamma (25–75%) / Gain (75–100%)** 三区间通道均值、中位数与通道差值（`R-G`, `B-G`, `R-B`），并独立输出三通道各自上下限 `channel_bounds`（`min / p01 / p05 / p95 / p99 / p99_9 / max`）与裁切率 `channel_clipping_pct`，杜绝强偏色下的单通道平头裁切盲区。
  3. **Vectorscope（矢量示波器）**：12 色相扇区占比与饱和度、**杂色散乱熵 `hue_entropy_norm` 与主色轴聚集度**、中性灰占比与 **Skin Tone Line（肤色线）** 偏移。
  4. **CIE 1931 xy / CIE 1976 u'v' 色度图**：亮度加权色度中心、D65 偏移、估算色温 **CCT (K)** 与 **Duv**。
- **Color Warper 色彩扭曲器 3D 球面模型**：
  - **色度 - 亮度双正交切面（6×6 网格，支持自定义转轴角度 `pivot` 与 `hsv`/`oklab` 空间）** 与 6 层亮度色偏轨迹曲线。
  - **色调 - 饱和度蜘蛛网（12 扇区 × 6 环）**与三维色球质心向量。
- **OpenColorIO 2.6 原生无头调色与 `.cube` 3D LUT 烘焙**：
  - 标准四段式正交节点链：`wb`（原生线性白平衡）→ `primaries`（Lift/Gamma/Gain/Offset/Exposure/Contrast/Pivot）/ `rgb_curves`（B-Spline）/ `grading_tone`（OCIO HDR 五区）/ `soft_clip`（C1 连续高光肩部滚降、暗部柔性趾部及可选 OCIO 2.6 **ACES 2.0** 色调映射）→ `subtractive`（Beer-Lambert 光学减色密度、CMY 滤光与 Cineon 打印机点数）/ `hue_curves`（8 条达芬奇矢量曲线）/ **Lightroom 8 色相 `hsl`** / `rgb_mixer` / `qualifier`（像素级 HSL/Luma 羽化限定器）→ `post_effects`（`vignette` / `film_grain`）；
  - **直接渲染全分辨率成片**（支持 8-bit JPEG/PNG/WEBP 与自带 ICC Profile 的 **16-bit Display P3 / sRGB TIFF**）与 **1:1 烘焙导出标准 `.cube` 3D LUT**（`33³` / `65³`）。
- **交互式 HTML 可视化页面 + FFmpeg 四合一示波器渲染**：一键生成可离线双击打开的达芬奇风格可视化报告页面，支持单图或双图对比切换。

---

## 快速开始

### 1. CLI 用法

```bash
# 1. 单图分析（给 AI 阅读的极简紧凑模式，省略长矩阵）
uv run color-scope analyze photo.jpg --detail compact --format compact-json

# 按需裁剪模块以进一步节省 Token（例如只取示波器和色彩扭曲器）
uv run color-scope analyze photo.jpg --sections scopes,warper --warper-pivot -23.98

# 双图客观对比（默认仅输出摘要 + Target - Reference Delta，极省 Token；加 --full 展开双图全文）
uv run color-scope compare ref.jpg graded.jpg --detail compact --format json

# 生成交互式 HTML 可视化报告页面并在浏览器打开
uv run color-scope report photo.jpg -o report.html --open

# 生成双图对比 HTML 可视化报告
uv run color-scope report ref.jpg --target graded.jpg -o compare_report.html --open

# 调用 FFmpeg 渲染 2x2 四合一示波器 PNG 监控图
uv run color-scope render-scopes photo.jpg -o scopes_quad.png

# 脱离外部软件，直接用达芬奇原生节点链在 ACEScct 空间处理相机 RAW（支持 .arw/.3fr/.dng/.cr2/.cr3/.nef/.raf 等），输出 16-bit Display P3 ICC TIFF 并同步烘焙 .cube 3D LUT
uv run color-scope grade photo.arw --spec recipe.json -o graded_p3.tiff --working-space acescct --output-space display_p3 --raw-highlight reconstruct --cube look.cube

# 仅将节点配方烘焙为 ACEScct / DaVinci Wide Gamut Intermediate 空间的 .cube 3D LUT
uv run color-scope export-lut --spec recipe.json -o acescct_look.cube --size 33 --working-space acescct --input-space acescct --output-space srgb_display
```

### 1.5 统一全分辨率、广色域 RAW 管线与工作色彩空间

- **分析与渲染零隐式降采样（适配 36MP–102MP）**：`analyze`、`compare`、`grade`、`render-scopes` 默认均以 `max_dim=0` 运行在 100% 原生分辨率；针对高像素 RAW（如 36.7 MP `.ARW`、102 MP 哈苏 `.3FR`）内置共享 `float32` 管线、`bincount` 直方统计与 O(N) CDF 分位数加速；仅预览缩略图（`make_preview_thumbnail_data_url`）独立缩放。
- **相机 RAW 原生 ACES AP0 管线（`rawpy` 16-bit）**：覆盖 `.arw` / `.3fr` / `.dng` / `.cr2` / `.cr3` / `.nef` / `.raf` / `.orf` / `.rw2` 等 25 种 RAW 格式，以 `use_camera_wb=True, no_auto_bright=True, output_bps=16, output_color=ACES, gamma=(1, 1)` 直接解码至线性 **ACES AP0**，支持 LibRaw 原生 `blend`（默认柔和回落）与 `reconstruct`（小波 LCH 高光恢复）模式，并输出 `out_of_srgb_gamut_pct`、`raw_peak_linear` 与原生 `raw_cie1931_xy`。
- **六大统一工作空间、ACES 1.3 色域压缩与 16-bit ICC TIFF 闭环**：完整支持 `srgb_display`、`display_p3`、`linear_srgb`、`aces_ap0`、`dwg_intermediate`、`acescct` 六大空间；节点全程以原生基色未裁切 `float32` 执行，跨宽→窄色域自动触发保色相 ACES 1.3 双曲色域压缩；导出的 16-bit TIFF（及 8-bit 图像）自动嵌入标准 ICC Profile（TIFF Tag `34675`）并在回读分析时自动识别源色域，`.cube` 文件头自动写入 `# INPUT_SPACE:` / `# WORKING_SPACE:` / `# OUTPUT_SPACE:` 元数据。
- **跨模式一致的 JSON Schema**：`detail="compact"` 仅剔除大型二维密度矩阵和直方图柱状数组，保留与 `detail="standard"` 完全一致的键名；MMCQ 支配色通过全图最近质心重分配确保 `sum(ratio_pct) == 100.0`，色彩和谐度全程采用面积占比加权，9 级明度分区以 18% 中灰（`46.1% sRGB`）为 Zone V 中心对齐。

### 2. MCP Server 挂载配置

在支持 MCP 的 AI 客户端（如 Antigravity、Claude Desktop、Cursor 等）中配置如下 `stdio` 服务：

```json
{
  "mcpServers": {
    "color-scope": {
      "command": "uv",
      "args": [
        "--directory",
        "/Users/a1234/文档/Only_trae/AI 色彩分析工具",
        "run",
        "color-scope-mcp"
      ]
    }
  }
}
```

暴露的 MCP 工具：
- `analyze_image_colors`
- `compare_image_colors`
- `grade_image_nodes`（OpenColorIO 2.6 原生 Primary / RGB Curves / Hue Curves / GradingTone / Matrix + C1 `soft_clip` & ACES 2.0 + 减色法 `subtractive` + Lightroom 8 色相 HSL + Qualifier 限定器 + 16-bit ICC TIFF & `.cube` 同步导出）
- `export_cube_lut_file`
- `generate_color_report_html`
- `render_ffmpeg_scopes_png`

### 3. AI 协同最佳工作流：Numeric-Gate 数值门控

`color-scope` MCP 的 `instructions` 内置了 **Numeric-Gate（数值门控）** 迭代调色准则，最大限度节省多模态视觉 Token：
1. **未达标前只跑纯数字**：中间调色轮次使用 `export` 输出临时文件 + `compare_image_colors(only_delta=True, detail="compact")` 获取客观 Delta，**不调用返回图片载荷的预览接口或 `read_file` 看中间图**；
2. **数值满足预期后看图终审**：仅当影调结构（`tone_key/tone_range`、`zones_9`）、Luma（`mean_ire`、`p99_9/max_ire`、`dynamic_range_ire`）、**RGB Parade 三通道独立上下限 `channel_bounds` 与 `clipping_diff`**、CCT/Duv 及 Vectorscope 等关键 Delta 全部收敛且无单通道撞顶后，才看图做最终视觉验收；
3. **允许终审返工**：若肉眼终审发现局部细节仍需优化，可继续微调并重新通过数值门控。

---

## 运行测试

```bash
uv run pytest
```

---

## 开源协议与致谢

本项目以 **[MIT License](LICENSE)** 开源发布，第三方开源依赖与技术致谢详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：
- **OpenColorIO** (`BSD-3-Clause`) — 原生 Primary / RGB Curves / Hue Curves / Matrix 数学后端
- **NumPy** (`BSD-3-Clause`) / **Pillow** (`HPND`) / **rawpy** (`MIT`, LibRaw) / **MCP Python SDK** (`MIT`)
- **FFmpeg** (`LGPL/GPL`) — 可选 2x2 示波器监控 PNG 渲染
