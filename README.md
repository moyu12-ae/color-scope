# AI Color Scope (`color-scope`)

专为 AI Agent 设计的无头（Headless）**达芬奇级专业色彩科学测量与 OpenColorIO 调色引擎**（**CLI + MCP Server 双形态**）：支持 **“示波器测量 → 纯数字门控迭代 → 全分辨率成片渲染 + `.cube` 3D LUT 烘焙 + 交互式 HTML 可视化报告”** 完整闭环。

---

## 效果演示（Showcase）

以下两个跨场景电影仿色案例均**完全脱离外部调色软件**，由 AI 仅通过 `color-scope` 客观示波器与 `color-grade`（OpenColorIO 2.6 + Lightroom 8 色相 HSL + Qualifier 限定器）按 **Numeric-Gate（数值门控）** 闭环调色完成，并同步导出 33³ `.cube` 3D LUT：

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

### 与 DaVinci Resolve 专业节点链无缝协作（`.cube` 3D LUT）
> 调色后同步烘焙的标准 `33³` / `65³` `.cube` 3D LUT 可直接导入 DaVinci Resolve（如下图 `03` 号 LUT 节点），与 `LensNode` 等第三方 OFX 插件（`02`）及后续手工精细校正节点（`04`）自由串联协作。

<img src="docs/assets/demo_davinci_collab.jpg" width="880" alt="DaVinci Resolve Node Graph Collaboration with .cube 3D LUT" />

---

## 核心特点

- **纯客观科学测量**：只输出精确测量数值与客观 Delta 差值，不做主观调色指令偏置，将分析与决策完全交由 AI。
- **对标 DaVinci Resolve 示波器体系**：
  1. **Luma Waveform（亮度波形）**：IRE 0–100 分布、关键分位数（含 `p99_9` / `p0_1` / `max_ire` / `min_ire` 顶棚底脚监控）、动态范围（P99–P01）、黑/白裁切率、水平 8 列空间亮度轮廓。
  2. **RGB Parade（RGB 分量）**：全局与 **Lift (0–25%) / Gamma (25–75%) / Gain (75–100%)** 三区间通道均值、中位数与通道差值（`R-G`, `B-G`, `R-B`）。
  3. **Vectorscope（矢量示波器）**：12 色相扇区占比与饱和度、**杂色散乱熵 `hue_entropy_norm` 与主色轴聚集度**、中性灰占比与 **Skin Tone Line（肤色线）** 偏移。
  4. **CIE 1931 xy / CIE 1976 u'v' 色度图**：亮度加权色度中心、D65 偏移、估算色温 **CCT (K)** 与 **Duv**。
- **Color Warper 色彩扭曲器 3D 球面模型**：
  - **色度 - 亮度双正交切面（6×6 网格，支持自定义转轴角度 `pivot` 与 `hsv`/`oklab` 空间）** 与 6 层亮度色偏轨迹曲线。
  - **色调 - 饱和度蜘蛛网（12 扇区 × 6 环）**与三维色球质心向量。
- **OpenColorIO 2.6 原生无头调色与 `.cube` 3D LUT 烘焙**：
  - 自由串联 `wb`、`primaries`（Lift/Gamma/Gain/Offset/Exposure/Contrast/Pivot）、`rgb_curves`（B-Spline）、`hue_curves`（8 条达芬奇矢量曲线）、**Lightroom 8 色相 `hsl`**、`rgb_mixer`、`qualifier`（像素级 HSL/Luma 羽化限定器）；
  - **直接渲染全分辨率成片**（支持可选后置 `vignette` / `film_grain`）与 **1:1 烘焙导出标准 `.cube` 3D LUT**（`33³` / `65³`）。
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

# 脱离外部软件，直接用达芬奇原生节点链渲染成片（支持 JPG/PNG 及相机 RAW：DNG/CR2/CR3/ARW/NEF/RAF）并同时烘焙带色彩空间标记的 .cube 3D LUT
uv run color-scope grade photo.dng --spec recipe.json -o graded.jpg --working-space linear_srgb --cube look.cube

# 仅将节点配方烘焙为 DaVinci Wide Gamut Intermediate 空间的 .cube 3D LUT
uv run color-scope export-lut --spec recipe.json -o dwg_look.cube --size 33 --working-space dwg_intermediate --input-space dwg_intermediate --output-space dwg_intermediate
```

### 1.5 统一全分辨率、RAW 解码与工作色彩空间

- **分析与渲染零隐式降采样**：`analyze`、`compare`、`grade`、`render-scopes` 默认均以 `max_dim=0` 运行在 100% 原生分辨率；仅用于人眼预览/AI 看图的缩略图生成（`make_preview_thumbnail_data_url`）才独立缩放，确保亮部峰值与微弱杂色在分析阶段不被双线性插值抹平。
- **相机 RAW 原生管线（`rawpy` 16-bit）**：支持 `.dng` / `.cr2` / `.cr3` / `.nef` / `.arw` / `.raf` / `.orf` / `.rw2` 等格式，采用 `use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(1, 1)` 直接解码至线性 sRGB。
- **无裁切工作空间与显式 LUT 契约**：调色节点链支持 `srgb_display`、`linear_srgb`、`dwg_intermediate` 三种统一工作空间，节点之间全程使用未裁切的 `float32` 传递（仅在最终输出时才按目标空间裁切到 `[0, 1]`），并在 `.cube` 文件头自动写入 `# INPUT_SPACE:` / `# WORKING_SPACE:` / `# OUTPUT_SPACE:` 元数据。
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
- `grade_image_nodes`（OpenColorIO 原生 Primary/RGB Curves/Hue Curves/RGB Mixer + Lightroom 8 色相 HSL + Qualifier 限定器 + `.cube` 同步导出）
- `export_cube_lut_file`
- `generate_color_report_html`
- `render_ffmpeg_scopes_png`

### 3. AI 协同最佳工作流：Numeric-Gate 数值门控

`color-scope` MCP 的 `instructions` 内置了 **Numeric-Gate（数值门控）** 迭代调色准则，最大限度节省多模态视觉 Token：
1. **未达标前只跑纯数字**：中间调色轮次使用 `export` 输出临时文件 + `compare_image_colors(only_delta=True, detail="compact")` 获取客观 Delta，**不调用返回图片载荷的预览接口或 `read_file` 看中间图**；
2. **数值满足预期后看图终审**：仅当亮度/动态范围、CCT/Duv、RGB Parade（Lift/Gamma/Gain）、Color Warper 轨迹等关键 Delta 收敛到预期范围且无异常裁切时，才看图做最终视觉验收；
3. **允许终审返工**：若肉眼终审发现局部细节仍需优化，可继续微调并重新通过数值门控。

---

## 运行测试

```bash
uv run pytest
```

---

## 开源协议与致谢

本项目以 **[MIT License](LICENSE)** 开源发布，第三方依赖许可与设计灵感致谢详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：
- **OpenColorIO** (`BSD-3-Clause`) — 原生 Primary / RGB Curves / Hue Curves / Matrix 数学后端
- **NumPy** (`BSD-3-Clause`) / **Pillow** (`HPND`) / **rawpy** (`MIT`, LibRaw) / **MCP Python SDK** (`MIT`)
- **FFmpeg** (`LGPL/GPL`) — 可选 2x2 示波器监控 PNG 渲染
- **概念致谢**：参考了 [qingshangongzai/Color_Card](https://github.com/qingshangongzai/Color_Card) 的配色卡片与分区影调思路，以及《体验引擎：游戏设计全景探秘》中的“优雅（Elegance）”工程设计原则。
