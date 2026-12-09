# AI Color Scope (`ai-color-analyzer`)

专为 AI Agent 设计的无头（Headless）达芬奇级专业色彩科学测量工具（**CLI + MCP Server 双形态**），同时提供单文件自包含的**交互式 HTML 可视化报告页面**供人眼阅读。

## 核心特点

- **纯客观科学测量**：只输出精确测量数值与客观 Delta 差值，不做主观调色指令偏置，将分析与决策完全交由 AI。
- **对标 DaVinci Resolve 示波器体系**：
  1. **Luma Waveform（亮度波形）**：IRE 0–100 分布、关键分位数、动态范围（P99–P01）、黑/白裁切率、水平 8 列空间亮度轮廓。
  2. **RGB Parade（RGB 分量）**：全局与 **Lift (0–25%) / Gamma (25–75%) / Gain (75–100%)** 三区间三通道均值、中位数、通道差值（`R-G`, `B-G`, `R-B`）及通道溢出率。
  3. **Vectorscope（矢量示波器）**：12 色相扇区占比与饱和度分布、中性灰占比、**Skin Tone Line（肤色线）**像素占比与色相偏移角度。
  4. **CIE 1931 xy / CIE 1976 u'v' 色度图**：亮度加权色度中心、D65 偏移、估算色温 **CCT (K)** 与 **Duv**。
- **Color Warper 色彩扭曲器 3D 球面模型**：
  - **色度 - 亮度双正交切面（6×6 网格，支持自定义转轴角度 `pivot` 与 `hsv`/`oklab` 空间）**：输出两个 6×6 像素密度矩阵以及 6 个亮度层级的平均色偏轨迹曲线。
  - **色调 - 饱和度蜘蛛网（12 扇区 × 6 环）**与三维色球质心向量。
- **直方图 & 取色影调套件**：
  - Luma / R / G / B 四通道直方图与偏度/溢出统计；
  - **MMCQ 主色提取**（HEX / RGB / HSL / HSB / CIELAB / Oklab）；
  - **9 级明度 Zone 分区（Zone 0–VIII）**与影调基调（High/Mid/Low/Full）/ 跨度（Long/Medium/Short）判定；
  - **色彩和谐度量化评分**。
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

# 脱离外部软件，直接用达芬奇原生节点链渲染成片并同时烘焙 .cube 3D LUT
uv run color-scope grade photo.jpg --spec recipe.json -o graded.jpg --cube look.cube

# 仅将节点配方烘焙为 .cube 3D LUT
uv run color-scope export-lut --spec recipe.json -o look.cube --size 33
```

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
