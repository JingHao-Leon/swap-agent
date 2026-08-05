<div align="center">

# Swap Agent

**端到端视频换人 Agent：自研场景检测 → GPT Image-2 换形象 → 可灵 Motion Control 迁移动作 → 严格时间轴拼接**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Last Commit](https://img.shields.io/github/last-commit/JingHao-Leon/swap-agent)](https://github.com/JingHao-Leon/swap-agent/commits/main)
[![Repo Size](https://img.shields.io/github/repo-size/JingHao-Leon/swap-agent)](https://github.com/JingHao-Leon/swap-agent)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

把视频里的人物自动换成指定形象，并保持原视频的动作与时间轴。输入一段视频 + 一张人物参考图，Agent 自动完成切场景、换脸换形、动作迁移、逐段对齐和拼接——全程自动选模型、自动重试失败、超预算自动熔断。

## ✨ 亮点

<table>
<tr>
<td width="50%">

### 🎬 自研场景检测
不依赖 TransNetV2 / PySceneDetect，纯 NumPy + OpenCV：相邻帧差 + HSV 直方图距离 + 局部峰检测，10fps 采样兼顾速度与精度。

</td>
<td width="50%">

### 🤖 Agent 自主决策
自动选 Kling 模型版本、自动选 character_orientation、失败自动拉长重试、预估成本超预算自动熔断停手。

</td>
</tr>
<tr>
<td width="50%">

### 🎨 真换形象
GPT Image-2（经 aihubmix）把参考人物合成进原场景生成首帧，不是简单贴脸，而是整身形象替换。

</td>
<td width="50%">

### 🎭 动作严格对齐
可灵 2.6/3.0 Motion Control 迁移动作，再用 ffmpeg setpts + atempo 链逐段变速，输出与原视频逐帧等长。

</td>
</tr>
<tr>
<td width="50%">

### 🌐 Web UI
FastAPI 单页应用：拖拽上传、SSE 实时日志流、在线预览、一键下载产物；也可以纯 CLI 使用。

</td>
<td width="50%">

### 🐳 Docker 一键部署
单 Dockerfile 内含 ffmpeg 与全部依赖，挂载 env 文件和 jobs 目录即可跑。

</td>
</tr>
</table>

## 🔄 工作流

```mermaid
flowchart TD
    A["🎬 原视频"] --> B["场景检测（自研）<br/>帧差 + HSV 直方图 + 局部峰"]
    B --> C["N 段场景"]
    C --> D["GPT Image-2 换形象<br/>参考人物合成到原场景"]
    D --> E["N 张换形象首帧"]
    E --> F["ffmpeg setpts<br/>短于 3s 的片段拉慢"]
    F --> G["上传公网托管<br/>uguu.se / catbox.moe"]
    G --> H["Kling 2.6 / 3.0<br/>Motion Control 迁移动作（自签 JWT）"]
    H --> I["ffmpeg setpts + atempo 链<br/>严格时长对齐"]
    I --> J["ffmpeg concat<br/>✅ 最终视频"]
```

## 🚀 快速开始

### 本地运行

```bash
# 1. 安装依赖
pip install -r requirements.txt
brew install ffmpeg  # macOS；Linux: apt install ffmpeg

# 2. 配置 API key（写到 ~/.swap_agent.env，chmod 600）
cat > ~/.swap_agent.env << 'EOF'
AIHUBMIX_KEY=sk-你的aihubmix-key
KLING_ACCESS_KEY=你的kling-access-key
KLING_SECRET_KEY=你的kling-secret-key
EOF
chmod 600 ~/.swap_agent.env

# 3. CLI 跑
python swap_agent.py input.mp4 --ref-image person.jpg --model kling-v3

# 4. Web UI 跑
python web_app.py
# 打开 http://localhost:8765
```

### Docker 部署

```bash
docker build -t swap-agent .
docker run -p 8765:8765 \
  -v $HOME/.swap_agent.env:/root/.swap_agent.env:ro \
  -v $(pwd)/jobs:/app/jobs \
  swap-agent
```

## 🧠 Agent 决策点

| 决策 | 启发式 |
|------|-------|
| 选模型 | 时长 > 30s → kling-v3；默认 → kling-v2-6（更便宜） |
| 选朝向 | 竖屏或 < 10s → image；横屏长视频 → video |
| 重试 | 动作太短/时长不足 → 拉长 5-8 倍重试，最多 3 次 |
| 熔断 | 预估总成本 + 已花 > budget → 抛错停手 |

## 🛠️ CLI 用法

```bash
python swap_agent.py <input_video> --ref-image <person.jpg> [options]

选项:
  --model {kling-v2-6,kling-v3,auto}        默认 auto（agent 自动选）
  --character-orientation {image,video,auto} 默认 auto
  --budget 10.0                             预算上限（USD）
  -o, --output-dir <path>                   输出目录
```

## 🔌 关键 API

| 服务 | 用途 | 鉴权 | 文档 |
|------|------|------|------|
| aihubmix `gpt-image-2` | 换形象 | `Bearer API_KEY` | https://aihubmix.com |
| Kling 2.6/3.0 Motion Control | 迁移动作 | JWT 自签 | https://klingai.com |
| uguu.se / catbox.moe | 临时公网托管 | — | — |

## 📁 项目结构

```
.
├── swap_agent.py          # Agent 主逻辑（场景决策、失败重试、预算熔断、拼接）
├── scene_detector.py      # 自研场景检测（纯 NumPy + OpenCV）
├── web_app.py             # FastAPI 后端（SSE 流式日志、任务管理）
├── web/
│   └── index.html         # 前端单页应用
├── docs/
│   └── DEPLOY.md          # 云端部署说明
├── requirements.txt
├── Dockerfile
├── LICENSE                # MIT
└── README.md
```

## ⚠️ 注意事项与局限

- **付费 API**：GPT Image-2 与 Kling 均按量计费，运行前请确认额度；Agent 的预算熔断（默认 $10，可用 `--budget` 调整）只是粗估防线，不是精确账单。
- **临时公网托管**：片段会上传到 uguu.se / catbox.moe 供 Kling 拉取，运行期间这些片段是公网可访问的——敏感素材请勿使用。
- **场景检测是启发式**：基于帧差与直方图局部峰，对硬切敏感；对渐变、淡入淡出、闪光灯等过渡可能漏检或误检，可用 `scene_detector.py <video> [min_scene_sec] [sensitivity]` 单独调参验证。
- **重试有上限**：动作太短的片段最多拉长重试 3 次，仍失败则该段跳过，最终视频该段保持原样对齐。

## ☁️ 部署到云

详见 [docs/DEPLOY.md](docs/DEPLOY.md)（域名备案后启用）。

---

<div align="center">
<sub>
Swap Agent —— 端到端视频换人 Agent ｜ 场景检测 · 形象替换 · 动作迁移 · 时间轴对齐<br>
Released under the <a href="LICENSE">MIT License</a>
</sub>
</div>
