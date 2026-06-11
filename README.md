# Swap Agent

> 端到端 Agent：把视频里的人物自动换成指定形象，并保持原视频的动作。
>
> Pipeline: **自研场景检测 → GPT Image-2 换形象 → 可灵 Motion Control 迁移动作 → 严格时间轴拼接**

## 特性

- 🎬 **自研场景检测** — 不依赖 TransNetV2 / PySceneDetect，纯 NumPy + OpenCV
- 🤖 **Agent 决策** — 自动选模型、自动重试失败、自动熔断预算
- 🎨 **真换形象** — GPT Image-2 把参考人物合成到原场景
- 🎭 **动作严格对齐** — 可灵 2.6/3.0 motion control，按原片段时长逐帧变速
- 🌐 **Web UI** — 拖拽上传、实时 SSE 日志、在线预览、下载产物
- 🐳 **Docker 一键部署**

## 工作流

```
原视频
  ↓ scene_detector (自研：帧差 + HSV 直方图 + 局部峰)
N 段场景
  ↓ GPT Image-2 (aihubmix)
N 张换形象首帧
  ↓ ffmpeg setpts (短于 3s 的拉慢)
N 段慢动作参考视频
  ↓ 上传 (uguu.se / catbox.moe)
N 对公网 URL
  ↓ Kling motion control (自签 JWT)
N 段新视频
  ↓ ffmpeg setpts + atempo 链
严格时长对齐
  ↓ ffmpeg concat
最终视频
```

## 快速开始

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

## 关键 API

| 服务 | 用途 | 鉴权 | 文档 |
|------|------|------|------|
| aihubmix `gpt-image-2` | 换形象 | `Bearer API_KEY` | https://aihubmix.com |
| Kling 2.6/3.0 motion control | 迁移动作 | JWT 自签 | https://klingai.com |
| uguu.se / catbox.moe | 临时公网托管 | — | — |

## 项目结构

```
.
├── swap_agent.py          # Agent 主逻辑（含场景检测决策、失败重试、预算熔断）
├── scene_detector.py      # 自研场景检测（纯 NumPy + OpenCV）
├── web_app.py             # FastAPI 后端（SSE 流式输出）
├── web/
│   └── index.html         # 前端单页应用
├── requirements.txt
├── Dockerfile
├── .github/workflows/ci.yml
├── .gitignore
├── LICENSE                # MIT
└── README.md
```

## CLI 用法

```bash
python swap_agent.py <input_video> --ref-image <person.jpg> [options]

选项:
  --model {kling-v2-6,kling-v3,auto}    默认 auto (agent 自动选)
  --character-orientation {image,video,auto}  默认 auto
  --budget 10.0                          预算上限（USD）
  -o, --output-dir <path>                输出目录
```

## Agent 决策点

| 决策 | 启发式 |
|------|-------|
| 选模型 | 时长 > 30s → kling-v3；默认 → kling-v2-6（更便宜） |
| 选朝向 | 竖屏或 < 10s → image；横屏长视频 → video |
| 重试 | 动作太短/时长不足 → 拉长 5-8 倍重试，最多 3 次 |
| 熔断 | 预估总成本 + 已花 > budget → 抛错停手 |

## 部署到云

详见 [docs/DEPLOY.md](docs/DEPLOY.md)（域名备案后启用）

## License

MIT
