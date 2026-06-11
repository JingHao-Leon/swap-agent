# 部署指南

## 1. 本地试跑

```bash
# 安装依赖
pip install -r requirements.txt
brew install ffmpeg  # macOS

# 配置 API key
cat > ~/.swap_agent.env << 'EOF'
AIHUBMIX_KEY=sk-xxx
KLING_ACCESS_KEY=xxx
KLING_SECRET_KEY=xxx
EOF
chmod 600 ~/.swap_agent.env

# CLI 跑
python swap_agent.py test.mp4 --ref-image person.jpg

# Web UI
python web_app.py  # http://localhost:8765
```

## 2. Docker 部署

```bash
docker build -t swap-agent:latest .
docker run -d --name swap-agent \
  -p 8765:8765 \
  -v $HOME/.swap_agent.env:/root/.swap_agent.env:ro \
  -v /var/lib/swap-agent/jobs:/app/jobs \
  --restart unless-stopped \
  swap-agent:latest

# 看日志
docker logs -f swap-agent
```

## 3. 国内云（域名备案后）

**推荐部署架构**：

```
用户浏览器
  ↓ HTTPS
  ↓
Cloudflare CDN / 阿里云 CDN
  ↓
[云服务器] nginx (反向代理)  ← 你的域名解析到这
  ↓
Swap Agent (8765)
  ↓
  本地存储 (产物视频)
  或 OSS / 阿里云 OSS（产物存到对象存储，签发临时 URL 给前端）
```

### 3.1 服务器准备

```bash
# 系统要求
# - Ubuntu 22.04 LTS 或 24.04 LTS
# - 至少 2 核 4GB（ffmpeg + 视频处理吃 CPU/内存）
# - 公网带宽 ≥ 5Mbps（用户上传/下载视频）
# - 系统盘 ≥ 50GB（产物视频累积）
```

### 3.2 nginx 反向代理

```nginx
# /etc/nginx/sites-enabled/swap-agent
server {
    listen 80;
    server_name yourdomain.com;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name yourdomain.com;

    ssl_certificate     /etc/letsencrypt/live/yourdomain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/yourdomain.com/privkey.pem;

    # 大文件上传
    client_max_body_size 500M;
    proxy_read_timeout 600s;
    proxy_send_timeout 600s;

    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # SSE 必须禁用缓冲
        proxy_buffering off;
        proxy_cache off;
    }
}
```

### 3.3 SSL（用 Let's Encrypt 免费证书）

```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d yourdomain.com
```

### 3.4 用 systemd 管理 swap-agent

```ini
# /etc/systemd/system/swap-agent.service
[Unit]
Description=Swap Agent Web UI
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/swap-agent
EnvironmentFile=/opt/swap-agent/.env
ExecStart=/usr/bin/python3 /opt/swap-agent/web_app.py
Restart=always
RestartSec=3
StandardOutput=append:/var/log/swap-agent.log
StandardError=append:/var/log/swap-agent.log

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now swap-agent
sudo systemctl status swap-agent
```

## 4. 安全建议

- **.env 文件不要进 git / 镜像**
- **产物目录** (`/app/jobs`) 用独立卷挂载，方便备份
- **限制上传大小**（nginx `client_max_body_size`）
- **SSE 端点加 token 鉴权**（目前 demo 版是开放的，部署前要改）
- **加 fail2ban / Cloudflare 防护**避免滥用
- **HTTPS 必开**（API key 通过 header 传，不加密会被抓）

## 5. 监控

```bash
# systemd 日志
journalctl -u swap-agent -f

# 输出文件监控
watch -n 60 "du -sh /app/jobs/* | tail -20"

# Kling API 余额（去后台查）
# aihubmix 余额：登录 https://aihubmix.com 控制台
# 可灵余额：登录 https://klingai.com 控制台
```

## 6. 域名备案（中国大陆服务器必需）

备案流程：阿里云/腾讯云控制台 → 域名备案 → 提交资料 → 等 7-20 工作日。
备案前只能用 IP 访问或境外服务器。
