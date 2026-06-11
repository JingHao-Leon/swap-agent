FROM python:3.11-slim

WORKDIR /app

# 系统依赖（ffmpeg）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 代码
COPY swap_agent.py scene_detector.py web_app.py ./
COPY web/ ./web/

EXPOSE 8765

# 默认启动 web UI
CMD ["python", "web_app.py"]
