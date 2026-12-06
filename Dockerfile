# 使用 Python 3.12 轻量镜像
FROM python:3.12-slim

WORKDIR /app

# 安装系统基础依赖与 ffmpeg（用于本地视频逐帧抽帧）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    nodejs \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir streamlit \
    && playwright install chromium --with-deps

COPY . /app

EXPOSE 8501

CMD ["streamlit", "run", "web_ui.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
