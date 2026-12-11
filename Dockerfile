# 使用 Python 3.12 轻量镜像
FROM python:3.12-slim

WORKDIR /app

# 安装基础系统工具（含流式抽帧所需的 ffmpeg）
RUN apt-get update && apt-get install -y --no-install-recommends \
    nodejs \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && playwright install chromium --with-deps

COPY . /app

CMD ["python", "run_breakdown_agent.py", "--help"]
