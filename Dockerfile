FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/huggingface-cache \
    MODEL_ID=Qwen/Qwen3-VL-4B-Instruct \
    KOKI_ALLOWED_HOST=koki.ntekcache.com \
    MAX_IMAGE_MB=25 \
    MAX_IMAGE_EDGE=1600 \
    MAX_NEW_TOKENS=2600

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libzbar0 libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/requirements.txt

COPY handler.py /app/handler.py
CMD ["python", "-u", "/app/handler.py"]
