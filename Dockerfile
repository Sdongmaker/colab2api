FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    COLAB_PANEL_ROOT=/app/data \
    COLAB_PANEL_HOST=0.0.0.0 \
    COLAB_PANEL_PORT=38542 \
    COLAB_GATEWAY_HOST=0.0.0.0 \
    COLAB_GATEWAY_PORT=38541 \
    COLAB_USE_WSL=0 \
    COLAB_AUTO_START_GATEWAY=1

WORKDIR /app

RUN groupadd -g 1000 colab2api && useradd -u 1000 -g 1000 -m -s /bin/bash colab2api

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install . google-colab-cli==0.8.1 && \
    mkdir -p /app/data && \
    chown -R colab2api:colab2api /app /app/data && \
    chmod 700 /app/data

USER colab2api

EXPOSE 38542 38541

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('COLAB_PANEL_PORT', '38542'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

CMD ["python", "-m", "colab_panel"]
