FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libglib2.0-0 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required for Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch first for a smaller, faster image
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Match serialized scikit-learn / numpy / scipy / pandas / joblib versions
RUN pip install --no-cache-dir \
    numpy==2.5.4 \
    scipy==1.17.1 \
    pandas==3.0.5 \
    scikit-learn==1.9.0 \
    joblib==1.5.3 \
    torch-geometric \
    rdkit \
    tblite \
    aiohttp \
    huggingface_hub \
    matplotlib

# Copy runtime code only (weights download from HF Hub on demand or via auto-download)
COPY --chown=user:user download_weights.py ./
COPY --chown=user:user v3_stage1 ./v3_stage1
COPY --chown=user:user v3_stage2 ./v3_stage2
COPY --chown=user:user v3_stage3 ./v3_stage3
COPY --chown=user:user benchmarks ./benchmarks
COPY --chown=user:user web_app ./web_app

# Ensure cache directory exists and is writable by non-root user
RUN mkdir -p /app/.cache/huggingface && chown -R user:user /app

USER user
EXPOSE 7860

CMD ["python3", "web_app/server.py"]
