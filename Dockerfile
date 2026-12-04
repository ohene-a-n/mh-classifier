FROM python:3.11-slim

# XGBoost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab

COPY predict.py server.py xgb_pipeline.joblib ./

# Hugging Face Spaces expects 7860; Render/Railway/Cloud Run/Fly override PORT
ENV PORT=7860
EXPOSE 7860

# 1 worker = model loaded once; threads handle concurrent requests
CMD gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:${PORT} server:app
