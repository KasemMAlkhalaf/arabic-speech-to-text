FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DEBUG=0 \
    MODEL_PATH=/app/models/whisper-small-arabic-dialectal-v2-ct2 HF_HUB_OFFLINE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY models/whisper-small-arabic-dialectal-v2-ct2 ./models/whisper-small-arabic-dialectal-v2-ct2
COPY manage.py ./
COPY config ./config
COPY transcriber ./transcriber
COPY eval/results.json ./eval/results.json
USER www-data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/up')"
# One worker: the model and the job queue live in that process.
CMD ["gunicorn", "config.wsgi", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "--access-logfile", "-"]
