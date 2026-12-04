FROM python:3.12-slim
WORKDIR /app

# CPU-only torch keeps the image small; the API itself only needs numpy/scipy
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY recengine recengine
COPY scripts scripts
# downloads ML-1M at build time so the container starts ready
RUN python -c "from recengine.data import download_ml1m; download_ml1m('data')"

EXPOSE 8000
CMD ["uvicorn", "recengine.api:app", "--host", "0.0.0.0", "--port", "8000"]
