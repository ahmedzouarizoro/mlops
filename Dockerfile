
FROM python:3.12-slim

WORKDIR /app

COPY requirements-lock.txt .

RUN pip install --no-cache-dir -r requirements-lock.txt

COPY api.py .
COPY model_pipeline.py .
COPY model_new.joblib .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
