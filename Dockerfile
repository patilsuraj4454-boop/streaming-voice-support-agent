FROM python:3.11-slim

WORKDIR /app
COPY . .
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

ENV HOST=0.0.0.0 PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python3", "app.py"]
