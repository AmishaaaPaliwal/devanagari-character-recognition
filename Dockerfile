# Used by Hugging Face Spaces (Docker SDK). Serves the Flask demo on port 7860.
FROM python:3.11-slim
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY src ./src
COPY webapp ./webapp
COPY models ./models
ENV PORT=7860
EXPOSE 7860
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--timeout", "120", "webapp.app:app"]
