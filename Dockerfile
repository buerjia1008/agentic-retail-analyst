FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements-serve.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-serve.txt

COPY . .

ENV RETAIL_PROVIDER=openai-compatible \
    RETAIL_DB=/app/data/retail.sqlite3

EXPOSE 8000

# Provide at run time:
#   -e OPENAI_API_KEY=... -e RETAIL_MODEL_ID=... -e RETAIL_API_BASE=...
#   -v /path/to/data:/app/data   (retail.sqlite3 built by python -m retail_agent.setup_data)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
