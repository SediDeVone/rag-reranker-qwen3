FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (better layering)
COPY app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Expose API port
EXPOSE 6001

# Run with uvicorn against the package path
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "6001", "--workers", "1"]