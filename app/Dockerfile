FROM python:3.11-slim

WORKDIR /app

# Copy app files
COPY requirements.txt .
COPY main.py .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Expose API port
EXPOSE 6001

# Run FastAPI
#CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "6001", "--workers", "1"]
CMD ["fastapi", "run", "app/main.py", "--port", "6001"]