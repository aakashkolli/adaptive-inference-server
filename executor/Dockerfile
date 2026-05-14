FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Proto files are already generated — copy them
COPY proto/ ./proto/

ENV MODEL_DIR=/models
ENV GRPC_ADDR=[::]:50051
ENV GRPC_WORKERS=4

EXPOSE 50051

CMD ["python", "main.py"]
