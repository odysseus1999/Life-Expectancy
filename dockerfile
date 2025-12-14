# Dockerfile
FROM python:3.11-slim

# Prevent Python from writing .pyc files and using buffered output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Create app directory
WORKDIR /app

# System deps (optional: for scientific libs, fonts, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code (including models/ and static/)
COPY . .

# Expose NiceGUI port
EXPOSE 8080

# Run the app
CMD ["python", "app.py"]
