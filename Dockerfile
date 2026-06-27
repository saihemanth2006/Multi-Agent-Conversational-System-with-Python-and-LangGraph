# ============================================================
# Multi-Agent Conversational System - Dockerfile
# ============================================================
# Uses Python 3.11 slim image for minimal footprint.
# Installs all dependencies and runs example.py by default.
# ============================================================

FROM python:3.11-slim

# Set environment variables to prevent Python from buffering stdout/stderr
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set the working directory inside the container
WORKDIR /app

# Copy dependency file first for Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the entire project into the container
COPY . .

# Default command: run the demonstration script
CMD ["python", "example.py"]
