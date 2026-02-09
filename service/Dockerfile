# Use an official lightweight Python image
# We use a version compatible with PyTorch and CUDA
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements (if you had a requirements.txt, otherwise we install directly)
# Installing torch and unsloth dependencies
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir \
    torch \
    transformers \
    peft \
    bitsandbytes \
    accelerate \
    unsloth \
    fastapi \
    uvicorn \
    pydantic \
    scipy

# Copy the application code
COPY service/ /app/service/

# Expose the port
EXPOSE 8000

# Set environment variables (HF_TOKEN should be injected at runtime)
ENV LC_ALL=C.UTF-8
ENV LANG=C.UTF-8

# Command to run the application
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]