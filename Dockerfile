FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies and Python
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.10 \
        python3-pip \
        python3.10-venv \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --no-cache-dir --upgrade pip

# Install PyTorch with CUDA support from official PyPI
RUN pip install --no-cache-dir \
    "torch==2.10.0" \
    "torchvision==0.25.0" \
    --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
# Pin protobuf<5.0 to avoid FieldDescriptor.label incompatibility with Ray 2.44.1
# Set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python as fallback for compatibility
RUN pip install --no-cache-dir \
    "ray[serve]==2.44.1" \
    "transformers==5.9.0" \
    "huggingface-hub==1.17.0" \
    "numpy==2.2.6" \
    "pillow==11.1.0" \
    "starlette==1.3.1" \
    "protobuf>=3.20,<4.0"

# Force pure-Python protobuf implementation for Ray Serve compatibility
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# Copy source code
COPY src/ /app/src/

# Set working directory to src so module imports resolve correctly
WORKDIR /app/src

# Expose the default Ray Serve port
EXPOSE 8000

# Default entrypoint runs the Ray Serve app
# The checkpoint path must be provided at runtime via --checkpoint
ENTRYPOINT ["python3", "run_ray_serve.py"]
