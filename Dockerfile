FROM pytorch/pytorch:1.12.1-cuda11.3-cudnn8-devel

# Install system dependencies
RUN apt update && apt-get -y install \
    libgl1-mesa-glx \
    libglib2.0-0 \
    vim \
    python3-pip && \
    rm -rf /var/lib/apt/lists/*

# Workdir for all code
WORKDIR /code

# Copy project files
COPY . /code

# Install Python packages
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install jupyterlab

# Jupyter port required by BTC
EXPOSE 9777

# Default entrypoint
CMD ["/bin/bash"]
