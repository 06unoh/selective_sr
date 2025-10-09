FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/* 

RUN pip install --no-cache-dir \
    transformers==4.56.1 \
    safetensors==0.6.2 \
    pillow==11.3.0 \
    opencv-python-headless==4.10.0.84 \
    -e git+https://github.com/facebookresearch/sam2.git#egg=sam2

COPY . .

CMD ["python", "main.py"]
