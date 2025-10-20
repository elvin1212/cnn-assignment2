# CIFAR-10 CNN Classifier

A CNN-based image classifier for CIFAR-10 dataset with FastAPI deployment.

## Quick Start

```bash
# Install dependencies
uv sync

# Run API server
uv run fastapi dev app/main.py
```

Access API at: http://127.0.0.1:8000/docs

## Train Model (Optional)

```bash
uv run python train_cifar10.py
```

## Docker Deployment

```bash
docker build -t cifar10-cnn-api .
docker run -p 8000:80 cifar10-cnn-api
```
