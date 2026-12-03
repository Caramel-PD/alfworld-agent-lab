FROM python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PIP_DISABLE_PIP_VERSION_CHECK=1 ALFWORLD_DATA=/data/alfworld
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libffi-dev git curl ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-linux.lock.txt /tmp/requirements-linux.lock.txt
RUN pip install --no-cache-dir -r /tmp/requirements-linux.lock.txt
CMD ["python", "tools/check_environment.py"]
