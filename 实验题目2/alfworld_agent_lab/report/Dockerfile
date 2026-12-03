# Task-local document renderer. Kept separate from the experiment environment.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    libreoffice-writer libreoffice-math fonts-noto-cjk fonts-dejavu-core fonts-liberation \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
ENTRYPOINT ["libreoffice", "-env:UserInstallation=file:///tmp/alfworld-report-lo", "--headless"]
