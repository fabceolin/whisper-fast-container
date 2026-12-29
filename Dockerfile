ARG DEBIAN_FRONTEND=noninteractive

FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04 AS gpu

ARG DEBIAN_FRONTEND

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    python3.12 \
    python3.12-venv \
  && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv \
  && python -m pip install --upgrade pip \
  && python -m pip install \
    "transformers[torch,audio]>=5.27.0" \
    accelerate \
    soundfile \
    sentencepiece \
    protobuf \
    faster-whisper==1.2.1 \
    ctranslate2==4.7.1

RUN mkdir -p /opt/whisper-fast
COPY scripts/hotwords_merge.py /opt/whisper-fast/hotwords_merge.py
COPY scripts/transcribe.py /opt/whisper-fast/transcribe.py
COPY scripts/entrypoint.sh /usr/local/bin/whisper-fast
RUN chmod +x /usr/local/bin/whisper-fast \
  && mkdir -p /workspace

WORKDIR /workspace
ENTRYPOINT ["whisper-fast"]
CMD ["--help"]
