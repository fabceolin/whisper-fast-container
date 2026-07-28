# whisper-fast-container

Ready-to-run container image for [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
transcription (CTranslate2-based, GPU) — transcription only, no speaker diarization. See
[whisper-diarization-container](https://github.com/fabceolin/whisper-diarization-container) for
that.

## Image

Published to GHCR from every commit to `main`:

```text
ghcr.io/fabceolin/whisper-fast-container:gpu
```

GPU only, `linux/amd64`. Much lighter than the diarization image (~6GB vs ~18GB) since
faster-whisper/CTranslate2 has no PyTorch dependency.

## Requirements

- Docker with NVIDIA GPU support (NVIDIA Container Toolkit).
- Any CUDA-capable GPU supported by CTranslate2 + cuDNN 9 (this image's base).

## Run

```bash
mkdir -p data cache
cp meeting.m4a data/

docker run --rm --gpus all \
  -v "$PWD/data:/data" \
  -v "$PWD/cache:/root/.cache" \
  ghcr.io/fabceolin/whisper-fast-container:gpu \
  -a /data/meeting.m4a --model medium --language pt --device cuda
```

Output is written **next to the input**, appending `.txt` to the full filename (not replacing the
extension): `data/meeting.m4a.txt`. `data` must be read-write. `cache` persists the downloaded
Hugging Face / CTranslate2 model across runs.

## Run on Kubernetes (k3s)

See [`charts/whisper-fast/README.md`](charts/whisper-fast/README.md) for a Helm chart that runs
this as a Job per file (1 GPU per Job) — same pattern as
[unlimited-ocr-container](https://github.com/fabceolin/unlimited-ocr-container)'s chart.

## Development

```bash
docker build -t whisper-fast-container:gpu .
```

## License

MIT — see [LICENSE](LICENSE). faster-whisper and CTranslate2 are MIT licensed by their own
authors.
