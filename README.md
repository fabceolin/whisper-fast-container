# whisper-fast-container

Ready-to-run GPU container image for fast speech-to-text transcription — transcription only, no
speaker diarization. See
[whisper-diarization-container](https://github.com/fabceolin/whisper-diarization-container) for
speaker diarization.

Default ASR engine: **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)**
(`cohere-transcribe-2.0`, 2B parameters, `bfloat16`, 14 languages including `pt` and `en`,
auto language detection). Legacy [faster-whisper](https://github.com/SYSTRAN/faster-whisper) models
(`large-v3`, `medium`, etc.) remain supported via `--model <whisper-model>`.

Optional `--hotwords` correction supports three modes (`--hotwords-mode`):
- `llm` (default): fast structured JSON replacement pass via an Ollama-compatible chat endpoint,
  filtered by a phonetic-similarity guardrail and `hotwords_merge.py` (never deletes or rewrites
  unrelated spans).
- `acoustic`: second acoustic pass re-listening to the audio (`Qwen/Qwen3-ASR-1.7B-hf` for
  non-Portuguese audio; `faster-whisper large-v3` for Portuguese) merged through
  `hotwords_merge.py`.
- `both`: cascaded `acoustic -> llm`, each stage guarded by `hotwords_merge.py`.

## Image

Published to GHCR from every commit to `main`:

```text
ghcr.io/fabceolin/whisper-fast-container:gpu
```

GPU only, `linux/amd64` (CUDA 12.x, PyTorch + `transformers` 5.5 + `faster-whisper` + `qwen-asr`).

## Requirements

- Docker with NVIDIA GPU support (NVIDIA Container Toolkit).
- A CUDA-capable GPU with at least ~6 GB VRAM (`bfloat16` for Cohere Transcribe 2.0; Ampere/Turing+
  recommended).

## Run

```bash
mkdir -p data cache
cp meeting.m4a data/

docker run --rm --gpus all \
  -v "$PWD/data:/data" \
  -v "$PWD/cache:/root/.cache" \
  ghcr.io/fabceolin/whisper-fast-container:gpu \
  -a /data/meeting.m4a --model cohere-transcribe-2.0 --language auto --device cuda
```

With hotwords (or falling back to `faster-whisper`):

```bash
# Cohere 2.0 + acoustic hotwords pass (no Ollama required)
docker run --rm --gpus all \
  -v "$PWD/data:/data" \
  -v "$PWD/cache:/root/.cache" \
  ghcr.io/fabceolin/whisper-fast-container:gpu \
  -a /data/meeting.m4a --language en \
  --hotwords "Odalys, QuorvaTech, Tiberius" --hotwords-mode acoustic

# Legacy faster-whisper fallback
docker run --rm --gpus all \
  -v "$PWD/data:/data" \
  -v "$PWD/cache:/root/.cache" \
  ghcr.io/fabceolin/whisper-fast-container:gpu \
  -a /data/meeting.m4a --model large-v3 --language pt --device cuda
```

Output is written **next to the input**, appending `.txt` to the full filename (not replacing the
extension): `data/meeting.m4a.txt`. `data` must be read-write. `cache` persists downloaded Hugging
Face models across runs (loaded offline-first when cached).

## Run on Kubernetes (k3s)

See [`charts/whisper-fast/README.md`](charts/whisper-fast/README.md) for a Helm chart that runs
this as a Job per file (1 GPU per Job) — same pattern as
[unlimited-ocr-container](https://github.com/fabceolin/unlimited-ocr-container)'s chart.

## Development

```bash
docker build -t whisper-fast-container:gpu .
pytest tests/
```

## License

MIT — see [LICENSE](LICENSE). Cohere Transcribe 2.0 and Qwen3-ASR are Apache-2.0 licensed;
faster-whisper and CTranslate2 are MIT licensed by their own authors.
