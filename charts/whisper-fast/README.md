# whisper-fast Helm chart

Runs [whisper-fast-container](https://github.com/fabceolin/whisper-fast-container) (Cohere
Transcribe 2.0 default ASR with `faster-whisper` fallback, no diarization) as a Kubernetes `Job`
on k3s — same pattern as
[unlimited-ocr-container](https://github.com/fabceolin/unlimited-ocr-container) and
[whisper-diarization-container](https://github.com/fabceolin/whisper-diarization-container): one
Job per file, 1 GPU per Job, `hostPath` storage.

Reuses whatever `nvidia-device-plugin` pool is already installed on the cluster — no separate
device plugin here.

## 1. One-time: host directories

```bash
sudo mkdir -p /srv/whisper-fast/{data,cache}
sudo chmod -R 777 /srv/whisper-fast
```

`data` is read-write: holds the input file AND the `.txt` output written next to it (note: the
worker script *appends* `.txt` rather than replacing the extension, e.g. `meeting.m4a` ->
`meeting.m4a.txt`). `cache` persists Hugging Face model downloads (`CohereLabs/cohere-transcribe-2.0`,
`Qwen/Qwen3-ASR-1.7B-hf`, and CTranslate2 `faster-whisper` models) across runs.

## 2. Per file: run the Job

```bash
cp meeting.m4a /srv/whisper-fast/data/
helm install fast-meeting1 ./charts/whisper-fast -n whisper-fast --create-namespace \
  --set transcribe.input=meeting.m4a

kubectl logs -f job/fast-meeting1-fast -n whisper-fast
```

Result lands in `/srv/whisper-fast/data/meeting.m4a.txt`. Each file should use its own Helm release
name; `helm uninstall` removes the finished Job (files on disk are untouched).

See `values.yaml` for all knobs (`model`, `language`, `batchSize`, `beamSize`, `vadMinSilenceMs`,
`hotwordsMode`, `ollama.url`, `ollama.model`, resource limits). Defaults: `model=cohere-transcribe-2.0`,
`language=auto`, `batchSize=8`, `hotwordsMode=llm`.

## Optional: HTTP API

A thin FastAPI front-end that accepts an audio/video file over HTTP, submits a Job identical in
shape to the one above per request, waits for it, and returns the transcript.

Build and import the image once:

```bash
docker build -f api/Dockerfile -t whisper-fast-api:local .
docker save whisper-fast-api:local | sudo k3s ctr images import -
```

Install as its own release, `job.enabled=false` since this release only runs the API:

```bash
helm install fast-api ./charts/whisper-fast -n whisper-fast --create-namespace \
  --set api.enabled=true \
  --set job.enabled=false
```

Call it:

```bash
kubectl port-forward -n whisper-fast svc/fast-api-api 8080:80 &

# synchronous: blocks until the job finishes, returns the transcript directly
curl -F file=@meeting.m4a "http://localhost:8080/v1/transcribe" -o meeting.txt

# asynchronous: returns immediately with a request_id, poll for the result
request_id=$(curl -s -F file=@meeting.m4a "http://localhost:8080/v1/transcribe/async?language=en&hotwords=Odalys,%20QuorvaTech&hotwords_mode=llm" | jq -r .request_id)
until curl -s -o meeting.txt -w '%{http_code}' "http://localhost:8080/v1/transcribe/async/$request_id" | grep -q 200; do sleep 5; done
```

Use `/v1/transcribe/async` for anything that might run past a minute or two, or behind a proxy
with a fixed connection timeout (e.g. Cloudflare's ~100s edge timeout on non-Enterprise plans) —
the upload connection returns instantly and the job keeps running server-side regardless of
whether anyone is polling. `GET /v1/transcribe/async/{request_id}` returns `202 {"status":
"queued"}` while waiting on a free GPU, `202 {"status": "running"}` once actually processing, the
transcript (`200`) once it's done, `502` if the job failed, `404` for an unknown/expired
`request_id`. The result is consumed on read: the Job and its scratch data are cleaned up right
after a successful `GET` returns it.

`--set api.apiKey=<secret>` gates requests behind a required `X-API-Key` header. Query params
(`model`, `language`, `batch_size`, `beam_size`, `vad_min_silence_ms`, `hotwords`, `hotwords_mode`)
override the chart's `transcribe.*` defaults per request, on either endpoint flavor:
- `model`: default `cohere-transcribe-2.0`. Pass a Whisper model (`large-v3`, `medium`, etc.) to
  run the legacy `faster-whisper` path.
- `language`: default `auto` (detects `pt`, `en`, and the other 12 Cohere-supported languages).
- `hotwords`: optional comma-separated list of domain terms/names (at most **2000 characters**).
- `hotwords_mode`: `llm` (default), `acoustic`, or `both`:
  - `llm`: sends the Pass-1 transcript and glossary to `ollama.url` (`ollama.model`) for structured
    JSON replacement rules, then filters every edit through phonetic similarity and
    `hotwords_merge.py` (canonical casing + short-span name fixes only; fails explicitly if Ollama
    errors).
  - `acoustic`: runs a second acoustic pass (`Qwen/Qwen3-ASR-1.7B-hf` for `en`/non-`pt`;
    `faster-whisper large-v3` for `pt`) and merges only guarded name spans via `hotwords_merge.py`.
  - `both`: cascades `acoustic -> llm`, applying `hotwords_merge.py` after each stage. Best when
    heavy accents distort proper names acoustically and acronyms/casing also need cleanup.

The job log lists each accepted fix (`hotwords: 'oddities' -> 'Odalys'`). Without `hotwords`, only
Pass 1 runs.

On a cluster running a local registry mirror (see
[unlimited-ocr-container's chart README](https://github.com/fabceolin/unlimited-ocr-container/blob/main/charts/unlimited-ocr/README.md#local-registry-mirror-this-cluster)
for how `dev` sets this up), push the API image there instead of `k3s ctr images import` and add
`--set api.image.repository=localhost:5000/whisper-fast-api`.
