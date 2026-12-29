"""Thin HTTP front-end for the whisper-fast batch Job.

POST an audio/video file to /v1/transcribe; this creates a Kubernetes Job
identical in shape to the one templated by
charts/whisper-fast/templates/job.yaml, waits for it to finish, and returns
the transcript the upstream script writes next to the input file (note the
convention: foo.m4a -> foo.m4a.txt, appending rather than replacing the
extension).
"""
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, PlainTextResponse
from kubernetes import client, config

NAMESPACE = os.environ.get("FAST_NAMESPACE", "default")
IMAGE = os.environ["FAST_IMAGE"]
RUNTIME_CLASS = os.environ.get("FAST_RUNTIME_CLASS", "nvidia")
GPU_COUNT = os.environ.get("FAST_GPU_COUNT", "1")
GPU_RESOURCE_NAME = os.environ.get("FAST_GPU_RESOURCE_NAME", "nvidia.com/gpu")
# PriorityClass for Jobs that request GPUs; empty = cluster default.
PRIORITY_CLASS = os.environ.get("FAST_PRIORITY_CLASS", "")
HOST_DATA_DIR = os.environ["FAST_HOST_DATA_DIR"]
HOST_CACHE_DIR = os.environ["FAST_HOST_CACHE_DIR"]
DEFAULT_MODEL = os.environ.get("FAST_MODEL", "cohere-transcribe-2.0")
DEFAULT_LANGUAGE = os.environ.get("FAST_LANGUAGE", "auto")
DEFAULT_BEAM_SIZE = os.environ.get("FAST_BEAM_SIZE", "5")
DEFAULT_BATCH_SIZE = os.environ.get("FAST_BATCH_SIZE", "8")
DEFAULT_VAD_MIN_SILENCE_MS = os.environ.get("FAST_VAD_MIN_SILENCE_MS", "500")
DEFAULT_HOTWORDS_MODE = os.environ.get("FAST_HOTWORDS_MODE", "llm")
OLLAMA_URL = os.environ.get(
    "FAST_OLLAMA_URL", "http://ollamamq.ollama.svc.cluster.local:11435/c/whisper/api/chat"
)
OLLAMA_MODEL = os.environ.get("FAST_OLLAMA_MODEL", "qwen3.6-35b-a3b-mtp:UD-IQ4_XS")
JOB_TTL_SECONDS = int(os.environ.get("FAST_JOB_TTL_SECONDS", "600"))
JOB_ACTIVE_DEADLINE = int(os.environ.get("FAST_JOB_ACTIVE_DEADLINE", "3600"))
POLL_TIMEOUT_SECONDS = int(os.environ.get("FAST_POLL_TIMEOUT_SECONDS", "3600"))
API_KEY = os.environ.get("FAST_API_KEY", "")
HOTWORDS_MAX_CHARS = 2000

DATA_DIR = Path("/data")

config.load_incluster_config()
batch_v1 = client.BatchV1Api()
core_v1 = client.CoreV1Api()

app = FastAPI(title="whisper-fast-api")


class JobFailed(Exception):
    pass


class JobTimeout(Exception):
    pass


def check_api_key(x_api_key: Optional[str]):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def build_job(
    request_id: str,
    input_name: str,
    model: str,
    language: str,
    beam_size: int,
    vad_min_silence_ms: int,
    hotwords: str = "",
    hotwords_mode: str = DEFAULT_HOTWORDS_MODE,
    batch_size: int = int(DEFAULT_BATCH_SIZE),
):
    args = ["--audio", f"/data/api-{request_id}/{input_name}", "--model", model, "--device", "cuda"]
    # Always explicit: omitting --language would fall back to worker default instead of honoring caller choice.
    args += ["--language", language or "auto"]
    args += [
        "--beam-size", str(beam_size),
        "--batch-size", str(batch_size),
        "--vad-min-silence-ms", str(vad_min_silence_ms),
    ]
    env = []
    if hotwords.strip():
        args.append(f"--hotwords={hotwords.strip()}")
        args.append(f"--hotwords-mode={hotwords_mode}")
        if OLLAMA_URL:
            env.append(client.V1EnvVar(name="OLLAMA_URL", value=OLLAMA_URL))
        if OLLAMA_MODEL:
            env.append(client.V1EnvVar(name="OLLAMA_MODEL", value=OLLAMA_MODEL))

    container = client.V1Container(
        name="whisper-fast",
        image=IMAGE,
        image_pull_policy="IfNotPresent",
        args=args,
        env=env or None,
        resources=client.V1ResourceRequirements(limits={GPU_RESOURCE_NAME: GPU_COUNT}),
        volume_mounts=[
            client.V1VolumeMount(name="data", mount_path="/data"),
            client.V1VolumeMount(name="cache", mount_path="/root/.cache"),
        ],
    )

    pod_spec = client.V1PodSpec(
        restart_policy="Never",
        runtime_class_name=RUNTIME_CLASS,
        # Every Job here asks for a GPU (limit above), so every Job gets the class.
        priority_class_name=PRIORITY_CLASS or None,
        containers=[container],
        volumes=[
            client.V1Volume(
                name="data",
                host_path=client.V1HostPathVolumeSource(path=HOST_DATA_DIR, type="Directory"),
            ),
            client.V1Volume(
                name="cache",
                host_path=client.V1HostPathVolumeSource(path=HOST_CACHE_DIR, type="DirectoryOrCreate"),
            ),
        ],
    )
    job_name = f"fast-api-{request_id}"
    job = client.V1Job(
        metadata=client.V1ObjectMeta(
            name=job_name,
            labels={"app.kubernetes.io/name": "whisper-fast-api-job"},
        ),
        spec=client.V1JobSpec(
            backoff_limit=0,
            ttl_seconds_after_finished=JOB_TTL_SECONDS,
            active_deadline_seconds=JOB_ACTIVE_DEADLINE,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    labels={"app.kubernetes.io/name": "whisper-fast-api-job"}
                ),
                spec=pod_spec,
            ),
        ),
    )
    return job, job_name


def wait_for_job(job_name: str, timeout: int = POLL_TIMEOUT_SECONDS, interval: float = 2.0):
    start = time.time()
    while time.time() - start < timeout:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
        if status.succeeded:
            return
        if status.failed:
            raise JobFailed(f"job {job_name} failed")
        time.sleep(interval)
    raise JobTimeout(f"job {job_name} timed out after {timeout}s")


def cleanup_job(job_name: str):
    try:
        batch_v1.delete_namespaced_job(
            name=job_name,
            namespace=NAMESPACE,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except client.exceptions.ApiException:
        pass


def job_paths(request_id: str) -> Path:
    return DATA_DIR / f"api-{request_id}"


def job_phase(job_name: str) -> str:
    """"queued" until the Job's Pod is actually Running -- distinguishes
    waiting on a free GPU (Pending) from doing real work (Running), since
    Job status alone (.status.active) doesn't tell them apart."""
    pods = core_v1.list_namespaced_pod(namespace=NAMESPACE, label_selector=f"job-name={job_name}").items
    return "running" if any(p.status.phase == "Running" for p in pods) else "queued"


def safe_ext(filename: Optional[str], default: str = ".wav") -> str:
    """Extension of the uploaded filename, or `default` if missing/unsafe.
    The upload is stored as `input<ext>` rather than the raw filename, both
    to keep the on-disk name deterministic for the async result lookup and
    to avoid using client-controlled text as a path component."""
    ext = Path(filename or "").suffix
    if not ext or "/" in ext or "\\" in ext or len(ext) > 10:
        return default
    return ext


def submit_job(
    file: UploadFile,
    model: str,
    language: str,
    beam_size: int,
    vad_min_silence_ms: int,
    hotwords: str = "",
    hotwords_mode: str = DEFAULT_HOTWORDS_MODE,
    batch_size: int = int(DEFAULT_BATCH_SIZE),
):
    """Validate + persist the upload and create the K8s Job. Returns (request_id, job_name, work_dir)."""
    request_id = uuid.uuid4().hex[:12]
    work_dir = job_paths(request_id)
    work_dir.mkdir(parents=True, exist_ok=True)
    input_name = f"input{safe_ext(file.filename)}"

    try:
        with (work_dir / input_name).open("wb") as f:
            shutil.copyfileobj(file.file, f)

        job_manifest, job_name = build_job(
            request_id,
            input_name,
            model,
            language,
            beam_size,
            vad_min_silence_ms,
            hotwords=hotwords,
            hotwords_mode=hotwords_mode,
            batch_size=batch_size,
        )
        batch_v1.create_namespaced_job(namespace=NAMESPACE, body=job_manifest)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise

    return request_id, job_name, work_dir


def read_result(work_dir: Path) -> str:
    txt_files = list(work_dir.glob("*.txt"))
    if not txt_files:
        raise HTTPException(500, "job completed but produced no output")
    return txt_files[0].read_text(encoding="utf-8")


@app.get("/v1/health")
def health():
    return {"status": "ok"}


@app.post("/v1/transcribe")
def transcribe(
    file: UploadFile = File(...),
    model: str = Query(DEFAULT_MODEL),
    language: str = Query(DEFAULT_LANGUAGE),
    beam_size: int = Query(int(DEFAULT_BEAM_SIZE), ge=1, le=10),
    batch_size: int = Query(int(DEFAULT_BATCH_SIZE), ge=1, le=32),
    vad_min_silence_ms: int = Query(int(DEFAULT_VAD_MIN_SILENCE_MS), ge=0),
    hotwords: str = Query("", max_length=HOTWORDS_MAX_CHARS),
    hotwords_mode: str = Query(DEFAULT_HOTWORDS_MODE, pattern="^(llm|acoustic|both)$"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Synchronous: blocks until the transcription job finishes and returns the
    transcript. Simple, but a long file can outlast intermediary timeouts (e.g.
    Cloudflare's fixed ~100s edge timeout) even though the job keeps running
    server-side. Prefer /v1/transcribe/async for anything that might take more
    than a minute or two. On failure -- job failure, timeout, or success with
    no output -- the Job and its data are left in place (until
    FAST_JOB_TTL_SECONDS) instead of being wiped, so `kubectl logs job/<name>`
    stays inspectable."""
    check_api_key(x_api_key)
    request_id, job_name, work_dir = submit_job(
        file, model, language, beam_size, vad_min_silence_ms, hotwords, hotwords_mode, batch_size
    )

    try:
        wait_for_job(job_name)
    except JobFailed as e:
        raise HTTPException(
            502, f"transcription job failed: {e} (inspect: kubectl logs -n {NAMESPACE} job/{job_name})"
        )
    except JobTimeout as e:
        raise HTTPException(504, str(e))

    text = read_result(work_dir)  # raises 500 without touching the Job/dir if empty
    cleanup_job(job_name)
    shutil.rmtree(work_dir, ignore_errors=True)
    return PlainTextResponse(
        text, media_type="text/plain", headers={"X-Request-Id": request_id}
    )


@app.post("/v1/transcribe/async", status_code=202)
def transcribe_async_submit(
    file: UploadFile = File(...),
    model: str = Query(DEFAULT_MODEL),
    language: str = Query(DEFAULT_LANGUAGE),
    beam_size: int = Query(int(DEFAULT_BEAM_SIZE), ge=1, le=10),
    batch_size: int = Query(int(DEFAULT_BATCH_SIZE), ge=1, le=32),
    vad_min_silence_ms: int = Query(int(DEFAULT_VAD_MIN_SILENCE_MS), ge=0),
    hotwords: str = Query("", max_length=HOTWORDS_MAX_CHARS),
    hotwords_mode: str = Query(DEFAULT_HOTWORDS_MODE, pattern="^(llm|acoustic|both)$"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Asynchronous: creates the Job and returns immediately with a request_id.
    Poll GET /v1/transcribe/async/{request_id} for the result -- avoids any
    client- or proxy-side timeout on the upload connection since it never
    waits on the job."""
    check_api_key(x_api_key)
    request_id, _job_name, _work_dir = submit_job(
        file, model, language, beam_size, vad_min_silence_ms, hotwords, hotwords_mode, batch_size
    )
    return JSONResponse(
        {"request_id": request_id, "status": "queued", "result_url": f"/v1/transcribe/async/{request_id}"},
        status_code=202,
        headers={"X-Request-Id": request_id},
    )


@app.get("/v1/transcribe/async/{request_id}")
def transcribe_async_result(
    request_id: str = PathParam(..., pattern="^[0-9a-f]{12}$"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Poll for the result of a job submitted via POST /v1/transcribe/async.
    202 {"status": "queued"} while waiting on a free GPU, 202 {"status": "running"}
    once actually processing, 200 with the transcript once it's done, 502 if
    the job failed, 404 for an unknown request_id. Only a successful read
    cleans up the Job and its data (consumed on read); a failure -- either the
    Job itself failing, or it succeeding but producing no output -- leaves
    both in place so `kubectl logs job/<name>` and the raw output dir stay
    inspectable until the Job's own TTL (FAST_JOB_TTL_SECONDS) sweeps them."""
    check_api_key(x_api_key)
    job_name = f"fast-api-{request_id}"
    work_dir = job_paths(request_id)

    try:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
    except client.exceptions.ApiException as e:
        if e.status == 404:
            raise HTTPException(404, f"unknown request_id: {request_id}")
        raise

    if status.succeeded:
        text = read_result(work_dir)  # raises 500 without touching the Job/dir if empty
        cleanup_job(job_name)
        shutil.rmtree(work_dir, ignore_errors=True)
        return PlainTextResponse(
            text, media_type="text/plain", headers={"X-Request-Id": request_id}
        )

    if status.failed:
        raise HTTPException(
            502, f"transcription job failed: {job_name} (inspect: kubectl logs -n {NAMESPACE} job/{job_name})"
        )

    return JSONResponse({"request_id": request_id, "status": job_phase(job_name)}, status_code=202)
