#!/usr/bin/env python3
"""Single-file GPU transcription (Cohere Transcribe 2.0 default, faster-whisper fallback).

Supports optional `--hotwords` with three modes:
- `llm` (default): fast JSON-diff pass via local Ollama/ollamamq + phonetic-guarded hotwords_merge.
- `acoustic`: 2nd acoustic pass (Qwen3-ASR-1.7B for EN, faster-whisper large-v3 for PT) + hotwords_merge.
- `both`: cascaded `acoustic` -> `llm` (each guarded by hotwords_merge).

Output convention: foo.opus -> foo.opus.txt (append, don't replace, the extension),
written next to the input by default via atomic `.part` rename.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from hotwords_merge import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    llm_hotwords_pass,
    merge,
)

COHERE_ALIASES = {
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}
DEFAULT_QWEN_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B-hf"

_PT_HINTS = {
    "que", "não", "nao", "para", "com", "uma", "isso", "aqui", "então", "entao",
    "você", "voce", "está", "esta", "gente", "porque", "também", "tambem",
}
_EN_HINTS = {
    "the", "and", "that", "this", "with", "for", "are", "have", "they", "from",
    "about", "just", "would", "think", "going", "what", "when", "where",
}


def resolve_cohere_model(name: str) -> str | None:
    if name in COHERE_ALIASES:
        return COHERE_ALIASES[name]
    if name.startswith("CohereLabs/cohere-transcribe"):
        return name
    return None


def guess_effective_language(requested_language: str, text: str) -> str:
    if requested_language and requested_language not in ("auto",):
        return requested_language.lower()
    words = re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower())
    pt_score = sum(1 for w in words if w in _PT_HINTS)
    en_score = sum(1 for w in words if w in _EN_HINTS)
    return "pt" if pt_score > en_score else "en"


def decode_to_wav16k(audio_path: Path, wav_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(audio_path),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav_path),
        ],
        check=True,
    )


def _load_pretrained(cls, model_id: str, **kwargs):
    """Load from local HF cache without hitting network (avoids 429 retries); download on cache miss."""
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(model_id, **kwargs)


def transcribe_cohere(
    wav_path: Path,
    model_id: str,
    language: str | None,
    device: str,
    batch_size: int,
    transcript_mode: str = "clean",
) -> str:
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    wav, _sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading model={model_id} device={device} dtype={dtype} ...", file=sys.stderr)
    processor = _load_pretrained(AutoProcessor, model_id)
    model = _load_pretrained(AutoModelForSpeechSeq2Seq, model_id, dtype=dtype).to(device).eval()

    inputs = processor.apply_transcription_request(
        wav, language=language, transcript_mode=transcript_mode
    )
    n_chunks = inputs["input_features"].shape[0]
    chunk_texts: list[str] = []

    with torch.inference_mode():
        for i in range(0, n_chunks, batch_size):
            j = min(i + batch_size, n_chunks)
            mb = {
                "input_features": inputs["input_features"][i:j].to(device, dtype=dtype),
                "attention_mask": inputs["attention_mask"][i:j].to(device),
                "decoder_input_ids": inputs["decoder_input_ids"][i:j].to(device),
            }
            out = model.generate(**mb)
            chunk_texts.extend(processor.decode(out, skip_special_tokens=True))

    del model, processor
    if device == "cuda":
        torch.cuda.empty_cache()

    return " ".join(t.strip() for t in chunk_texts if t.strip())


def transcribe_faster_whisper(
    audio_path: Path,
    model_name: str,
    language: str | None,
    device: str,
    compute_type: str | None,
    beam_size: int,
    vad_min_silence_ms: int,
    hotwords: str | None = None,
) -> tuple[str, str]:
    from faster_whisper import WhisperModel

    ctype = compute_type or ("float16" if device == "cuda" else "int8")
    print(
        f"Loading faster-whisper model={model_name} device={device} compute_type={ctype} ...",
        file=sys.stderr,
    )
    model = WhisperModel(model_name, device=device, compute_type=ctype)
    kwargs = {
        "language": language,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": vad_min_silence_ms},
        "beam_size": beam_size,
    }
    if hotwords:
        kwargs["hotwords"] = hotwords
    segments, info = model.transcribe(str(audio_path), **kwargs)
    lines = [seg.text.strip() for seg in segments if seg.text.strip()]
    del model
    return "\n".join(lines), info.language


def run_qwen3_acoustic_pass(
    wav_path: Path,
    language: str | None,
    hotwords: str,
    device: str,
    batch_size: int = 4,
    max_chunk_s: float = 45.0,
    model_id: str = DEFAULT_QWEN_ASR_MODEL,
) -> str:
    import soundfile as sf
    import torch
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    spans = get_speech_timestamps(
        wav, vad_options=VadOptions(min_silence_duration_ms=500), sampling_rate=sr
    )
    if not spans:
        return ""
    max_samples = int(max_chunk_s * sr)
    pad_samples = int(0.25 * sr)
    n = len(wav)

    chunks = []
    cur_start, cur_end = spans[0]["start"], spans[0]["end"]
    for sp in spans[1:]:
        if (sp["end"] - cur_start) <= max_samples:
            cur_end = sp["end"]
        else:
            chunks.append(wav[max(0, cur_start - pad_samples) : min(n, cur_end + pad_samples)])
            cur_start, cur_end = sp["start"], sp["end"]
    chunks.append(wav[max(0, cur_start - pad_samples) : min(n, cur_end + pad_samples)])

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading acoustic hotwords pass model={model_id} ...", file=sys.stderr)
    processor = _load_pretrained(AutoProcessor, model_id)
    model = _load_pretrained(AutoModelForMultimodalLM, model_id, dtype=dtype).to(device).eval()

    prompt_str = f"Vocabulary: {hotwords}"
    out_texts: list[str] = []
    with torch.inference_mode():
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            langs = [language] * len(batch) if language else None
            prompts = [prompt_str] * len(batch)
            inputs = processor.apply_transcription_request(
                audio=batch, language=langs, prompt=prompts
            ).to(device, dtype=dtype)
            out_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            if language:
                decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
            else:
                decoded = [
                    processor.decode(g, return_format="transcription_only") for g in gen_ids
                ]
            for txt in decoded:
                if "<asr_text>" in txt:
                    txt = txt.split("<asr_text>", 1)[1]
                if txt.strip():
                    out_texts.append(txt.strip())

    del model, processor
    if device == "cuda":
        torch.cuda.empty_cache()

    return " ".join(out_texts)


def run_acoustic_hotwords_pass(
    wav_path: Path,
    audio_path: Path,
    effective_lang: str,
    hotwords: str,
    device: str,
    compute_type: str | None,
    beam_size: int,
    vad_min_silence_ms: int,
) -> str:
    if effective_lang == "pt":
        boosted, _ = transcribe_faster_whisper(
            audio_path=audio_path,
            model_name="large-v3",
            language="pt",
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_min_silence_ms=vad_min_silence_ms,
            hotwords=hotwords,
        )
        return boosted
    return run_qwen3_acoustic_pass(
        wav_path=wav_path,
        language=effective_lang,
        hotwords=hotwords,
        device=device,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-a", "--audio", required=True, help="path to the audio/video file")
    ap.add_argument("--model", default="cohere-transcribe-2.0", help="cohere-transcribe-2.0 or faster-whisper model name")
    ap.add_argument("--language", default="auto", help="spoken language (pt, en, ...), or 'auto' to detect")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default=None, help="faster-whisper only; default: float16 on cuda, int8 on cpu")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--vad-min-silence-ms", type=int, default=500)
    ap.add_argument("--hotwords", default="", help="comma-separated glossary terms / proper nouns")
    ap.add_argument("--hotwords-mode", default="llm", choices=["llm", "acoustic", "both"])
    ap.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL))
    ap.add_argument("--ollama-model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL))
    ap.add_argument("--output", default=None, help="output path; default <audio>.txt")
    args = ap.parse_args()

    language = None if args.language in ("", "auto") else args.language
    audio_path = Path(args.audio)
    out_path = Path(args.output) if args.output else audio_path.with_suffix(audio_path.suffix + ".txt")
    hotwords = args.hotwords.strip()

    t0 = time.time()
    cohere_id = resolve_cohere_model(args.model)

    with tempfile.TemporaryDirectory(prefix="whisper-fast-") as tmpdir:
        wav_path = Path(tmpdir) / "audio_16k.wav"
        if cohere_id:
            decode_to_wav16k(audio_path, wav_path)
            text = transcribe_cohere(
                wav_path=wav_path,
                model_id=cohere_id,
                language=language,
                device=args.device,
                batch_size=args.batch_size,
            )
            detected_lang = guess_effective_language(args.language, text)
        else:
            text, detected_lang = transcribe_faster_whisper(
                audio_path=audio_path,
                model_name=args.model,
                language=language,
                device=args.device,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                vad_min_silence_ms=args.vad_min_silence_ms,
            )

        if hotwords:
            if args.hotwords_mode in ("acoustic", "both"):
                if not wav_path.exists():
                    decode_to_wav16k(audio_path, wav_path)
                boosted = run_acoustic_hotwords_pass(
                    wav_path=wav_path,
                    audio_path=audio_path,
                    effective_lang=detected_lang,
                    hotwords=hotwords,
                    device=args.device,
                    compute_type=args.compute_type,
                    beam_size=args.beam_size,
                    vad_min_silence_ms=args.vad_min_silence_ms,
                )
                text, ac_fixes = merge(text, boosted, hotwords, require_phonetic=False)
                print(f"hotwords[acoustic]: {len(ac_fixes)} fixes", file=sys.stderr)
                for old, new in ac_fixes:
                    print(f"  acoustic: {old!r} -> {new!r}", file=sys.stderr)

            if args.hotwords_mode in ("llm", "both"):
                text, llm_fixes = llm_hotwords_pass(
                    plain=text,
                    hotwords=hotwords,
                    ollama_url=args.ollama_url,
                    ollama_model=args.ollama_model,
                )
                print(f"hotwords[llm]: {len(llm_fixes)} fixes", file=sys.stderr)
                for old, new in llm_fixes:
                    print(f"  llm: {old!r} -> {new!r}", file=sys.stderr)

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    tmp_path.write_text(text.strip() + "\n", encoding="utf-8")
    tmp_path.rename(out_path)

    elapsed = time.time() - t0
    print(
        f"OK {audio_path.name} -> {out_path.name} "
        f"(model={args.model}, language={detected_lang}, {elapsed:.1f}s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
