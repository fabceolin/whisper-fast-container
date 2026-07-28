#!/usr/bin/env python3
"""Single-file faster-whisper transcription (CTranslate2, GPU).

One process, one GPU, one file -- parallelism across GPUs is handled by the
Kubernetes Job (1 GPU per Job) instead of an in-process worker pool, unlike
~/whisper-saintremy/transcribe_pool.py which this is adapted from.

Output convention matches that script: foo.opus -> foo.opus.txt (append,
don't replace, the extension), written next to the input by default.
"""
import argparse
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-a", "--audio", required=True, help="path to the audio/video file")
    ap.add_argument("--model", default="medium", help="faster-whisper model name")
    ap.add_argument("--language", default="pt", help="spoken language, or 'auto' to detect")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default=None, help="default: float16 on cuda, int8 on cpu")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--vad-min-silence-ms", type=int, default=500)
    ap.add_argument("--output", default=None, help="output path; default <audio>.txt")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    compute_type = args.compute_type or ("float16" if args.device == "cuda" else "int8")
    language = None if args.language == "auto" else args.language

    audio_path = Path(args.audio)
    out_path = Path(args.output) if args.output else audio_path.with_suffix(audio_path.suffix + ".txt")

    print(f"Loading model={args.model} device={args.device} compute_type={compute_type} ...", file=sys.stderr)
    model = WhisperModel(args.model, device=args.device, compute_type=compute_type)

    t0 = time.time()
    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": args.vad_min_silence_ms},
        beam_size=args.beam_size,
    )

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for segment in segments:
            f.write(segment.text.strip() + "\n")
    tmp_path.rename(out_path)

    elapsed = time.time() - t0
    print(
        f"OK {audio_path.name} -> {out_path.name} "
        f"(detected_language={info.language}, {elapsed:.1f}s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
