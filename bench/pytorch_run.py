"""PyTorch reference benchmark runner (CUDA or CPU) for apples-to-apples comparison with cohere-gpu.

Usage:
    python bench/pytorch_run.py --manifest m.jsonl --out r.jsonl [--model nano|2b|<hf-id>] [--verbatim] [--compile]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODELS = {
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "2b": "CohereLabs/cohere-transcribe-2.0",
}


def read_audio(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {rate}")
    return audio


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", default="nano")
    p.add_argument("--verbatim", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    model_id = MODELS.get(args.model, args.model)
    mode = "verbatim" if args.verbatim else "clean"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype] if device == "cuda" else torch.float32

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
    if args.compile and device == "cuda":
        model = torch.compile(model, mode="reduce-overhead")
    load_s = time.monotonic() - t0
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
    print(f"loaded {model_id} in {load_s:.2f} s on {device} ({gpu_name}, {dtype})", flush=True)

    def transcribe(samples: np.ndarray) -> str:
        inputs = processor.apply_transcription_request(samples, language="en", transcript_mode=mode)
        chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(device, dtype=dtype)
        with torch.inference_mode():
            out = model.generate(**inputs)
        if device == "cuda":
            torch.cuda.synchronize()
        kwargs = {} if chunk_index is None else {"audio_chunk_index": chunk_index}
        return processor.decode(out, skip_special_tokens=True, **kwargs)[0].strip()

    clips = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        clips = clips[: args.limit]
    # Warm-up
    transcribe(read_audio(clips[0]["wav"]))
    if args.compile:
        transcribe(read_audio(clips[0]["wav"]))

    failed, audio_s, proc_s = 0, 0.0, 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for n, clip in enumerate(clips, 1):
            try:
                samples = read_audio(clip["wav"])
                t = time.monotonic()
                hyp = transcribe(samples)
                s = time.monotonic() - t
                row = {"id": clip["id"], "hyp": hyp, "proc_s": s, "dur": len(samples) / 16000}
                audio_s += len(samples) / 16000
                proc_s += s
            except Exception as exc:  # noqa: BLE001
                failed += 1
                row = {"id": clip["id"], "error": f"{type(exc).__name__}: {exc}"}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 100 == 0 or n == len(clips):
                print(f"{n}/{len(clips)} done", flush=True)

    meta = {
        "engine": "transformers-compiled" if args.compile else "transformers",
        "model": model_id,
        "mode": mode,
        "device": device,
        "gpu": gpu_name,
        "dtype": str(dtype),
        "transformers": version("transformers"),
        "torch": version("torch"),
        "load_s": load_s,
        "clips": len(clips),
        "failed": failed,
        "audio_s": audio_s,
        "proc_s": proc_s,
    }
    args.out.with_name(args.out.name + ".meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{audio_s:.1f} s of audio in {proc_s:.2f} s: {audio_s / max(proc_s, 1e-9):.0f}x real time")


if __name__ == "__main__":
    main()
