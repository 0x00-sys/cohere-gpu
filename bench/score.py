"""Compute WER, RTFx, and per-clip latency percentiles across one or more evaluation result files.

Usage:
    python bench/score.py <refs.jsonl> <results.jsonl>...
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

normalize = EnglishTextNormalizer({})


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def main() -> None:
    lines = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    refs = {r["id"]: r["ref"] for r in lines}
    durs = {r["id"]: r["dur"] for r in lines}
    print(f"{'run':34} {'clips':>5} {'WER':>6} {'RTFx':>6} {'p50 ms':>7} {'p95 ms':>7} {'load s':>6}")
    for path in map(Path, sys.argv[2:]):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        meta_path = path.with_name(path.name + ".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        errors = words = 0
        procs, audio = [], 0.0
        failed = 0
        for row in rows:
            if "hyp" not in row:
                failed += 1
                continue
            ref = normalize(refs[row["id"]]).split()
            errors += edits(ref, normalize(row["hyp"]).split())
            words += len(ref)
            procs.append(row["proc_s"])
            audio += durs[row["id"]]
        missing = len(refs) - len(rows)
        procs.sort()
        rtfx = audio / sum(procs) if audio else float("nan")
        p50 = statistics.median(procs) * 1000 if procs else float("nan")
        p95 = procs[min(int(len(procs) * 0.95), len(procs) - 1)] * 1000 if procs else float("nan")
        wer = errors / words if words else float("nan")
        print(
            f"{path.stem:34} {len(rows):>5} {wer:>6.2%} {rtfx:>6.0f} {p50:>7.1f} {p95:>7.1f} "
            f"{meta.get('load_s', float('nan')):>6.2f}"
            + (f"  ({failed} failed)" if failed else "")
            + (f"  ({missing} not run)" if missing else "")
        )


if __name__ == "__main__":
    main()
