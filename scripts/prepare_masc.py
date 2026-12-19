#!/usr/bin/env python
"""Stream a subset of MASC (pain/MASC, CC-BY-4.0, Arabic YouTube speech) into local wav files + manifests.

Needs a Hugging Face login (`huggingface-cli login`) and a one-time click on "Access repository" on
https://huggingface.co/datasets/pain/MASC (agree not to identify speakers).

    python scripts/prepare_masc.py --out-dir data --target-hours 15

MASC has no speaker/gender/age fields. We use `video_id` as a *speaker proxy* so that no video appears in both
train and test (speaker-disjoint split) and `type` (clean/noisy) as the "source" group for the per-group report.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arasr.data import (drop_text_overlap, filter_records, format_report, split_by_speaker, write_manifest)


def collect(rows, out_dir, target_hours, min_s=0.5, max_s=30.0, clean_only=True, sr=16000):
    """rows: iterable of dicts with audio{array,sampling_rate}, text, video_id, type. Writes wavs, returns records."""
    import numpy as np
    import soundfile as sf
    os.makedirs(os.path.join(out_dir, "wav"), exist_ok=True)
    recs, hours = [], 0.0
    for i, r in enumerate(rows):
        if clean_only and r.get("type") not in (None, "c"):
            continue
        text = (r.get("text") or "").strip()
        a = r["audio"]
        y = np.asarray(a["array"], dtype="float32")
        if a["sampling_rate"] != sr:
            import librosa
            y = librosa.resample(y, orig_sr=a["sampling_rate"], target_sr=sr)
        d = len(y) / sr
        if not text or d < min_s or d > max_s:
            continue
        p = os.path.join(out_dir, "wav", f"masc_{i:07d}.wav")
        sf.write(p, y, sr)
        recs.append({"id": f"masc_{i:07d}", "audio": p, "text": text, "duration": d,
                     "speaker": str(r.get("video_id") or f"v{i}"), "gender": None, "age": None, "accent": None,
                     "dialect": None, "source": "clean" if r.get("type") in (None, "c") else "noisy"})
        hours += d / 3600
        if hours >= target_hours:
            break
    return recs


def finish(recs, out_dir, seed=13):
    recs = filter_records(recs)
    sp = split_by_speaker(recs, seed=seed)
    sp["train"] = drop_text_overlap(sp["train"], [sp["dev"], sp["test"]])
    write_manifest(recs, os.path.join(out_dir, "all.jsonl"))
    for n, rs in sp.items():
        write_manifest(rs, os.path.join(out_dir, f"{n}.jsonl"))
    rep = format_report(sp)
    with open(os.path.join(out_dir, "data_report.md"), "w", encoding="utf-8") as f:
        f.write(rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--target-hours", type=float, default=15.0)
    ap.add_argument("--include-noisy", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    from datasets import Audio, load_dataset
    ds = load_dataset("pain/MASC", split="train", streaming=True, trust_remote_code=True)  # needs datasets<4 (MASC uses a loading script)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000)).shuffle(seed=a.seed, buffer_size=2000)
    first = next(iter(ds))
    print("MASC fields:", {k: (type(v).__name__) for k, v in first.items()})
    recs = collect(ds, a.out_dir, a.target_hours * 1.1, clean_only=not a.include_noisy)
    if not recs:
        raise SystemExit("No usable clips collected: check the field names printed above (expected audio, text, video_id, type).")
    print(finish(recs, a.out_dir, a.seed))


if __name__ == "__main__":
    main()
