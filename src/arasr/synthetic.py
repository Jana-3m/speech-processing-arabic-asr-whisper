"""Tiny synthetic corpus (tone bursts + dummy Arabic sentences) used ONLY for smoke-testing the pipeline.

It checks I/O, splitting, feature extraction and the training loop run end to end. It is NOT speech:
never report WER obtained on it."""
from __future__ import annotations

import os
from typing import List

import numpy as np

from .audio import SR
from .data import write_manifest

_SENTENCES = ["انا رايح المدرسة النهاردة", "الجو حلو اوي في اسكندرية", "عايز اشرب شاي بالنعناع",
              "مين اللي جاي معانا بكره", "الكتاب ده على الترابيزة", "هنروح السينما بعد الشغل",
              "القهوة دي مظبوطة جدا", "ايه اخبار الامتحانات"]


def make_synthetic_dataset(out_dir: str, n_speakers: int = 12, utts_per_speaker: int = 4, seed: int = 0) -> List[dict]:
    import soundfile as sf

    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    recs = []
    for s in range(n_speakers):
        base = float(rng.uniform(120, 320))
        gender = "female" if s % 2 == 0 else "male"
        for u in range(utts_per_speaker):
            dur = float(rng.uniform(1.5, 5.0))
            t = np.arange(int(dur * SR)) / SR
            env = 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(1.5, 4.0) * t))
            y = (0.3 * env * np.sin(2 * np.pi * base * t)).astype(np.float32)
            path = os.path.join(out_dir, f"spk{s:02d}_{u}.wav")
            sf.write(path, y, SR)
            recs.append({"id": f"spk{s:02d}_{u}", "audio": path, "text": _SENTENCES[int(rng.integers(len(_SENTENCES)))],
                         "duration": dur, "speaker": f"spk{s:02d}", "gender": gender, "source": "synthetic",
                         "dialect": "egyptian"})
    return recs


if __name__ == "__main__":  # python -m arasr.synthetic out_dir
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_data"
    r = make_synthetic_dataset(out)
    write_manifest(r, os.path.join(out, "all.jsonl"))
    print(f"wrote {len(r)} utterances to {out}")
