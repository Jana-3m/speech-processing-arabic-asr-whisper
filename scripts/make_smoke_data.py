#!/usr/bin/env python
"""Create tiny synthetic data + splits so `python -m arasr.train --config configs/smoke_test.yaml --allow-small`
can be run to check the pipeline end to end. The audio is tones, not speech: do not report its WER."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arasr.data import split_by_speaker, write_manifest
from arasr.synthetic import make_synthetic_dataset

out = "synthetic_data"
recs = make_synthetic_dataset(os.path.join(out, "wav"), n_speakers=24, utts_per_speaker=4)
write_manifest(recs, os.path.join(out, "all.jsonl"))
for n, rs in split_by_speaker(recs).items():
    write_manifest(rs, os.path.join(out, f"{n}.jsonl"))
print("synthetic data written to", out)
