#!/usr/bin/env python
"""Speaker-disjoint, sentence-disjoint train/dev/test split of any manifest + data report.

    python scripts/split_manifest.py --manifest data/all.jsonl --out-dir data --ratios 0.8 0.1 0.1
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arasr.data import (drop_text_overlap, ensure_durations, filter_records, format_report, read_manifest,
                        split_by_speaker, total_hours, write_manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--min-s", type=float, default=0.5)
    ap.add_argument("--max-s", type=float, default=30.0)
    a = ap.parse_args()

    recs = filter_records(ensure_durations(read_manifest(a.manifest)), a.min_s, a.max_s)
    sp = split_by_speaker(recs, a.ratios, seed=a.seed)
    sp["train"] = drop_text_overlap(sp["train"], [sp["dev"], sp["test"]])
    os.makedirs(a.out_dir, exist_ok=True)
    for name, rs in sp.items():
        write_manifest(rs, os.path.join(a.out_dir, f"{name}.jsonl"))
    report = format_report(sp)
    with open(os.path.join(a.out_dir, "data_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    if total_hours(sp["train"]) < 10:
        print("WARNING: training split is below the 10 h project minimum.")


if __name__ == "__main__":
    main()
