#!/usr/bin/env python
"""Build manifests from a locally downloaded Mozilla Common Voice *Arabic* release.

Download the Arabic release yourself (it requires accepting Mozilla's terms; check the current hosting
location), unpack it, then:

    python scripts/prepare_commonvoice.py --cv-dir /path/to/cv-corpus/ar --describe        # look at metadata first
    python scripts/prepare_commonvoice.py --cv-dir /path/to/cv-corpus/ar --out-dir data --target-hours 50

Common Voice is multi-dialect Arabic with optional self-reported accent / gender / age. The share of Egyptian
speakers is NOT guaranteed: run --describe, and use --accent-contains to focus on a variety if the label allows it.
"""
import argparse
import csv
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arasr.data import (drop_text_overlap, ensure_durations, filter_records, format_report, split_by_speaker,
                        write_manifest)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def load_durations(cv_dir):
    p = os.path.join(cv_dir, "clip_durations.tsv")
    if not os.path.exists(p):
        return {}
    out = {}
    for r in read_tsv(p):
        try:
            out[r["clip"]] = float(r["duration[ms]"]) / 1000.0
        except (KeyError, ValueError):
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-dir", required=True)
    ap.add_argument("--tsv", default="validated.tsv")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--target-hours", type=float, default=50.0, help="stop adding speakers once this many hours are selected")
    ap.add_argument("--min-up-votes", type=int, default=2)
    ap.add_argument("--accent-contains", default=None, help="keep only rows whose accent field contains this text")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--describe", action="store_true", help="print metadata distributions and exit")
    a = ap.parse_args()

    rows = read_tsv(os.path.join(a.cv_dir, a.tsv))
    rows = [r for r in rows if int(r.get("up_votes") or 0) >= a.min_up_votes and int(r.get("down_votes") or 0) == 0]
    if a.accent_contains:
        rows = [r for r in rows if a.accent_contains.lower() in (r.get("accents") or r.get("accent") or "").lower()]
    if a.describe:
        for field in ("gender", "age", "accents", "variant", "locale"):
            if rows and field in rows[0]:
                print(field, Counter(r[field] or "unknown" for r in rows).most_common(15))
        print("clips:", len(rows), " speakers:", len({r["client_id"] for r in rows}))
        return

    durs = load_durations(a.cv_dir)
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["client_id"]].append(r)
    spks = sorted(by_spk)
    random.Random(a.seed).shuffle(spks)

    recs, hours = [], 0.0
    for s in spks:
        for r in by_spk[s]:
            d = durs.get(r["path"])
            recs.append({"id": os.path.splitext(r["path"])[0], "audio": os.path.join(a.cv_dir, "clips", r["path"]),
                         "text": r["sentence"], "duration": d, "speaker": s, "gender": r.get("gender") or None,
                         "age": r.get("age") or None, "accent": r.get("accents") or r.get("accent") or None,
                         "dialect": None, "source": "common_voice"})
            hours += (d or 4.5) / 3600  # rough estimate until real durations are read below
        if hours >= a.target_hours * 1.05:
            break
    print(f"selected {len(recs)} clips from speakers; reading durations ...")
    recs = filter_records(ensure_durations(recs))
    sp = split_by_speaker(recs, seed=a.seed)
    sp["train"] = drop_text_overlap(sp["train"], [sp["dev"], sp["test"]])
    os.makedirs(a.out_dir, exist_ok=True)
    write_manifest(recs, os.path.join(a.out_dir, "all.jsonl"))
    for n, rs in sp.items():
        write_manifest(rs, os.path.join(a.out_dir, f"{n}.jsonl"))
    rep = format_report(sp)
    with open(os.path.join(a.out_dir, "data_report.md"), "w", encoding="utf-8") as f:
        f.write(rep)
    print(rep)


if __name__ == "__main__":
    main()
