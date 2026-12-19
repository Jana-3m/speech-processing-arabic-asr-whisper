#!/usr/bin/env python
"""Convert a Kaldi-style data directory (wav.scp, segments, text, utt2spk) into a manifest.

Useful for MGB-style corpora after you have converted them to Kaldi format (the official MGB releases ship their own
XML/audio layout; convert them first - this script does not parse the XML).

    python scripts/prepare_kaldi_dir.py --kaldi-dir data/mgb3_train --out data/mgb3_train.jsonl --source mgb3 --dialect egyptian

wav.scp lines must be `<recording-id> <path>`; piped commands (ending in '|') are not supported.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arasr.data import ensure_durations, write_manifest


def read_kv(path):
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(maxsplit=1)
            if len(parts) == 2:
                d[parts[0]] = parts[1]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaldi-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--dialect", default=None)
    a = ap.parse_args()
    d = a.kaldi_dir
    wav = read_kv(os.path.join(d, "wav.scp"))
    text = read_kv(os.path.join(d, "text"))
    utt2spk = read_kv(os.path.join(d, "utt2spk")) if os.path.exists(os.path.join(d, "utt2spk")) else {}
    segs = {}
    if os.path.exists(os.path.join(d, "segments")):
        for line in open(os.path.join(d, "segments"), encoding="utf-8"):
            u, rec, s, e = line.split()
            segs[u] = (rec, float(s), float(e))
    recs = []
    for u, t in text.items():
        if segs:
            rec, s, e = segs[u]
            path, offset, dur = wav[rec], s, e - s
        else:
            path, offset, dur = wav[u], None, None
        if path.strip().endswith("|"):
            raise SystemExit("piped wav.scp entries are not supported; convert to real audio files first")
        recs.append({"id": u, "audio": path.strip(), "text": t, "duration": dur, "offset": offset,
                     "speaker": utt2spk.get(u), "dialect": a.dialect, "source": a.source})
    write_manifest(ensure_durations(recs), a.out)
    print(f"wrote {len(recs)} utterances to {a.out}")


if __name__ == "__main__":
    main()
