"""Evaluate a Whisper model (zero-shot or fine-tuned) on a manifest.

    python -m arasr.evaluate --model openai/whisper-small --manifest data/test.jsonl --out results/zero_shot_small
    python -m arasr.evaluate --model outputs/whisper_small/final --manifest data/test.jsonl --out results/ft_small \
        --group-by gender,accent,source

Outputs (in --out):
    predictions.jsonl     raw + normalised reference/hypothesis per utterance, confidence, repetition flag
    metrics.json          overall WER/CER (paper normalisation AND orthographic normalisation), speed, per-group tables
    groups_<field>.csv    WER/CER/S/D/I per group, with speaker-level bootstrap 95 % CI
    confusions.json       top substitutions / deletions / insertions
    report.md             human-readable summary (paste into the documentation)
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from typing import List

from .audio import SR, load_audio
from .data import filter_records, read_manifest, total_hours
from .metrics import (cer, confusions, group_gap, group_report, repetition_flags, score, speaker_bootstrap, wer)
from .text import ORTHOGRAPHIC, PAPER, normalize

log = logging.getLogger("arasr.evaluate")


def _write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate_rows(rows: List[dict], group_by: List[str], n_boot: int = 1000) -> dict:
    """Metrics from rows that already contain normalised ``ref`` / ``hyp`` (paper normalisation) and
    ``ref_orth`` / ``hyp_orth`` (orthographic normalisation)."""
    refs, hyps = [r["ref"] for r in rows], [r["hyp"] for r in rows]
    orth = [{**r, "ref": r["ref_orth"], "hyp": r["hyp_orth"]} for r in rows]
    result = {
        "utterances": len(rows),
        "WER": wer(refs, hyps), "CER": cer(refs, hyps),
        "WER_orthographic": wer([r["ref"] for r in orth], [r["hyp"] for r in orth]),
        "CER_orthographic": cer([r["ref"] for r in orth], [r["hyp"] for r in orth]),
        "error_breakdown": {k: v for k, v in score(refs, hyps).items() if k in ("S", "D", "I", "errors", "ref_len")},
        "repetition_flagged_utterances": sum(1 for r in rows if r.get("repetition_flag")),
        "groups": {}, "gaps": {},
    }
    for field in group_by:
        if not any(r.get(field) for r in rows):
            continue
        table = group_report(rows, field)
        ci = {c["group"]: c for c in speaker_bootstrap(rows, field, n_boot=n_boot)}
        for t in table:
            t["WER_ci_low"], t["WER_ci_high"] = ci[t["group"]]["ci_low"], ci[t["group"]]["ci_high"]
        result["groups"][field] = table
        valid = [t["group"] for t in table if t["group"] != "unknown" and t["utterances"] >= 5]
        if len(valid) == 2:
            result["gaps"][field] = group_gap(rows, field, valid[0], valid[1], n_boot=2 * n_boot)
    return result


def write_report(path: str, model: str, res: dict, speed: dict, conf: dict) -> None:
    L = [f"# Evaluation report: `{model}`", "",
         f"Utterances: {res['utterances']}   |   audio: {speed['audio_hours']:.2f} h   |   "
         f"decoding RTF: {speed['rtf']:.3f} on {speed['device']}", "",
         "| metric | value |", "|---|---|",
         f"| WER (paper normalisation) | {res['WER']:.2f} |", f"| CER (paper normalisation) | {res['CER']:.2f} |",
         f"| WER (orthographic normalisation) | {res['WER_orthographic']:.2f} |",
         f"| CER (orthographic normalisation) | {res['CER_orthographic']:.2f} |",
         f"| substitutions / deletions / insertions | {res['error_breakdown']['S']} / {res['error_breakdown']['D']} / {res['error_breakdown']['I']} |",
         f"| utterances flagged as repetitive output | {res['repetition_flagged_utterances']} |"]
    for field, table in res["groups"].items():
        L += ["", f"## By {field}", "", "| group | utts | speakers | hours | WER | 95% CI (speaker bootstrap) | CER |", "|---|---|---|---|---|---|---|"]
        for t in table:
            L.append(f"| {t['group']} | {t['utterances']} | {t['speakers']} | {t['hours']:.2f} | {t['WER']:.2f} | "
                     f"{t['WER_ci_low']:.1f} - {t['WER_ci_high']:.1f} | {t['CER']:.2f} |")
        if field in res["gaps"]:
            g = res["gaps"][field]
            L.append(f"\nGap WER({g['a']}) - WER({g['b']}) = {g['gap_WER']:.2f} points "
                     f"(95% CI {g['ci_low']:.1f} to {g['ci_high']:.1f}; {g['speakers_a']} vs {g['speakers_b']} speakers). "
                     "If the interval contains 0 the gap is not distinguishable from speaker sampling noise.")
    for name in ("substitutions", "deletions", "insertions"):
        L += ["", f"## Top {name}", ""] + [f"- {k}: {v}" for k, v in conf[name][:10]]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or local path (e.g. outputs/whisper_small/final)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--beam-size", type=int, default=1, help="1 = greedy")
    ap.add_argument("--group-by", default="gender,age,accent,dialect,source")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from .infer import Transcriber

    records = filter_records(read_manifest(args.manifest), min_s=0.3, max_s=30.0)
    if args.max_samples:
        records = records[: args.max_samples]
    os.makedirs(args.out, exist_ok=True)
    tr = Transcriber(args.model, device=args.device)

    rows, t0 = [], time.time()
    for i in range(0, len(records), args.batch_size):
        batch = records[i:i + args.batch_size]
        arrays = [load_audio(r["audio"], SR, offset=r.get("offset", 0.0),
                             duration=r.get("duration") if r.get("offset") is not None else None) for r in batch]
        preds = tr.transcribe_arrays(arrays, beam_size=args.beam_size, batch_size=len(arrays))
        for r, (hyp_raw, conf) in zip(batch, preds):
            hyp = normalize(hyp_raw, PAPER)
            ref = normalize(r["text"], PAPER)
            rows.append({**{k: r.get(k) for k in ("id", "speaker", "gender", "age", "accent", "dialect", "source", "duration")},
                         "ref_raw": r["text"], "hyp_raw": hyp_raw, "ref": ref, "hyp": hyp,
                         "ref_orth": normalize(r["text"], ORTHOGRAPHIC), "hyp_orth": normalize(hyp_raw, ORTHOGRAPHIC),
                         "confidence": conf, "repetition_flag": repetition_flags(hyp, ref)["flagged"]})
        log.info("%d / %d", min(i + args.batch_size, len(records)), len(records))
    elapsed = time.time() - t0

    group_by = [g for g in args.group_by.split(",") if g]
    res = evaluate_rows(rows, group_by, n_boot=args.n_boot)
    audio_h = total_hours(records)
    speed = {"audio_hours": audio_h, "wall_seconds": elapsed, "rtf": elapsed / max(audio_h * 3600, 1e-9),
             "device": tr.device, "beam_size": args.beam_size, "batch_size": args.batch_size}
    conf = confusions(rows)
    with open(os.path.join(args.out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "manifest": args.manifest, **res, "speed": speed}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "confusions.json"), "w", encoding="utf-8") as f:
        json.dump(conf, f, ensure_ascii=False, indent=2)
    for field, table in res["groups"].items():
        _write_csv(os.path.join(args.out, f"groups_{field}.csv"), table)
    write_report(os.path.join(args.out, "report.md"), args.model, res, speed, conf)
    print(f"WER {res['WER']:.2f}  CER {res['CER']:.2f}  (orthographic WER {res['WER_orthographic']:.2f})  -> {args.out}/report.md")


if __name__ == "__main__":
    main()
