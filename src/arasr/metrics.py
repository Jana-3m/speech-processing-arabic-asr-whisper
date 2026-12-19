"""Evaluation metrics: WER / CER, per-group breakdowns, speaker-level bootstrap CIs, error analysis.

Implemented from scratch (Levenshtein alignment) so that substitution / deletion / insertion counts and
confusion pairs come from the same alignment as the headline numbers. WER can exceed 100 %
(many insertions), as observed for unseen dialects by Talafha et al. (2023).
CER is computed on characters *including* spaces.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Op = Tuple[str, Optional[str], Optional[str]]  # (C|S|D|I, ref_token, hyp_token)


def align(ref: Sequence[str], hyp: Sequence[str]) -> List[Op]:
    """Minimum-edit alignment between two token sequences."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri, row, prow = ref[i - 1], dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prow[j - 1] + cost, prow[j] + 1, row[j - 1] + 1)
    ops: List[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _tokens(text: str, level: str) -> List[str]:
    if level == "word":
        return text.split()
    if level == "char":
        return list(text)
    raise ValueError("level must be 'word' or 'char'")


def count_errors(ref: str, hyp: str, level: str = "word") -> Dict[str, int]:
    ops = align(_tokens(ref, level), _tokens(hyp, level))
    c = Counter(op for op, _, _ in ops)
    return {"S": c["S"], "D": c["D"], "I": c["I"], "C": c["C"],
            "errors": c["S"] + c["D"] + c["I"], "ref_len": c["S"] + c["D"] + c["C"]}


def score(refs: Sequence[str], hyps: Sequence[str], level: str = "word") -> Dict[str, float]:
    """Corpus-level error rate (percent): total errors / total reference tokens."""
    assert len(refs) == len(hyps), "refs and hyps must have the same length"
    tot = Counter()
    for r, h in zip(refs, hyps):
        tot.update(count_errors(r, h, level))
    rate = 100.0 * tot["errors"] / tot["ref_len"] if tot["ref_len"] else float("nan")
    return {"rate": rate, "S": tot["S"], "D": tot["D"], "I": tot["I"], "errors": tot["errors"], "ref_len": tot["ref_len"]}


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    return score(refs, hyps, "word")["rate"]


def cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    return score(refs, hyps, "char")["rate"]


# ----------------------------------------------------------------------------- group analysis
def group_report(rows: Sequence[dict], key: str) -> List[dict]:
    """WER/CER per value of ``key``. Each row needs ``ref`` and ``hyp`` (already normalised)."""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key) or "unknown")].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        w = score([r["ref"] for r in rs], [r["hyp"] for r in rs], "word")
        c = score([r["ref"] for r in rs], [r["hyp"] for r in rs], "char")
        out.append({"group": g, "utterances": len(rs), "speakers": len({r.get("speaker") for r in rs if r.get("speaker")}),
                    "hours": round(sum(float(r.get("duration") or 0) for r in rs) / 3600, 3),
                    "ref_words": w["ref_len"], "WER": w["rate"], "CER": c["rate"], "S": w["S"], "D": w["D"], "I": w["I"]})
    return out


def _per_speaker(rows: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray]:
    errs: Dict[str, int] = defaultdict(int)
    lens: Dict[str, int] = defaultdict(int)
    for i, r in enumerate(rows):
        spk = r.get("speaker") or f"__utt{i}"
        e = count_errors(r["ref"], r["hyp"], "word")
        errs[spk] += e["errors"]
        lens[spk] += e["ref_len"]
    ks = sorted(errs)
    return np.array([errs[k] for k in ks], float), np.array([lens[k] for k in ks], float)


def speaker_bootstrap(rows: Sequence[dict], key: str, n_boot: int = 1000, seed: int = 0) -> List[dict]:
    """95 % bootstrap CI of WER per group, resampling *speakers* (utterances of a speaker are not independent)."""
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key) or "unknown")].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        e, l = _per_speaker(rs)
        s = len(e)
        draws = rng.integers(0, s, size=(n_boot, s))
        rates = 100.0 * e[draws].sum(1) / np.maximum(l[draws].sum(1), 1.0)
        out.append({"group": g, "speakers": s, "WER": 100.0 * e.sum() / max(l.sum(), 1.0),
                    "ci_low": float(np.percentile(rates, 2.5)), "ci_high": float(np.percentile(rates, 97.5))})
    return out


def group_gap(rows: Sequence[dict], key: str, group_a: str, group_b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """WER(group_a) - WER(group_b) with a speaker-level bootstrap 95 % CI.

    If the CI excludes 0 the gap is unlikely to be due to speaker sampling alone. With few speakers per
    group the CI is wide: report it, and treat any conclusion as exploratory."""
    rng = np.random.default_rng(seed)
    ra = [r for r in rows if str(r.get(key) or "unknown") == group_a]
    rb = [r for r in rows if str(r.get(key) or "unknown") == group_b]
    if not ra or not rb:
        raise ValueError("both groups must be non-empty")
    ea, la = _per_speaker(ra)
    eb, lb = _per_speaker(rb)
    da = rng.integers(0, len(ea), size=(n_boot, len(ea)))
    db = rng.integers(0, len(eb), size=(n_boot, len(eb)))
    diffs = 100 * ea[da].sum(1) / np.maximum(la[da].sum(1), 1) - 100 * eb[db].sum(1) / np.maximum(lb[db].sum(1), 1)
    point = 100 * ea.sum() / max(la.sum(), 1) - 100 * eb.sum() / max(lb.sum(), 1)
    return {"a": group_a, "b": group_b, "speakers_a": len(ea), "speakers_b": len(eb), "gap_WER": float(point),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


# ----------------------------------------------------------------------------- error analysis
def confusions(rows: Sequence[dict], top: int = 20) -> Dict[str, List[Tuple[str, int]]]:
    """Most frequent word-level substitutions, deletions and insertions."""
    sub: Counter = Counter()
    dele: Counter = Counter()
    ins: Counter = Counter()
    for r in rows:
        for op, a, b in align(r["ref"].split(), r["hyp"].split()):
            if op == "S":
                sub[f"{a} -> {b}"] += 1
            elif op == "D":
                dele[a] += 1
            elif op == "I":
                ins[b] += 1
    return {"substitutions": sub.most_common(top), "deletions": dele.most_common(top), "insertions": ins.most_common(top)}


def repetition_flags(hyp: str, ref: Optional[str] = None, ngram: int = 3) -> dict:
    """Heuristic detector for the repetitive 'hallucinated' output reported for unseen dialects.

    ``repeat_ratio`` = share of repeated word n-grams; flagged when the hypothesis is long and highly
    repetitive, or far longer than the reference."""
    words = hyp.split()
    grams = [tuple(words[i:i + ngram]) for i in range(max(len(words) - ngram + 1, 0))]
    repeat_ratio = 1.0 - len(set(grams)) / len(grams) if grams else 0.0
    longest_run, run = (1 if words else 0), 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        longest_run = max(longest_run, run)
    length_ratio = None
    flagged = (len(words) >= 12 and repeat_ratio > 0.5) or longest_run >= 6
    if ref is not None:
        rl = max(len(ref.split()), 1)
        length_ratio = len(words) / rl
        flagged = flagged or (len(words) > 3 * rl + 5)
    return {"repeat_ratio": repeat_ratio, "longest_run": longest_run, "length_ratio": length_ratio, "flagged": bool(flagged)}
