"""Manifest I/O, dataset statistics, speaker-disjoint splitting and the training Dataset.

A manifest is a JSON-lines file; each line is one utterance:
    {"id": "...", "audio": "/path/clip.mp3", "text": "...", "duration": 4.2,
     "speaker": "spk17", "gender": "female", "age": "twenties", "accent": "...",
     "dialect": "egyptian", "source": "common_voice", "offset": 0.0}
Only ``id``, ``audio``, ``text`` and ``duration`` are required. ``offset`` (seconds) lets a record point to
a segment inside a long recording (e.g. Kaldi-style data). The other fields are optional metadata that
the evaluation module uses for per-group (bias) breakdowns.
"""
from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .audio import Augmenter, SR, load_audio
from .text import NormConfig, PAPER, normalize

log = logging.getLogger(__name__)

try:  # allow unit tests without torch installed
    from torch.utils.data import Dataset as _Base
except ImportError:  # pragma: no cover
    _Base = object


# ----------------------------------------------------------------------------- manifest I/O
def read_manifest(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_manifest(records: Iterable[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ensure_durations(records: List[dict]) -> List[dict]:
    """Fill in missing ``duration`` fields by reading the audio headers."""
    missing = [r for r in records if not r.get("duration")]
    if not missing:
        return records
    import soundfile as sf

    for r in missing:
        try:
            if r.get("offset") is not None and r.get("duration") is None:
                raise ValueError("segment record without duration")
            info = sf.info(r["audio"])
            r["duration"] = float(info.frames) / float(info.samplerate)
        except Exception:
            try:
                import librosa

                r["duration"] = float(librosa.get_duration(path=r["audio"]))
            except Exception:
                log.warning("Could not read duration for %s", r.get("audio"))
                r["duration"] = 0.0
    return records


def total_hours(records: Iterable[dict]) -> float:
    return sum(float(r.get("duration") or 0.0) for r in records) / 3600.0


def filter_records(records: Iterable[dict], min_s: float = 0.5, max_s: float = 30.0, require_text: bool = True,
                   norm: NormConfig = PAPER) -> List[dict]:
    """Keep utterances that fit Whisper's 30 s window and still have text after normalisation."""
    out = []
    for r in records:
        d = float(r.get("duration") or 0.0)
        if d < min_s or d > max_s:
            continue
        if require_text and not normalize(r.get("text", ""), norm):
            continue
        out.append(r)
    return out


# ----------------------------------------------------------------------------- splitting
def split_by_speaker(records: Sequence[dict], ratios: Sequence[float] = (0.8, 0.1, 0.1),
                     names: Sequence[str] = ("train", "dev", "test"), seed: int = 13) -> Dict[str, List[dict]]:
    """Speaker-disjoint split balanced by duration. No speaker appears in more than one split.

    Records without a ``speaker`` field are treated as their own speaker (a warning is logged,
    because then speaker leakage cannot be excluded)."""
    by_spk: Dict[str, List[dict]] = defaultdict(list)
    no_spk = 0
    for r in records:
        spk = r.get("speaker")
        if not spk:
            no_spk += 1
            spk = "__utt__" + str(r["id"])
        by_spk[spk].append(r)
    if no_spk:
        log.warning("%d records have no speaker id: speaker-disjointness cannot be guaranteed for them", no_spk)
    speakers = sorted(by_spk)
    random.Random(seed).shuffle(speakers)
    total = sum(float(r["duration"]) for r in records)
    target = {n: total * x for n, x in zip(names, ratios)}
    got = {n: 0.0 for n in names}
    out: Dict[str, List[dict]] = {n: [] for n in names}
    for s in speakers:
        dur = sum(float(r["duration"]) for r in by_spk[s])
        name = max(names, key=lambda k: target[k] - got[k])
        out[name].extend(by_spk[s])
        got[name] += dur
    for n in names:
        if not out[n]:
            log.warning("split '%s' is empty (too few speakers?)", n)
    return out


def drop_text_overlap(train: Sequence[dict], heldout: Iterable[Sequence[dict]], norm: NormConfig = PAPER) -> List[dict]:
    """Remove training utterances whose normalised sentence also occurs in dev/test.

    Common Voice reuses sentences across speakers, so a speaker-disjoint split alone still leaks text."""
    banned = set()
    for split in heldout:
        banned.update(normalize(r["text"], norm) for r in split)
    return [r for r in train if normalize(r["text"], norm) not in banned]


# ----------------------------------------------------------------------------- statistics
def describe_records(records: Sequence[dict], fields: Sequence[str] = ("gender", "age", "accent", "dialect", "source")) -> dict:
    """Utterance/hour/speaker counts and per-field distributions (used for the data audit)."""
    spk = {r.get("speaker") for r in records if r.get("speaker")}
    out = {"utterances": len(records), "hours": round(total_hours(records), 3), "speakers": len(spk)}
    for f in fields:
        hrs: Counter = Counter()
        cnt: Counter = Counter()
        for r in records:
            v = r.get(f) or "unknown"
            hrs[v] += float(r.get("duration") or 0.0) / 3600.0
            cnt[v] += 1
        if len(cnt) > 1 or "unknown" not in cnt:
            out[f] = {k: {"utterances": cnt[k], "hours": round(hrs[k], 3)} for k in sorted(cnt)}
    return out


def format_report(splits: Dict[str, Sequence[dict]]) -> str:
    lines = ["# Data report", "", "| split | utterances | hours | speakers |", "|---|---|---|---|"]
    for name, recs in splits.items():
        d = describe_records(recs)
        lines.append(f"| {name} | {d['utterances']} | {d['hours']:.2f} | {d['speakers']} |")
    for name, recs in splits.items():
        d = describe_records(recs)
        for f in ("gender", "age", "accent", "dialect", "source"):
            if f in d:
                lines += ["", f"**{name} / {f}**", "", "| value | utterances | hours |", "|---|---|---|"]
                lines += [f"| {k} | {v['utterances']} | {v['hours']:.2f} |" for k, v in d[f].items()]
    tr_spk = {r.get("speaker") for r in splits.get("train", []) if r.get("speaker")}
    for name in ("dev", "test"):
        if name in splits:
            overlap = tr_spk & {r.get("speaker") for r in splits[name] if r.get("speaker")}
            lines += ["", f"Speaker overlap train/{name}: {len(overlap)}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- torch Dataset
class ManifestDataset(_Base):
    """Loads audio lazily, optionally augments it, and returns Whisper features + label ids.

    ``processor`` is a transformers WhisperProcessor (feature_extractor + tokenizer). Targets are the
    *normalised* transcripts, i.e. the model learns to output text in the evaluation format."""

    def __init__(self, records: Sequence[dict], processor, train: bool = False,
                 augmenter: Optional[Augmenter] = None, norm: NormConfig = PAPER, seed: int = 13,
                 max_label_len: int = 448):
        self.records = list(records)
        self.processor = processor
        self.train = train
        self.augmenter = augmenter if train else None
        self.norm = norm
        self.rng = np.random.default_rng(seed)
        self.max_label_len = max_label_len

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, r: dict) -> np.ndarray:
        y = load_audio(r["audio"], SR, offset=r.get("offset", 0.0), duration=r.get("duration") if r.get("offset") is not None else None)
        if self.augmenter is not None:
            y = self.augmenter(y, self.rng)
        return y

    def __getitem__(self, idx: int) -> dict:
        last_err: Optional[Exception] = None
        for k in range(3):  # tolerate the odd corrupt clip
            r = self.records[(idx + k) % len(self.records)]
            try:
                y = self._load(r)
                feats = self.processor.feature_extractor(y, sampling_rate=SR).input_features[0]
                labels = self.processor.tokenizer(normalize(r["text"], self.norm), truncation=True,
                                                  max_length=self.max_label_len).input_ids
                return {"input_features": feats, "labels": labels}
            except Exception as e:  # pragma: no cover - depends on data
                last_err = e
                log.warning("failed to load %s: %s", r.get("audio"), e)
        raise RuntimeError(f"3 consecutive unreadable clips starting at index {idx}: {last_err}")
