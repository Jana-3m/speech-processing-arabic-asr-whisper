import csv
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(__file__))


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _fake_cv(tmp_path):
    cv = tmp_path / "cv"
    (cv / "clips").mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    sentences = [f"جملة رقم {i} للاختبار" for i in range(12)]
    for s in range(30):
        for u in range(3):
            name = f"common_voice_ar_{s}_{u}.wav"
            sf.write(cv / "clips" / name, (0.1 * rng.standard_normal(16000 * 3)).astype(np.float32), 16000)
            rows.append({"client_id": f"c{s}", "path": name, "sentence": sentences[(s + u) % 12], "up_votes": "2",
                         "down_votes": "0", "age": "twenties", "gender": "female" if s % 2 else "male",
                         "accents": "Egypt" if s % 3 == 0 else "", "locale": "ar"})
    with open(cv / "validated.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return cv


def test_prepare_commonvoice_end_to_end(tmp_path):
    cv = _fake_cv(tmp_path)
    out = run("scripts/prepare_commonvoice.py", "--cv-dir", str(cv), "--describe")
    assert "gender" in out and "clips: 90" in out
    out_dir = tmp_path / "data"
    run("scripts/prepare_commonvoice.py", "--cv-dir", str(cv), "--out-dir", str(out_dir), "--target-hours", "1")
    sets = {n: [json.loads(l) for l in open(out_dir / f"{n}.jsonl", encoding="utf-8")] for n in ("train", "dev", "test")}
    spk = {n: {r["speaker"] for r in v} for n, v in sets.items()}
    assert not (spk["train"] & spk["dev"]) and not (spk["train"] & spk["test"]) and not (spk["dev"] & spk["test"])
    held = {r["text"] for r in sets["dev"] + sets["test"]}
    assert all(r["text"] not in held for r in sets["train"])          # sentence-disjoint
    assert all(abs(r["duration"] - 3.0) < 0.01 for v in sets.values() for r in v)
    assert (out_dir / "data_report.md").exists()


def test_accent_filter(tmp_path):
    cv = _fake_cv(tmp_path)
    out = run("scripts/prepare_commonvoice.py", "--cv-dir", str(cv), "--describe", "--accent-contains", "egypt")
    assert "clips: 30" in out


def test_prepare_kaldi_dir(tmp_path):
    k = tmp_path / "kaldi"
    k.mkdir()
    sf.write(tmp_path / "rec1.wav", (0.1 * np.random.default_rng(1).standard_normal(16000 * 10)).astype(np.float32), 16000)
    (k / "wav.scp").write_text(f"rec1 {tmp_path / 'rec1.wav'}\n")
    (k / "segments").write_text("u1 rec1 0.0 3.5\nu2 rec1 4.0 9.0\n")
    (k / "text").write_text("u1 ايه ده\nu2 مش عارف والله\n", encoding="utf-8")
    (k / "utt2spk").write_text("u1 spkA\nu2 spkB\n")
    out = tmp_path / "m.jsonl"
    run("scripts/prepare_kaldi_dir.py", "--kaldi-dir", str(k), "--out", str(out), "--source", "mgb3", "--dialect", "egyptian")
    recs = [json.loads(l) for l in open(out, encoding="utf-8")]
    assert recs[0]["offset"] == 0.0 and recs[1]["offset"] == 4.0
    assert abs(recs[1]["duration"] - 5.0) < 1e-6 and recs[1]["speaker"] == "spkB" and recs[0]["dialect"] == "egyptian"
