import types
import numpy as np
import pytest
from arasr.evaluate import evaluate_rows, write_report
from arasr.metrics import confusions
from arasr.text import ORTHOGRAPHIC, PAPER, normalize
from arasr.train import make_compute_metrics


def _row(spk, gender, ref, hyp, accent=None):
    return {"speaker": spk, "gender": gender, "accent": accent, "duration": 4.0,
            "ref": normalize(ref), "hyp": normalize(hyp), "ref_orth": normalize(ref, ORTHOGRAPHIC),
            "hyp_orth": normalize(hyp, ORTHOGRAPHIC), "repetition_flag": False}


def _rows():
    rows = []
    for i in range(12):
        rows.append(_row(f"f{i}", "female", "انا رايح المدرسة", "انا رايح المدرسه" if i % 2 else "انا رايح المدرسة"))
        rows.append(_row(f"m{i}", "male", "انا رايح المدرسة", "انا رايح المدرسه" if i % 4 else "انا رايح المدرسة"))
    return rows


def test_evaluate_rows_orthographic_wer_is_lower_than_paper_wer():
    res = evaluate_rows(_rows(), ["gender", "accent"], n_boot=200)
    assert res["WER"] > 0                                  # ة vs ه counts as an error under the paper normalisation
    assert res["WER_orthographic"] == pytest.approx(0.0)   # but not once Ta-Marbuta is unified
    assert "gender" in res["groups"] and "accent" not in res["groups"]   # no accent metadata -> skipped
    assert "gender" in res["gaps"] and res["gaps"]["gender"]["ci_low"] <= res["gaps"]["gender"]["ci_high"]
    g = {t["group"]: t for t in res["groups"]["gender"]}
    assert g["male"]["WER"] > g["female"]["WER"] and g["male"]["WER_ci_low"] <= g["male"]["WER_ci_high"]


def test_write_report(tmp_path):
    rows = _rows()
    res = evaluate_rows(rows, ["gender"], n_boot=100)
    speed = {"audio_hours": 0.1, "rtf": 0.2, "device": "cpu"}
    out = tmp_path / "report.md"
    write_report(str(out), "dummy-model", res, speed, confusions(rows))
    text = out.read_text(encoding="utf-8")
    assert "dummy-model" in text and "By gender" in text and "Top substitutions" in text and "Gap WER" in text


class _Tok:
    pad_token_id = 0

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(chr(1500 + int(i)) for i in row if int(i) != 0) for row in ids]


def test_compute_metrics_masks_minus_100_and_scores():
    proc = types.SimpleNamespace(tokenizer=_Tok())
    cm = make_compute_metrics(proc, PAPER)
    labels = np.array([[1, 2, 3, -100], [4, 5, -100, -100]])
    perfect = np.array([[1, 2, 3, 0], [4, 5, 0, 0]])
    assert cm(types.SimpleNamespace(predictions=perfect, label_ids=labels)) == {"wer": 0.0, "cer": 0.0}
    wrong = np.array([[1, 2, 9, 0], [4, 5, 0, 0]])
    out = cm(types.SimpleNamespace(predictions=(wrong,), label_ids=labels))
    assert out["wer"] == pytest.approx(50.0) and out["cer"] > 0
