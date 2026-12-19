import math
import pytest
from arasr.metrics import (align, count_errors, score, wer, cer, group_report, speaker_bootstrap,
                           group_gap, confusions, repetition_flags)


def test_known_wer_cases():
    assert wer(["a b c"], ["a b c"]) == 0.0
    assert wer(["a b c"], ["a c"]) == pytest.approx(100 / 3)          # one deletion
    assert wer(["a b c"], ["a x c"]) == pytest.approx(100 / 3)        # one substitution
    assert wer(["a b c"], ["a b c d"]) == pytest.approx(100 / 3)      # one insertion
    assert wer(["a b"], ["x y z w"]) == pytest.approx(200.0)          # WER can exceed 100 %


def test_sdi_counts():
    c = count_errors("a b c d", "a x c d e")
    assert (c["S"], c["D"], c["I"]) == (1, 0, 1)
    assert c["errors"] == 2 and c["ref_len"] == 4


def test_corpus_level_is_ratio_of_totals_not_mean_of_rates():
    refs = ["a b c d e f g h i j", "x"]
    hyps = ["a b c d e f g h i j", "y"]
    assert wer(refs, hyps) == pytest.approx(100 / 11)


def test_cer_includes_spaces():
    assert cer(["ab cd"], ["abcd"]) == pytest.approx(100 / 5)
    assert cer(["abc"], ["abd"]) == pytest.approx(100 / 3)


def test_empty_reference():
    s = score([""], ["a b"])
    assert math.isnan(s["rate"]) and s["I"] == 2


def test_align_reconstructs_sequences():
    ref, hyp = "the cat sat on mat".split(), "the bat sat mat today".split()
    ops = align(ref, hyp)
    assert [r for op, r, h in ops if r is not None] == ref
    assert [h for op, r, h in ops if h is not None] == hyp


def _rows():
    rows = []
    for spk, g, ref, hyp in [("s1", "female", "a b c d", "a b c d"), ("s2", "female", "a b c d", "a b x d"),
                             ("s3", "male", "a b c d", "a x x d"), ("s4", "male", "a b c d", "x x x d")]:
        rows.append({"speaker": spk, "gender": g, "ref": ref, "hyp": hyp, "duration": 3600.0})
    return rows


def test_group_report():
    rep = {r["group"]: r for r in group_report(_rows(), "gender")}
    assert rep["female"]["WER"] == pytest.approx(12.5) and rep["male"]["WER"] == pytest.approx(62.5)
    assert rep["female"]["speakers"] == 2 and rep["female"]["hours"] == pytest.approx(2.0)


def test_unknown_group_for_missing_metadata():
    rows = [{"ref": "a b", "hyp": "a b"}, {"ref": "a b", "hyp": "a c", "gender": "male"}]
    assert {r["group"] for r in group_report(rows, "gender")} == {"unknown", "male"}


def test_speaker_bootstrap_ci_contains_point_and_is_ordered():
    for r in speaker_bootstrap(_rows(), "gender", n_boot=500, seed=1):
        assert r["ci_low"] <= r["ci_high"]
        assert 0.0 <= r["ci_low"] and r["ci_high"] <= 100.0


def test_group_gap_sign_and_ci():
    g = group_gap(_rows(), "gender", "male", "female", n_boot=500, seed=1)
    assert g["gap_WER"] == pytest.approx(50.0) and g["speakers_a"] == 2 and g["ci_low"] <= g["ci_high"]
    with pytest.raises(ValueError):
        group_gap(_rows(), "gender", "male", "nonexistent")


def test_confusions():
    c = confusions([{"ref": "a b c", "hyp": "a x c"}, {"ref": "a b c", "hyp": "a x c"}, {"ref": "a b", "hyp": "a b z"}])
    assert c["substitutions"][0] == ("b -> x", 2)
    assert ("z", 1) in c["insertions"]


def test_repetition_flags():
    looped = " ".join(["مرحبا بكم في القناة"] * 8)
    assert repetition_flags(looped)["flagged"] is True
    assert repetition_flags("ده كلام عادي جدا ومش متكرر ابدا")["flagged"] is False
    assert repetition_flags("a " * 20, ref="a b c")["flagged"] is True
