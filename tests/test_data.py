import pytest
from arasr.data import (ManifestDataset, describe_records, drop_text_overlap, ensure_durations, filter_records,
                        format_report, read_manifest, split_by_speaker, total_hours, write_manifest)
from arasr.synthetic import make_synthetic_dataset
from arasr.audio import Augmenter


@pytest.fixture()
def recs(tmp_path):
    return make_synthetic_dataset(str(tmp_path / "wav"), n_speakers=20, utts_per_speaker=5, seed=3)


def test_manifest_roundtrip_keeps_arabic(tmp_path, recs):
    p = tmp_path / "m.jsonl"
    write_manifest(recs, str(p))
    assert read_manifest(str(p)) == recs
    assert "\\u06" not in p.read_text(encoding="utf-8")   # Arabic stored as real characters, not \\u escapes


def test_ensure_durations_reads_headers(recs):
    for r in recs:
        r["true"] = r.pop("duration")
    ensure_durations(recs)
    assert all(abs(r["duration"] - r["true"]) < 0.01 for r in recs)


def test_split_is_speaker_disjoint_and_complete(recs):
    sp = split_by_speaker(recs, seed=5)
    sets = {k: {r["speaker"] for r in v} for k, v in sp.items()}
    assert not (sets["train"] & sets["dev"]) and not (sets["train"] & sets["test"]) and not (sets["dev"] & sets["test"])
    assert sum(len(v) for v in sp.values()) == len(recs)
    total = total_hours(recs)
    assert total_hours(sp["train"]) / total > 0.6
    assert all(len(v) > 0 for v in sp.values())


def test_split_is_deterministic(recs):
    a = split_by_speaker(recs, seed=5)
    b = split_by_speaker(recs, seed=5)
    assert [r["id"] for r in a["test"]] == [r["id"] for r in b["test"]]
    c = split_by_speaker(recs, seed=6)
    assert [r["id"] for r in a["test"]] != [r["id"] for r in c["test"]]


def test_text_overlap_dropped(recs):
    sp = split_by_speaker(recs, seed=5)
    cleaned = drop_text_overlap(sp["train"], [sp["dev"], sp["test"]])
    held = {r["text"] for r in sp["dev"] + sp["test"]}
    assert all(r["text"] not in held for r in cleaned)
    assert len(cleaned) <= len(sp["train"])


def test_filter_records_duration_and_text():
    rs = [{"id": 1, "text": "كلمة", "duration": 0.1}, {"id": 2, "text": "كلمة", "duration": 5},
          {"id": 3, "text": "كلمة", "duration": 31}, {"id": 4, "text": "!!!", "duration": 5}, {"id": 5, "text": "Hello", "duration": 5}]
    assert [r["id"] for r in filter_records(rs)] == [2]   # too short / too long / punctuation only / latin only removed


def test_describe_and_report(recs):
    d = describe_records(recs)
    assert d["utterances"] == 100 and d["speakers"] == 20 and set(d["gender"]) == {"female", "male"}
    sp = split_by_speaker(recs)
    rep = format_report(sp)
    assert "Speaker overlap train/dev: 0" in rep and "Speaker overlap train/test: 0" in rep


class _FakeFE:
    def __call__(self, y, sampling_rate):
        import types
        return types.SimpleNamespace(input_features=[[float(len(y))]])


class _FakeTok:
    def __call__(self, text, truncation=True, max_length=448):
        import types
        return types.SimpleNamespace(input_ids=[ord(c) % 100 for c in text])


class _FakeProc:
    feature_extractor = _FakeFE()
    tokenizer = _FakeTok()


def test_manifest_dataset_with_stub_processor(recs):
    ds = ManifestDataset(recs[:5], _FakeProc(), train=True, augmenter=Augmenter(noise_prob=1.0))
    item = ds[0]
    assert set(item) == {"input_features", "labels"} and len(item["labels"]) > 0
    ds_eval = ManifestDataset(recs[:5], _FakeProc(), train=False, augmenter=Augmenter())
    assert ds_eval.augmenter is None   # no augmentation at eval time


def test_dataset_survives_one_corrupt_clip(recs, tmp_path):
    bad = dict(recs[0]); bad["audio"] = str(tmp_path / "missing.wav")
    ds = ManifestDataset([bad, recs[1]], _FakeProc())
    assert ds[0]["labels"]
