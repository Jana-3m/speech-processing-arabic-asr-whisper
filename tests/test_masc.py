import importlib.util, os, numpy as np
spec = importlib.util.spec_from_file_location("pm", os.path.join(os.path.dirname(__file__), "..", "scripts", "prepare_masc.py"))
pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
from arasr.data import read_manifest


def _rows(n=60):
    for i in range(n):
        yield {"audio": {"array": np.random.randn(16000 * 3).astype("float32") * 0.01, "sampling_rate": 16000},
               "text": f"جملة رقم {i}", "video_id": f"vid{i % 12}", "type": "c" if i % 5 else "n"}


def test_collect_and_split(tmp_path):
    recs = pm.collect(_rows(), str(tmp_path), target_hours=1.0)
    assert recs and all(r["source"] == "clean" for r in recs)  # noisy rows skipped
    pm.finish(recs, str(tmp_path))
    tr, te = read_manifest(str(tmp_path / "train.jsonl")), read_manifest(str(tmp_path / "test.jsonl"))
    assert tr and te
    assert not ({r["speaker"] for r in tr} & {r["speaker"] for r in te})  # video-disjoint
    assert (tmp_path / "data_report.md").exists()


def test_target_hours_stops(tmp_path):
    recs = pm.collect(_rows(), str(tmp_path), target_hours=0.01)  # 36 s -> ~12 clips
    assert 10 <= len(recs) <= 14
