import numpy as np
import pytest
import soundfile as sf
from arasr.audio import SR, Augmenter, add_noise, chunk_audio, load_audio, speed_perturb, rms


def _bursts(total_s, burst_s=3.0, gap_s=0.8):
    out, t = [], 0.0
    while t < total_s:
        n = int(burst_s * SR)
        out.append(0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / SR))
        out.append(np.zeros(int(gap_s * SR)))
        t += burst_s + gap_s
    return np.concatenate(out).astype(np.float32)


def test_short_audio_single_chunk():
    y = _bursts(10)[: 10 * SR]
    assert chunk_audio(y, max_s=25) == [(0, len(y))]


def test_long_audio_chunks_cover_everything_and_respect_max():
    y = _bursts(100)
    chunks = chunk_audio(y, max_s=25)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(y)
    assert all(a[1] == b[0] for a, b in zip(chunks[:-1], chunks[1:]))          # contiguous
    assert all((e - s) <= 25 * SR for s, e in chunks)
    assert len(chunks) >= 4


def test_cuts_happen_in_silence_when_possible():
    y = _bursts(100)
    for s, e in chunk_audio(y, max_s=25)[:-1]:
        assert rms(y[e - 160:e + 160]) < 0.02   # cut point lies in a quiet region


def test_hard_cut_when_no_silence():
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(60 * SR) / SR)).astype(np.float32)
    chunks = chunk_audio(y, max_s=25)
    assert all((e - s) <= 25 * SR for s, e in chunks) and chunks[-1][1] == len(y)


def test_speed_perturb_length():
    y = _bursts(5)[: 5 * SR]
    assert len(speed_perturb(y, 1.0)) == len(y)
    assert len(speed_perturb(y, 1.1)) == pytest.approx(len(y) / 1.1, rel=0.01)
    assert len(speed_perturb(y, 0.9)) == pytest.approx(len(y) / 0.9, rel=0.01)


def test_add_noise_snr():
    rng = np.random.default_rng(0)
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(SR * 3) / SR)).astype(np.float32)
    noisy = add_noise(y, 10.0, rng)
    noise = noisy - y
    snr = 10 * np.log10(np.mean(y ** 2) / np.mean(noise ** 2))
    assert snr == pytest.approx(10.0, abs=0.7)


def test_load_audio_resamples_and_mono(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.stack([0.1 * np.sin(np.linspace(0, 400, 44100))] * 2, axis=1).astype(np.float32), 44100)
    y = load_audio(str(p))
    assert y.ndim == 1 and len(y) == pytest.approx(SR, abs=5)


def test_augmenter_runs():
    rng = np.random.default_rng(1)
    y = _bursts(4)[: 4 * SR]
    out = Augmenter(noise_prob=1.0)(y, rng)
    assert out.dtype == np.float32 and 0.8 * len(y) < len(out) < 1.2 * len(y)
