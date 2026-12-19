"""Audio utilities: loading/resampling, augmentation, silence-aware chunking.

Chunking is motivated by Hussein et al. (2022): end-to-end Transformer ASR degrades sharply on
segments much longer than those seen in training, and capping segments at about 25 s fixed it.
Whisper's window is 30 s, so we cap at 25 s and cut at silences where possible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

SR = 16000


def load_audio(path: str, sr: int = SR, offset: float = 0.0, duration: Optional[float] = None) -> np.ndarray:
    """Load audio as mono float32 at ``sr`` Hz (resampling if needed)."""
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True, offset=float(offset or 0.0), duration=duration)
    return y.astype(np.float32)


def speed_perturb(y: np.ndarray, factor: float, sr: int = SR) -> np.ndarray:
    """Speed perturbation by resampling (changes tempo and pitch, as in Kaldi's 0.9/1.0/1.1 recipe).

    factor > 1 makes the audio faster (shorter)."""
    if abs(factor - 1.0) < 1e-6:
        return y
    import librosa

    return librosa.resample(y, orig_sr=int(round(sr * factor)), target_sr=sr).astype(np.float32)


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at the requested signal-to-noise ratio (dB)."""
    p_sig = float(np.mean(y ** 2)) + 1e-12
    noise = rng.standard_normal(len(y)).astype(np.float32)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    noise *= np.sqrt(p_noise / (float(np.mean(noise ** 2)) + 1e-12))
    return np.clip(y + noise, -1.0, 1.0).astype(np.float32)


@dataclass
class Augmenter:
    """Waveform augmentation used for training (SpecAugment is applied inside the model)."""

    speeds: Sequence[float] = (0.9, 1.0, 1.1)
    noise_prob: float = 0.2
    snr_db: Tuple[float, float] = (10.0, 30.0)

    def __call__(self, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.speeds:
            y = speed_perturb(y, float(rng.choice(list(self.speeds))))
        if self.noise_prob > 0 and rng.random() < self.noise_prob:
            y = add_noise(y, float(rng.uniform(*self.snr_db)), rng)
        return y


def chunk_audio(y: np.ndarray, sr: int = SR, max_s: float = 25.0, top_db: float = 30.0) -> List[Tuple[int, int]]:
    """Split long audio into contiguous chunks of at most ``max_s`` seconds.

    Cuts are placed in the middle of silent gaps (found with librosa's energy-based splitter);
    if no gap exists inside the window the audio is hard-cut at ``max_s``.
    Returns a list of (start_sample, end_sample) covering the whole signal."""
    n = len(y)
    max_len = int(max_s * sr)
    if n <= max_len:
        return [(0, n)]
    import librosa

    intervals = librosa.effects.split(y, top_db=top_db)
    cuts = sorted({int((a[1] + b[0]) // 2) for a, b in zip(intervals[:-1], intervals[1:])})
    chunks: List[Tuple[int, int]] = []
    start = 0
    while start < n:
        limit = start + max_len
        if limit >= n:
            chunks.append((start, n))
            break
        cand = [c for c in cuts if start < c <= limit]
        good = [c for c in cand if c - start >= 0.3 * max_len]  # avoid tiny chunks
        cut = max(good) if good else (max(cand) if cand else limit)
        chunks.append((start, cut))
        start = cut
    return chunks


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0
