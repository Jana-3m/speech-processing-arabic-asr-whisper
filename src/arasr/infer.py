"""Inference: batch / single-file transcription with greedy or beam-search decoding.

Features
  * silence-aware chunking to <= 25 s (Whisper's window is 30 s; cf. Hussein et al. 2022 on long segments)
  * greedy (beam_size=1) or beam search, optional n-best list
  * confidence = exp(mean token log-probability) of the returned hypothesis
  * simple guards against Whisper's known failure modes: silence is skipped, repetitive output is flagged
    (Talafha et al. 2023 report repeated phrases on unseen dialects)

NOTE: needs torch + transformers. The text/metrics/data modules do not.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .audio import SR, chunk_audio, load_audio, rms
from .metrics import repetition_flags
from .text import NormConfig, normalize

log = logging.getLogger(__name__)


@dataclass
class Segment:
    start: float
    end: float
    text: str
    confidence: Optional[float]


@dataclass
class Transcription:
    text: str
    confidence: Optional[float]
    segments: List[Segment] = field(default_factory=list)
    n_best: List[Tuple[str, Optional[float]]] = field(default_factory=list)
    duration_s: float = 0.0
    elapsed_s: float = 0.0
    flags: List[str] = field(default_factory=list)

    @property
    def rtf(self) -> float:
        """Real-time factor = processing time / audio duration (lower is faster)."""
        return self.elapsed_s / self.duration_s if self.duration_s else float("nan")


class Transcriber:
    def __init__(self, model: str = "openai/whisper-small", device: Optional[str] = None,
                 half: Optional[bool] = None, language: str = "ar"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = (self.device == "cuda") if half is None else half
        self.dtype = torch.float16 if self.half else torch.float32
        self.language = language
        self.processor = WhisperProcessor.from_pretrained(model, language="arabic", task="transcribe")
        self.model = WhisperForConditionalGeneration.from_pretrained(model, torch_dtype=self.dtype).to(self.device).eval()

    # ------------------------------------------------------------------ core generation
    def _generate(self, arrays: Sequence[np.ndarray], beam_size: int = 1, n_best: int = 1,
                  max_new_tokens: int = 225, no_repeat_ngram_size: int = 0):
        """Returns, per input array, a list of (text, confidence) sorted best-first (length n_best)."""
        torch = self.torch
        n_best = max(1, min(n_best, beam_size))
        feats = self.processor.feature_extractor(list(arrays), sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(self.device, dtype=self.dtype)
        kwargs = dict(language=self.language, task="transcribe", max_new_tokens=max_new_tokens, num_beams=beam_size,
                      num_return_sequences=n_best, return_dict_in_generate=True, output_scores=True)
        if no_repeat_ngram_size:
            kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        with torch.inference_mode():
            out = self.model.generate(feats, **kwargs)
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        confs = self._confidences(out, beam_size)
        res = []
        for i in range(len(arrays)):
            res.append([(texts[i * n_best + k].strip(), confs[i * n_best + k]) for k in range(n_best)])
        return res

    def _confidences(self, out, beam_size: int) -> List[Optional[float]]:
        """exp(mean log-prob per generated token). Falls back to None if the installed transformers
        version does not expose the needed scores."""
        torch = self.torch
        n = out.sequences.shape[0]
        try:
            if beam_size > 1 and getattr(out, "sequences_scores", None) is not None:
                # with the default length_penalty=1.0 this is already the mean token log-prob
                return [float(x) for x in torch.exp(out.sequences_scores).cpu()]
            ts = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
            gen = out.sequences[:, -ts.shape[1]:]
            eos = self.processor.tokenizer.eos_token_id
            valid = (gen < eos) & torch.isfinite(ts)         # text tokens only (ids below <|endoftext|>)
            mean_lp = torch.where(valid, ts, torch.zeros_like(ts)).sum(1) / valid.sum(1).clamp(min=1)
            return [float(x) for x in torch.exp(mean_lp).cpu()]
        except Exception as e:  # pragma: no cover - version dependent
            log.warning("confidence unavailable (%s)", e)
            return [None] * n

    def transcribe_arrays(self, arrays: Sequence[np.ndarray], beam_size: int = 1, batch_size: int = 8,
                          **kw) -> List[Tuple[str, Optional[float]]]:
        """Transcribe many short (<= 30 s) arrays; used by evaluate.py. Returns (text, confidence) per array."""
        out: List[Tuple[str, Optional[float]]] = []
        for i in range(0, len(arrays), batch_size):
            batch = arrays[i:i + batch_size]
            out.extend(r[0] for r in self._generate(batch, beam_size=beam_size, n_best=1, **kw))
        return out

    # ------------------------------------------------------------------ user-facing API
    def transcribe(self, audio: Union[str, Tuple[np.ndarray, int]], beam_size: int = 1, n_best: int = 1,
                   max_chunk_s: float = 25.0, batch_size: int = 4, min_rms: float = 1e-4,
                   norm: Optional[NormConfig] = None, no_repeat_ngram_size: int = 0) -> Transcription:
        """Transcribe a file path or a (waveform, sample_rate) tuple of any length.

        ``norm``: if given, the output text is normalised the way the model was evaluated (no diacritics etc.)."""
        t0 = time.time()
        if isinstance(audio, str):
            y = load_audio(audio)
        else:
            import librosa

            y, sr = audio
            y = np.asarray(y, dtype=np.float32)
            if y.ndim > 1:
                y = y.mean(axis=1 if y.shape[1] < y.shape[0] else 0)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        duration = len(y) / SR
        chunks = chunk_audio(y, SR, max_s=max_chunk_s)
        flags: List[str] = []
        if len(chunks) > 1:
            flags.append(f"long audio split into {len(chunks)} chunks of <= {max_chunk_s:.0f} s")

        segs: List[Segment] = []
        todo = [(a, b) for a, b in chunks if rms(y[a:b]) >= min_rms]
        if len(todo) < len(chunks):
            flags.append("silent chunks skipped")
        nbest_first: List[Tuple[str, Optional[float]]] = []
        for i in range(0, len(todo), batch_size):
            part = todo[i:i + batch_size]
            res = self._generate([y[a:b] for a, b in part], beam_size=beam_size,
                                 n_best=n_best if len(chunks) == 1 else 1,
                                 no_repeat_ngram_size=no_repeat_ngram_size)
            for (a, b), cand in zip(part, res):
                text, conf = cand[0]
                if len(chunks) == 1:
                    nbest_first = cand
                if repetition_flags(text)["flagged"]:
                    flags.append(f"possible repeated/hallucinated output at {a / SR:.1f}-{b / SR:.1f} s")
                segs.append(Segment(a / SR, b / SR, text, conf))
        full = " ".join(s.text for s in segs if s.text).strip()
        if norm is not None:
            full = normalize(full, norm)
        if not full:
            flags.append("no speech detected")
        confs = [(s.confidence, s.end - s.start) for s in segs if s.confidence is not None and s.text]
        conf = (sum(c * w for c, w in confs) / sum(w for _, w in confs)) if confs else None
        return Transcription(text=full, confidence=conf, segments=segs, n_best=nbest_first, duration_s=duration,
                             elapsed_s=time.time() - t0, flags=flags)
