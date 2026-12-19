"""Arabic text normalisation.

The default ("paper") protocol follows Talafha et al. (INTERSPEECH 2023), Sec. 3:
  * remove punctuation, except % and @
  * remove diacritics (including hamza / madda combining marks)
  * convert Eastern Arabic digits to Western digits
  * remove Latin characters (code-switching is out of scope in the paper)

Two small, documented additions:
  * tatweel (kashida) is removed;
  * the optional ``orthographic`` mode unifies Alif / Ya / Ta-Marbuta variants, following the
    normalisation used by Hussein et al. (2022) for the human-vs-machine comparison. It gives a
    second, "normalised WER", which is useful because Egyptian spelling is not standardised.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_DIACRITICS = re.compile("[\u064B-\u065F\u0670]")  # tashkeel, madda/hamza marks, dagger alef
_TATWEEL = "\u0640"
_DIGITS = str.maketrans(
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"  # Arabic-Indic
    "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9",  # Extended Arabic-Indic
    "01234567890123456789",
)
_LATIN = re.compile(r"[A-Za-z]+")
_KEEP = {"%", "@"}
_ORTHO = str.maketrans({
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",  # Alif forms -> bare Alif
    "\u0649": "\u064A",                                                             # Alef maqsura -> Ya
    "\u0629": "\u0647",                                                             # Ta-Marbuta -> Ha
})
_SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class NormConfig:
    remove_diacritics: bool = True
    remove_tatweel: bool = True
    remove_latin: bool = True
    remove_punctuation: bool = True
    orthographic: bool = False  # unify Alif / Ya / Ta-Marbuta forms
    digits_to_western: bool = True


PAPER = NormConfig()
ORTHOGRAPHIC = NormConfig(orthographic=True)


def _strip_punct(text: str) -> str:
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if (cat.startswith("P") or cat.startswith("S")) and ch not in _KEEP:
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize(text: str, cfg: NormConfig = PAPER) -> str:
    """Normalise one transcript. Idempotent: normalize(normalize(x)) == normalize(x)."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    if cfg.digits_to_western:
        text = text.translate(_DIGITS)
    if cfg.remove_diacritics:
        text = _DIACRITICS.sub("", text)
    if cfg.remove_tatweel:
        text = text.replace(_TATWEEL, "")
    if cfg.remove_latin:
        text = _LATIN.sub(" ", text)
    if cfg.remove_punctuation:
        text = _strip_punct(text)
    if cfg.orthographic:
        text = text.translate(_ORTHO)
    return _SPACES.sub(" ", text).strip()


def config_from_dict(d: dict | None) -> NormConfig:
    """Build a NormConfig from a (possibly partial) dict, e.g. the ``text:`` block of the YAML config."""
    d = d or {}
    allowed = NormConfig.__dataclass_fields__.keys()
    return NormConfig(**{k: v for k, v in d.items() if k in allowed})
