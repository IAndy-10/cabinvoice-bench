"""Metrics for the CabinVoice Bench harness.

- Normalised corpus WER with a clip-level bootstrap CI (fixes C6: the old
  harness averaged per-file WER on un-normalised text).
- DNSMOS P.835 (SIG / BAK / OVRL) via the Microsoft ONNX model.
- PESQ (wb) / STOI as legacy proxies.
- Zero-phase resampling helpers.
"""
from __future__ import annotations

import functools
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


# --------------------------------------------------------------------------
# Resampling (zero-phase: resample_poly uses a symmetric FIR, no group delay)
# --------------------------------------------------------------------------
def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


# --------------------------------------------------------------------------
# WER
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _normalizer():
    from whisper.normalizers import EnglishTextNormalizer

    return EnglishTextNormalizer()


def normalise(text: str) -> str:
    return _normalizer()(text).strip()


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """Return (errors, ref_words) for one clip after Whisper English normalisation."""
    import jiwer

    r, h = normalise(ref), normalise(hyp)
    n = len(r.split())
    if n == 0:
        return len(h.split()), 0
    if not h:
        return n, n
    o = jiwer.process_words(r, h)
    return o.substitutions + o.deletions + o.insertions, n


def corpus_wer(errs: np.ndarray, words: np.ndarray) -> float:
    """Corpus WER = total errors / total reference words."""
    return float(errs.sum() / max(words.sum(), 1))


def _cluster_sums(errs: np.ndarray, words: np.ndarray, groups: np.ndarray | None):
    """Per-group error and word sums (groups=None: each clip is its own group)."""
    if groups is None:
        return errs.astype(float), words.astype(float)
    _, inv = np.unique(groups, return_inverse=True)
    return np.bincount(inv, errs).astype(float), np.bincount(inv, words).astype(float)


def bootstrap_wer(
    errs: np.ndarray,
    words: np.ndarray,
    n_boot: int = 4000,
    seed: int = 0,
    groups: np.ndarray | None = None,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Corpus WER with a percentile CI. With `groups` (e.g. speaker ids) the bootstrap
    resamples whole groups, so clips from one speaker are not treated as independent."""
    ge, gw = _cluster_sums(errs, words, groups)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ge), size=(n_boot, len(ge)))
    boots = ge[idx].sum(1) / np.maximum(gw[idx].sum(1), 1)
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(boots, [a, 100 - a])
    return corpus_wer(errs, words), float(lo), float(hi)


def paired_bootstrap_delta(
    errs_a: np.ndarray,
    errs_b: np.ndarray,
    words: np.ndarray,
    n_boot: int = 4000,
    seed: int = 0,
    groups: np.ndarray | None = None,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """WER(a) - WER(b) on the same clips, paired, with a (cluster) bootstrap CI."""
    ga, gw = _cluster_sums(errs_a, words, groups)
    gb, _ = _cluster_sums(errs_b, words, groups)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gw), size=(n_boot, len(gw)))
    w = np.maximum(gw[idx].sum(1), 1)
    d = ga[idx].sum(1) / w - gb[idx].sum(1) / w
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(d, [a, 100 - a])
    return corpus_wer(errs_a, words) - corpus_wer(errs_b, words), float(lo), float(hi)


# --------------------------------------------------------------------------
# DNSMOS P.835 (non-personalised). Polynomial fits from DNS-Challenge
# dnsmos_local.py map the raw model outputs onto the MOS scale.
# --------------------------------------------------------------------------
_DNSMOS_SR = 16_000
_DNSMOS_LEN = int(9.01 * _DNSMOS_SR)
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


@functools.lru_cache(maxsize=1)
def _dnsmos_session():
    import onnxruntime as ort

    path = MODELS_DIR / "dnsmos" / "sig_bak_ovr.onnx"
    if not path.exists():
        raise FileNotFoundError(f"DNSMOS model missing: {path} (see eval/README.md)")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def dnsmos_p835(audio_16k: np.ndarray) -> dict[str, float]:
    """DNSMOS P.835 SIG/BAK/OVRL of a 16 kHz mono signal.

    Follows Microsoft's dnsmos_local.py (checked 2026-11-27): short clips are tiled
    to >= 9.01 s, hops of 1 s with num_hops = int(floor(len_s) - 9.01) + 1, and the
    polynomial mapping is applied per segment *before* averaging.  Only the
    resampler differs (resample_poly here, librosa there)."""
    sess = _dnsmos_session()
    x = np.asarray(audio_16k, dtype=np.float32)
    while len(x) < _DNSMOS_LEN:  # DNSMOS tiles short clips
        x = np.concatenate([x, x])
    n_hops = int(np.floor(len(x) / _DNSMOS_SR) - 9.01) + 1
    sig, bak, ovr = [], [], []
    for i in range(n_hops):
        # same float end index as the reference: (i + 9.01) * fs can round one sample
        # short, and the reference then skips that hop; mirrored to match it exactly
        seg = x[i * _DNSMOS_SR : int((i + 9.01) * _DNSMOS_SR)]
        if len(seg) < _DNSMOS_LEN:
            continue
        s, b, o = sess.run(None, {"input_1": seg[None, :]})[0][0]
        sig.append(_P_SIG(s)), bak.append(_P_BAK(b)), ovr.append(_P_OVR(o))
    return {"sig": float(np.mean(sig)), "bak": float(np.mean(bak)), "ovrl": float(np.mean(ovr))}


# --------------------------------------------------------------------------
# Legacy intrusive proxies (16 kHz, aligned, equal length)
# --------------------------------------------------------------------------
def pesq_wb(ref_16k: np.ndarray, deg_16k: np.ndarray) -> float:
    from pesq import pesq

    n = min(len(ref_16k), len(deg_16k))
    try:
        return float(pesq(16_000, ref_16k[:n], deg_16k[:n], "wb"))
    except Exception:  # pesq raises on silent / too-short signals
        return float("nan")


def stoi_score(ref_16k: np.ndarray, deg_16k: np.ndarray) -> float:
    from pystoi import stoi

    n = min(len(ref_16k), len(deg_16k))
    return float(stoi(ref_16k[:n], deg_16k[:n], 16_000, extended=False))
