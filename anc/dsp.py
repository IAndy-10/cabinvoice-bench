"""Signal processing for the desk ANC feasibility study (Experiment B).

Everything here is offline and works on recorded (or simulated) takes:

- exponential sine sweep (ESS) generation and deconvolution to impulse responses
- delay estimation (IR peak, GCC-PHAT)
- magnitude-squared coherence and the feed-forward ANC ceiling it implies
- the optimal causal FIR controller as a function of loop delay (causal Wiener bound)
- filtered-x LMS with a controlled phase error in the secondary-path model
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, signal


# --------------------------------------------------------------------------- sweeps

def ess(f1: float, f2: float, duration: float, fs: int, fade: float = 0.02) -> np.ndarray:
    """Exponential sine sweep from f1 to f2 Hz (Farina 2000), with short raised-cosine fades."""
    t = np.arange(int(round(duration * fs))) / fs
    r = np.log(f2 / f1)
    x = np.sin(2 * np.pi * f1 * duration / r * (np.exp(t * r / duration) - 1))
    n = int(fade * fs)
    if n:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
        x[:n] *= w
        x[-n:] *= w[::-1]
    return x


def deconvolve(y: np.ndarray, x: np.ndarray, fs: int, f1: float, f2: float,
               length: int, reg_db: float = -60.0) -> np.ndarray:
    """Impulse response h with y ≈ h * x, by regularised spectral division.

    The FFT is long enough that the convolution is linear, so harmonic-distortion products of the
    sweep land at negative time (the end of the circular buffer) and are dropped by keeping only the
    first `length` samples. Outside [f1, f2] the regulariser grows so out-of-band noise is not
    amplified.
    """
    n = 1 << int(np.ceil(np.log2(len(y) + len(x))))
    X = np.fft.rfft(x, n)
    Y = np.fft.rfft(y, n)
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(X) ** 2
    eps = np.full_like(p, p.max() * 10 ** (reg_db / 10))
    out = (f < f1) | (f > f2)
    eps[out] = p.max()                       # effectively zero gain out of band
    h = np.fft.irfft(Y * np.conj(X) / (p + eps), n)
    return h[:length]


def peak_delay(h: np.ndarray) -> float:
    """Delay (samples) of the largest |h| peak, refined by parabolic interpolation."""
    k = int(np.argmax(np.abs(h)))
    if 0 < k < len(h) - 1:
        a, b, c = np.abs(h[k - 1:k + 2])
        den = a - 2 * b + c
        if den != 0:
            return k + 0.5 * (a - c) / den
    return float(k)


def onset_delay(h: np.ndarray, rel_db: float = -20.0) -> int:
    """First sample where |h| reaches rel_db below its peak (arrival time, robust to smeared peaks)."""
    a = np.abs(h)
    return int(np.argmax(a >= a.max() * 10 ** (rel_db / 20)))


# --------------------------------------------------------------------------- delay

def gcc_phat(x: np.ndarray, y: np.ndarray, fs: int, band: tuple[float, float],
             max_lag: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Lag (s) of y relative to x by GCC-PHAT restricted to `band`. Positive: y lags x.

    Returns (lag, lags_s, cc). The PHAT weighting is applied only in-band; out-of-band bins are set
    to zero so sensor noise there cannot dominate.
    """
    n = 1 << int(np.ceil(np.log2(len(x) + len(y))))
    X = np.fft.rfft(x, n)
    Y = np.fft.rfft(y, n)
    G = Y * np.conj(X)
    f = np.fft.rfftfreq(n, 1 / fs)
    inb = (f >= band[0]) & (f <= band[1])
    G = np.where(inb, G / np.maximum(np.abs(G), 1e-30), 0)
    cc = np.fft.irfft(G, n)
    m = int(max_lag * fs)
    cc = np.concatenate([cc[-m:], cc[:m + 1]])
    lags = np.arange(-m, m + 1) / fs
    k = int(np.argmax(cc))
    frac = 0.0
    if 0 < k < len(cc) - 1:
        a, b, c = cc[k - 1:k + 2]
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den != 0 else 0.0
    return (k - m + frac) / fs, lags, cc


# --------------------------------------------------------------------------- coherence

NPERSEG = 32768                  # 0.68 s at 48 kHz: long enough for lightly damped table modes


def band_power(x: np.ndarray, fs: int, band: tuple[float, float], nperseg: int = NPERSEG) -> float:
    """Power in `band` from the Welch PSD, summed over the same bins coherence_ceiling uses."""
    f, p = signal.welch(x, fs, nperseg=min(nperseg, len(x)))
    return float(np.sum(p[(f >= band[0]) & (f <= band[1])]))


def coherence_ceiling(x: np.ndarray, d: np.ndarray, fs: int, band: tuple[float, float],
                      nperseg: int = NPERSEG, check: bool = True) -> dict:
    """Magnitude-squared coherence between reference x and disturbance d, and the ANC ceiling.

    Per frequency, the best linear (non-causal) feed-forward controller leaves (1 - γ²) of the
    disturbance power, so the ceiling is -10·log10(1 - γ²) dB. The band figure weights that by the
    disturbance spectrum: residual = Σ(1-γ²)·Sdd / Σ Sdd over the band, which is the attenuation a
    perfect controller would show on a broadband meter.

    Coherence is biased low when the segment is not much longer than the x -> d impulse response
    (lightly damped resonances ring for tens of ms). `ceiling_at_half_nperseg_db` repeats the band
    figure with half the segment length; if the two differ by more than ~0.5 dB, the estimate has not
    converged and a longer take or segment is needed.
    """
    f, g = signal.coherence(x, d, fs, nperseg=nperseg)
    _, sdd = signal.welch(d, fs, nperseg=nperseg)
    g = np.clip(g, 0, 1 - 1e-12)
    inb = (f >= band[0]) & (f <= band[1])
    resid = np.sum((1 - g[inb]) * sdd[inb]) / np.sum(sdd[inb])
    half = None
    if check:
        half = coherence_ceiling(x, d, fs, band, nperseg // 2, check=False)["band_ceiling_db"]
    n_avg = 2 * len(x) // nperseg - 1                   # Hann, 50 % overlap
    return {
        "f": f, "coherence": g, "ceiling_db": -10 * np.log10(1 - g), "sdd": sdd,
        "band_ceiling_db": float(-10 * np.log10(resid)),
        "band_mean_coherence": float(np.mean(g[inb])),
        "ceiling_at_half_nperseg_db": half,
        "nperseg": nperseg,
        # E[γ̂²] ≈ 1/n_avg when the true coherence is 0: values near this are indistinguishable from 0.
        "coherence_bias_floor": 1.0 / max(n_avg, 1),
    }


def transfer_h1(x: np.ndarray, d: np.ndarray, fs: int, nperseg: int = NPERSEG):
    """H1 estimate of the path x → d (Sxd / Sxx)."""
    f, sxd = signal.csd(x, d, fs, nperseg=nperseg)
    _, sxx = signal.welch(x, fs, nperseg=nperseg)
    return f, sxd / sxx


# --------------------------------------------------------------------------- control

def bandpass(x: np.ndarray, fs: int, band: tuple[float, float], order: int = 4) -> np.ndarray:
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def delay(x: np.ndarray, n: int) -> np.ndarray:
    """Delay by n ≥ 0 samples, same length."""
    if n <= 0:
        return x.copy()
    return np.concatenate([np.zeros(n), x[:-n]])


def causal_wiener_vs_delay(x: np.ndarray, d: np.ndarray, s: np.ndarray, delays: list[int],
                           taps: int, fs: int, band: tuple[float, float]) -> list[dict]:
    """Best causal FIR controller W (length `taps`) for e = d + z^-Δ S (W x), for each Δ.

    The controller only sees past and present reference samples; S is the secondary path and Δ an
    extra loop delay (buffering, converters). Fitted by least squares on the first half of the data,
    scored on the second half, so the number is out-of-sample. Attenuation is the in-band Welch
    power ratio over the same bins and resolution as coherence_ceiling, so the two are comparable
    (the causal bound can only exceed the ceiling by estimation error).
    """
    r = signal.fftconvolve(x, s)[:len(x)]                 # filtered reference S x
    half = len(x) // 2
    out = []
    for dl in delays:
        rd = delay(r, dl)
        # Wiener-Hopf: R w = -p with R the autocorrelation of rd, p its cross-correlation with d.
        a, b = rd[:half], d[:half]
        ac = signal.correlate(a, a, mode="full", method="fft")[half - 1:half - 1 + taps] / half
        xc = signal.correlate(b, a, mode="full", method="fft")[half - 1:half - 1 + taps] / half
        ac[0] *= 1 + 1e-6                                 # tiny ridge for conditioning
        w = -linalg.solve_toeplitz(ac, xc)
        e = d + signal.lfilter(w, 1, rd)
        nps = int(NPERSEG * fs / 48_000)                  # same frequency resolution as the ceiling
        att = 10 * np.log10(band_power(d[half:], fs, band, nps) / band_power(e[half:], fs, band, nps))
        out.append({"delay_samples": int(dl), "delay_ms": 1e3 * dl / fs, "attenuation_db": float(att)})
    return out


def phase_rotate(z: np.ndarray, phi_deg: float) -> np.ndarray:
    """Shift every frequency component of z by phi degrees (constant phase error across frequency)."""
    phi = np.deg2rad(phi_deg)
    return np.cos(phi) * z + np.sin(phi) * np.imag(signal.hilbert(z))


def fxlms(x: np.ndarray, d: np.ndarray, s: np.ndarray, taps: int, mu: float,
          phase_error_deg: float = 0.0, loop_delay: int = 0, block: int = 1) -> dict:
    """Offline filtered-x LMS.

    e[n] = d[n] + (z^-Δ S y)[n], y = W x, update W += -μ e[n] r̂[n..n-L+1] / (L·P_r̂)
    with r̂ = Ŝ x the filtered reference. Ŝ is the true S (plus the loop delay) with every frequency
    shifted by `phase_error_deg`, which is the textbook knob: FxLMS converges for |error| < 90° and
    diverges beyond. The step is normalised by the reference power so μ is dimensionless.
    """
    n = len(x)
    s_full = np.concatenate([np.zeros(loop_delay), s])
    r_true = signal.fftconvolve(x, s_full)[:n]
    r_hat = phase_rotate(r_true, phase_error_deg)
    p = np.mean(r_hat ** 2) * taps
    w = np.zeros(taps)
    xbuf = np.zeros(taps)
    y = np.zeros(n)
    e = np.zeros(n)
    ls = len(s_full)
    ybuf = np.zeros(ls)                                   # recent outputs, newest first
    s_rev = s_full                                        # (S y)[n] = Σ s[k] y[n-k]
    grad = np.zeros(taps)
    for i in range(n):
        xbuf[1:] = xbuf[:-1]
        xbuf[0] = x[i]
        y[i] = w @ xbuf
        ybuf[1:] = ybuf[:-1]
        ybuf[0] = y[i]
        e[i] = d[i] + s_rev @ ybuf
        lo = i - taps + 1
        rv = r_hat[lo:i + 1][::-1] if lo >= 0 else np.concatenate([r_hat[:i + 1][::-1], np.zeros(-lo)])
        grad += e[i] * rv
        if (i + 1) % block == 0:
            w -= mu * grad / p
            grad[:] = 0
            if not np.all(np.isfinite(w)) or np.abs(w).max() > 1e6:
                e[i + 1:] = np.nan
                break
    return {"e": e, "w": w}


def running_attenuation_db(d: np.ndarray, e: np.ndarray, fs: int, band: tuple[float, float],
                           win_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """In-band attenuation 10·log10(Pd/Pe) in consecutive windows; NaN once e has diverged.

    Both signals are band-passed first: out-of-band noise at the mic is not cancellable and would
    otherwise set a floor that has nothing to do with the controller.
    """
    w = int(win_s * fs)
    k = len(d) // w
    bad = np.flatnonzero(~np.isfinite(e))
    good = len(e) if len(bad) == 0 else int(bad[0])
    ef = np.full(len(e), np.nan)
    if good > 3 * 8:                                      # filtfilt needs a few samples
        ef[:good] = bandpass(e[:good], fs, band)
    dd = bandpass(d, fs, band)[:k * w].reshape(k, w)
    ee = ef[:k * w].reshape(k, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        att = 10 * np.log10(np.mean(dd ** 2, 1) / np.mean(ee ** 2, 1))
    return (np.arange(k) + 0.5) * win_s, att
