"""Bag-level STF-KernelSHAP (`stf_attribution`): one channel x band mask applied to every window of a bag."""
import numpy as np
import pytest

pytest.importorskip("shap")

from MIL_CREDA_EEG import stf_attribution as SA

RATE, T, C, N = 128, 512, 4, 6
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))


def _bag(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / RATE
    X = 0.1 * rng.standard_normal((N, C, T))
    X[:, 2] += np.sin(2 * np.pi * 10 * t)          # alpha on channel 2
    X[:, 0] += np.sin(2 * np.pi * 20 * t)          # beta on channel 0
    return X.astype(np.float32)


def _alpha_power(xb):
    """Toy bag model: mean over windows of channel-2 power in 8-13 Hz (one output per bag)."""
    f = np.fft.rfftfreq(T, 1 / RATE)
    band = (f >= 8) & (f < 13)
    P = np.abs(np.fft.rfft(xb[:, :, 2], axis=-1)) ** 2
    return P[..., band].sum(-1).mean(1)[:, None] / T


def test_full_coalition_keeps_the_band_content():
    X = _bag()
    ex = SA.BagSTFExplainer(_alpha_power, X, bands=BANDS, fs=RATE)
    rec = ex.coalition_to_bag(np.ones(ex.M_tilde))
    f = np.fft.rfftfreq(T, 1 / RATE)
    inside = (f >= 1) & (f <= 45)
    np.testing.assert_allclose(np.fft.rfft(rec, axis=-1)[..., inside], np.fft.rfft(X, axis=-1)[..., inside],
                               atol=1e-3)
    assert rec.shape == X.shape


def test_attribution_lands_on_the_cell_the_model_reads():
    ex = SA.BagSTFExplainer(_alpha_power, _bag(), bands=BANDS, fs=RATE)
    out = ex.explain_cells(nsamples=500, seed=0)
    phi = out["phi"][0]                             # (C, Q)
    assert phi.shape == (C, len(BANDS))
    assert np.unravel_index(np.argmax(np.abs(phi)), phi.shape) == (2, 2)
    assert np.abs(phi).sum() - abs(phi[2, 2]) < 1e-3 * abs(phi[2, 2])


def test_efficiency_base_plus_attributions_is_the_full_output():
    ex = SA.BagSTFExplainer(_alpha_power, _bag(1), bands=BANDS, fs=RATE)
    out = ex.explain_cells(nsamples=500, seed=0)
    np.testing.assert_allclose(out["base"] + out["phi"].sum((1, 2)), out["full"], rtol=1e-6, atol=1e-6)


def test_predictions_are_chunked():
    calls = []

    def fn(xb):
        calls.append(len(xb))
        return _alpha_power(xb)

    ex = SA.BagSTFExplainer(fn, _bag(), bands=BANDS, fs=RATE, chunk=7)
    ex.explain_cells(nsamples=60, seed=0)
    assert max(calls) <= 7
