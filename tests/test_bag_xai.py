"""Bag-level KernelSHAP, LIME, Occlusion and the Deletion MoRF / ROAD fidelity curves (`bag_xai`)."""
import numpy as np
import pytest

pytest.importorskip("shap")

from MIL_CREDA_EEG import bag_xai as BX

RATE, T, C, N = 128, 256, 4, 5


def _bag(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / RATE
    X = 0.1 * rng.standard_normal((N, C, T))
    X[:, 2] += np.sin(2 * np.pi * 10 * t)          # the only channel the toy model reads
    return X.astype(np.float32)


def _scores(xb):
    """Toy bag model with two outputs (logit-like score of class 1 and its negative): channel-2 power."""
    s = (np.asarray(xb)[:, :, 2] ** 2).mean((1, 2))
    return np.stack([-s, s], 1)


def _probs(xb):
    g = _scores(xb)
    e = np.exp(g - g.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def test_mask_bag_replaces_removed_points_with_the_fill_in_every_window():
    X = _bag()
    keep = np.ones((C, T), bool)
    keep[1, :10] = False
    fill = np.full((C, T), 7.0, np.float32)
    out = BX.mask_bag(X, keep, fill)
    assert out.shape == X.shape
    assert np.all(out[:, 1, :10] == 7.0)
    np.testing.assert_array_equal(out[:, 1, 10:], X[:, 1, 10:])


def test_kernelshap_lands_on_the_channel_the_model_reads_and_is_efficient():
    X = _bag()[:, :, :16]                               # 64 players, so 300 coalitions resolve them
    fill = np.zeros((C, 16), np.float32)
    out = BX.kernelshap(_scores, X, fill, nsamples=300, l1_reg=False, seed=0)
    phi = out["phi"]                                    # (outputs, C, T)
    assert phi.shape == (2, C, 16)
    per_channel = phi[1].mean(1)
    assert int(np.argmax(per_channel)) == 2
    np.testing.assert_allclose(out["base"] + phi.sum((1, 2)), out["full"], rtol=1e-5, atol=1e-6)


def test_occlusion_windows_and_relevance():
    X, fill = _bag(), np.zeros((C, T), np.float32)
    phi = BX.occlusion(_scores, X, fill, window=64, stride=16)
    assert phi.shape == (2, C, T)
    assert int(np.argmax(phi[1].mean(1))) == 2
    assert np.allclose(phi[:, [0, 1, 3]], 0.0, atol=1e-7)


def test_lime_ranks_the_read_channel_first():
    X, fill = _bag(), np.zeros((C, T), np.float32)
    phi = BX.lime(_probs, X, fill, nsamples=400, num_features=50, seed=0)
    assert phi.shape == (2, C, T)
    assert int(np.argmax(np.abs(phi[1]).mean(1))) == 2
    assert np.count_nonzero(phi[1]) <= 50


def test_fidelity_curves_follow_chapter_6():
    X = _bag()
    rel = np.zeros((C, T))
    rel[2] = 1.0                                        # the read channel is the most relevant
    rel[0] = -1.0
    remove = lambda keep: BX.mask_bag(X, keep, np.zeros((C, T), np.float32))
    cur = BX.fidelity(_probs, X, rel.ravel(), lambda k: remove(k.reshape(C, T)))
    p = _probs(X[None])[0]
    c = int(np.argmax(p))
    assert cur["predicted"] == c
    assert cur["fractions"] == BX.FRACTIONS
    assert cur["morf"][0] == pytest.approx(p[c])
    assert cur["morf"][-1] == pytest.approx(cur["lerf"][-1])
    gap = np.array(cur["lerf"]) - np.array(cur["morf"])
    np.testing.assert_allclose(cur["road"], gap)
    x = np.array(BX.FRACTIONS) / 100
    assert cur["deletionAUC"] == pytest.approx(np.trapezoid(cur["morf"], x))
    assert cur["roadAUC"] == pytest.approx(np.trapezoid(gap, x))
    assert cur["morf"][1] < cur["morf"][0] or c == 0
