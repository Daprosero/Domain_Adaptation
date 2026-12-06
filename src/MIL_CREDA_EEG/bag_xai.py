"""Chapter 6's model-agnostic XAI methods and fidelity curves, carried to MIL-CREDA's bags.

Chapter 6 (https://github.com/Daprosero/STF-KernelSHAP, `xai/runner.py`, `visualization/topoplots.py`)
explains one 4 s window: KernelSHAP, LIME and Occlusion act on its 19 x 512 (channel, time) points,
and Deletion MoRF / ROAD remove the most (least) relevant of those points. MIL-CREDA decides per
subject, so here a feature is the same (channel, time) point in every window of the subject's bag,
and removing it replaces that point in all of the bag's windows.

* KernelSHAP: shap's KernelExplainer over the C*T binary players, nsamples 500 and
  `l1_reg="num_features(200)"` (chapter 6's values). A removed point takes the training mean at that
  (channel, time), the bag analogue of chapter 6's training background.
* LIME: chapter 6 runs LimeTabularExplainer, whose Gaussian samples replace a whole window and have
  no meaning for a bag. LIME's interpretable representation is used instead: 1000 random binary
  masks (the first one keeps everything), removed points take the training mean, an exponential
  kernel on the cosine distance to the full mask (width 0.25, as lime_image), and a ridge surrogate on
  the 200 highest-weight features (lime's `highest_weights`). It explains probabilities.
* Occlusion: per channel a 1 s window (128 samples) slid by 0.25 s (32), filled with the training
  mean; relevance is the clean score minus the occluded one, spread over the window and averaged
  over the overlapping windows (chapter 6's values).
* Fidelity (`fidelity`): fractions 0-100 %, the score is the probability of the class the model
  predicts on the clean bag, removed features take 0. MoRF removes in decreasing signed relevance,
  LeRF in increasing; ROAD is the LeRF - MoRF gap. Both AUCs are trapezoids over the fraction in
  [0, 1] (chapter 6's `topoplots.py`).

Every explainer takes `fn`, mapping bags (m, n, C, T) to (m, outputs), and returns (outputs, C, T).
"""
from __future__ import annotations

import numpy as np

KERNELSHAP_NSAMPLES, KERNELSHAP_L1 = 500, "num_features(200)"
LIME_NSAMPLES, LIME_FEATURES, LIME_WIDTH = 1000, 200, 0.25
OCC_WINDOW, OCC_STRIDE = 128, 32
FRACTIONS = [0, 1, 2, 5, 10, 20, 30, 50, 70, 90, 100]
CHUNK = 25


def mask_bag(X, keep, fill) -> np.ndarray:
    """Every window of `X` (n, C, T) with the points where `keep` (C, T) is False set to `fill` (C, T)."""
    keep = np.asarray(keep, bool)
    return np.where(keep[None], np.asarray(X), np.asarray(fill, np.float32)[None]).astype(np.float32)


def _predict(fn, bags, chunk=CHUNK) -> np.ndarray:
    out = []
    for i in range(0, len(bags), chunk):
        s = np.asarray(fn(np.stack(bags[i:i + chunk])), dtype=float)
        out.append(s[:, None] if s.ndim == 1 else s)
    return np.concatenate(out)


def _masked_fn(fn, X, fill, chunk=CHUNK):
    C, T = X.shape[1:]
    return lambda Z: _predict(fn, [mask_bag(X, z.reshape(C, T) > 0.5, fill) for z in np.atleast_2d(Z)], chunk)


def kernelshap(fn, X, fill, nsamples=KERNELSHAP_NSAMPLES, l1_reg=KERNELSHAP_L1, seed=None, chunk=CHUNK) -> dict:
    """phi (outputs, C, T), base (all points removed) and full (nothing removed) per output."""
    import shap

    X = np.asarray(X, np.float32)
    C, T = X.shape[1:]
    M = C * T
    f = _masked_fn(fn, X, fill, chunk)
    if seed is not None:
        np.random.seed(seed)
    ex = shap.KernelExplainer(f, np.zeros((1, M)))
    sv = ex.shap_values(np.ones((1, M)), nsamples=nsamples, l1_reg=l1_reg, silent=True)
    if isinstance(sv, list):
        phi = np.stack([v[0] for v in sv])
    else:
        sv = np.asarray(sv)
        phi = np.transpose(sv[0], (1, 0)) if sv.ndim == 3 else sv[0][None]
    return {"phi": phi.reshape(-1, C, T), "base": np.atleast_1d(np.asarray(ex.expected_value, float)),
            "full": f(np.ones((1, M)))[0]}


def lime(fn, X, fill, nsamples=LIME_NSAMPLES, num_features=LIME_FEATURES, kernel_width=LIME_WIDTH, seed=None,
         chunk=CHUNK) -> np.ndarray:
    """LIME weights (outputs, C, T), zero outside each output's `num_features` selected points."""
    from sklearn.linear_model import Ridge

    X = np.asarray(X, np.float32)
    C, T = X.shape[1:]
    M = C * T
    rng = np.random.default_rng(seed)
    Z = np.ones((nsamples, M), np.float32)
    for i in range(1, nsamples):
        off = rng.integers(1, M + 1)
        Z[i, rng.choice(M, off, replace=False)] = 0
    y = _masked_fn(fn, X, fill, chunk)(Z)
    cos = Z.sum(1) / (np.sqrt(Z.sum(1)) * np.sqrt(M) + 1e-12)       # cosine similarity to the full mask
    w = np.sqrt(np.exp(-((1 - cos) ** 2) / kernel_width ** 2))
    phi = np.zeros((y.shape[1], M))
    for o in range(y.shape[1]):
        full = Ridge(alpha=0.01, fit_intercept=True).fit(Z, y[:, o], sample_weight=w)
        keep = np.argsort(-np.abs(full.coef_ * Z[0]))[:num_features]
        local = Ridge(alpha=1.0, fit_intercept=True).fit(Z[:, keep], y[:, o], sample_weight=w)
        phi[o, keep] = local.coef_
    return phi.reshape(-1, C, T)


def occlusion(fn, X, fill, window=OCC_WINDOW, stride=OCC_STRIDE, chunk=CHUNK) -> np.ndarray:
    """Occlusion relevance (outputs, C, T): clean score minus the score with one channel window filled."""
    X = np.asarray(X, np.float32)
    C, T = X.shape[1:]
    starts = list(range(0, T - window + 1, stride))
    keeps, spots = [], []
    for c in range(C):
        for s in starts:
            k = np.ones((C, T), bool)
            k[c, s:s + window] = False
            keeps.append(k)
            spots.append((c, s))
    scores = _predict(fn, [X] + [mask_bag(X, k, fill) for k in keeps], chunk)
    clean, occ = scores[0], scores[1:]
    rel = np.zeros((scores.shape[1], C, T))
    count = np.zeros((C, T))
    for (c, s), o in zip(spots, occ):
        rel[:, c, s:s + window] += (clean - o)[:, None]
        count[c, s:s + window] += 1
    return rel / np.maximum(count, 1)[None]


def _order(rel, most: bool, k: int) -> np.ndarray:
    """Indices removed at size k: the k most (least) relevant, ties at the cutoff included."""
    if k <= 0:
        return np.zeros(0, int)
    r = np.round(rel if most else -rel, 8)
    cut = np.sort(r)[::-1][min(k, len(r)) - 1]
    return np.flatnonzero(r >= cut)


def fidelity(prob_fn, X, relevance, remove, fractions=FRACTIONS, predicted=None, chunk=CHUNK) -> dict:
    """Deletion MoRF and ROAD for one bag. `relevance` is the flat signed relevance of the F features
    toward the predicted class; `remove(keep)` rebuilds the bag with the features where the flat
    boolean `keep` is False removed. Scores are the probability of the class predicted on the clean bag
    (`predicted`, default the argmax; MIL-CREDA decides with its own cut)."""
    rel = np.asarray(relevance, float).ravel()
    F = rel.size
    clean = _predict(prob_fn, [np.asarray(X, np.float32)], chunk)[0]
    c = int(np.argmax(clean)) if predicted is None else int(predicted)
    bags = []
    for most in (True, False):
        for p in fractions:
            keep = np.ones(F, bool)
            keep[_order(rel, most, int(round(p / 100 * F)))] = False
            bags.append(remove(keep))
    s = _predict(prob_fn, bags, chunk)[:, c]
    morf, lerf = s[:len(fractions)], s[len(fractions):]
    x = np.asarray(fractions, float) / 100
    road = lerf - morf
    return {"predicted": c, "fractions": list(fractions), "morf": morf.tolist(), "lerf": lerf.tolist(),
            "road": road.tolist(), "deletionAUC": float(np.trapezoid(morf, x)),
            "roadAUC": float(np.trapezoid(road, x))}
