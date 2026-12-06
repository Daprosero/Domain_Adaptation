"""STF-KernelSHAP on MIL-CREDA's subject decisions (ADHD/Control Children).

MIL-CREDA decides per subject, from a bag of up to 60 windows, so the explanation is per bag. A
player is one channel x band cell, and a coalition applies the same mask to every window of the
bag: the cells it leaves out are replaced by the zero spectral baseline of `stf_kernelshap_core`
(a band-stop), the windows are rebuilt by the inverse FFT, and the whole bag goes through the model.
The bands are those of `spectral_trunk` (1-4, 4-8, 8-13, 13-30, 30-45 Hz), so the full coalition
gives back every frequency the model reads. The windows perturbed are the ones the model receives,
already filtered 1-45 Hz and re-referenced to the common average, so muting a channel does not leak
into the others through the reference.

`run_unit` retrains a unit's MIL-CREDA pick exactly as `attention_influence.run_ieee` does, checks
that it reproduces the reported test BA and AUC, checks that the phase-1 model reproduces the base's
own prediction, and explains every target-test subject under both models: the logit of P(ADHD).
Writes `stf-<unit_key>-<tag>.json`.
"""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import numpy as np

from MIL_CREDA_EEG.stf_kernelshap_core import (SegmentFFTConfig, SegmentFFTTransform, STFCellPartition,
                                               STFKernelSHAPExplainer)

RATE = 128
#: the trunk's bands (`spectral_trunk.BANDS`), repeated here so the explainer imports without torch
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
BAND_LABELS = ("delta", "theta", "alpha", "beta", "gamma")
#: channel order of the IEEE recordings (`xds_pilot.IEEE_CHANNELS`, the STF-KernelSHAP loader order)
CHANNELS = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
            "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz")
#: coalitions per subject and seed, as chapter 6's ADHD runs (nsamples 500, random_state 42)
NSAMPLES, SEED = 500, 42
#: coalitions rebuilt and predicted at once (60 windows x 19 channels x 512 samples each)
CHUNK = 25


class BagSTFExplainer(STFKernelSHAPExplainer):
    """`STFKernelSHAPExplainer` over a bag `X` (n, C, T): one mask per channel x cell, shared by all
    windows; `bag_predict_fn` maps (m, n, C, T) to (m, outputs)."""

    def __init__(self, bag_predict_fn, X, bands=BANDS, fs: float = RATE, nfft: int | None = None,
                 chunk: int = CHUNK):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"X must be (n, C, T), got {X.shape}")
        T = X.shape[-1]
        config = SegmentFFTConfig(fs=float(fs), time_segments_sec=[(0.0, T / float(fs))],
                                  freq_bands_hz=[(float(a), float(b)) for a, b in bands], nfft=int(nfft or T))
        transform = SegmentFFTTransform(config)
        partition = STFCellPartition(time_intervals_sec=[(0.0, T / float(fs))],
                                     freq_bands_hz=config.freq_bands_hz)
        self.bag_predict_fn, self.chunk, self.X = bag_predict_fn, int(chunk), X
        # needed before the parent's constructor, which evaluates the empty coalition
        self.x_tf_bag = np.stack([transform.forward(x) for x in X])          # (n, C, S, K)
        super().__init__(model_predict_fn=bag_predict_fn, x_n=X[0], transform=transform, partition=partition)

    def coalition_to_bag(self, z_tilde) -> np.ndarray:
        mask = self._h_tf(self._h_q(z_tilde))                                 # (C, S, K)
        masked = mask * self.x_tf_bag + (1.0 - mask) * self.baseline_tf
        n, C, T = self.X.shape
        rec = np.zeros((n, C, T), dtype=np.float32)
        for s, seg in enumerate(self.transform.last_segment_indices_):
            idx = seg["sample_indices"]
            rec[:, :, idx] = np.fft.irfft(masked[:, :, s, :], n=self.transform.config.nfft,
                                          axis=-1)[..., :len(idx)].real
        return rec

    def _coalition_model(self, z_batch):
        z_batch = np.atleast_2d(np.asarray(z_batch, dtype=float))
        out = []
        for i in range(0, len(z_batch), self.chunk):
            xb = np.stack([self.coalition_to_bag(z) for z in z_batch[i:i + self.chunk]])
            scores = np.asarray(self.bag_predict_fn(xb), dtype=float)
            out.append(scores[:, None] if scores.ndim == 1 else scores)
        return np.concatenate(out)

    def explain_cells(self, nsamples=NSAMPLES, l1_reg=False, seed: int | None = None, silent: bool = True) -> dict:
        """phi (outputs, C, Q), the base value (empty coalition) and the full-coalition output; every
        cell is kept (no l1 selection: with 95 players chapter 6's num_features(200) keeps all too)."""
        if seed is not None:
            np.random.seed(seed)
        sv = self.shap_values(np.ones((1, self.M_tilde)), nsamples=nsamples, l1_reg=l1_reg, silent=silent)
        if isinstance(sv, list):
            phi = np.stack([v[0] for v in sv])
        else:
            sv = np.asarray(sv)
            phi = np.transpose(sv[0], (1, 0)) if sv.ndim == 3 else sv[0][None, :]
        return {"phi": phi.reshape(phi.shape[0], self.C, self.Q),
                "base": np.atleast_1d(np.asarray(self.expected_value, dtype=float)),
                "full": self._coalition_model(np.ones((1, self.M_tilde)))[0]}


def bag_logit_fn(model, device):
    """(m, n, C, T) -> (m, 1): logit of P(class 1 = ADHD) on the target path, one bag per row, read
    before the head's softmax (`EEGNetHead`: linear, then softmax), so log(p1 / p0) never saturates.
    Eval mode as in `two_phase.evaluate`."""
    import torch
    from MIL_CREDA_EEG import two_phase

    def fn(xb):
        bags = [torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32).to(device) for x in xb]
        modes = {m: m.training for m in model.modules()}
        model.eval()
        try:
            with torch.no_grad():
                Z = model.represent(model.bag_pairs(model.embed(bags, "target", chunk=two_phase.EVAL_CHUNK)))
                g = model.head.linear(Z).double()
        finally:
            for m, mode in modes.items():
                m.train(mode)
        return (g[:, 1] - g[:, 0]).cpu().numpy()[:, None]
    return fn


def explain_bags(model, bags, device, nsamples=NSAMPLES, seed=SEED) -> list[dict]:
    """One row per bag: subject, label, windows, logit, base, full-coalition logit and phi (C x bands)."""
    fn = bag_logit_fn(model, device)
    rows = []
    for k, b in enumerate(bags):
        X = b.windows.detach().cpu().numpy() if hasattr(b.windows, "detach") else np.asarray(b.windows)
        ex = BagSTFExplainer(fn, X)
        r = ex.explain_cells(nsamples=nsamples, seed=seed + k)
        rows.append({"subject": b.subject, "label": int(b.label), "n": int(X.shape[0]),
                     "logit": float(fn(X[None])[0, 0]), "base": float(r["base"][0]),
                     "full": float(r["full"][0]), "phi": r["phi"][0].round(8).tolist()})
    return rows


def run_unit(unit_key: str, tag: str = "cef", threads: int | None = 1, workdir=None, bases=None,
             ieee_root=None, picks=None, strict: bool = True, nsamples: int = NSAMPLES,
             subjects: int | None = None) -> dict:
    """Retrain the unit's `tag` pick (as `attention_influence.run_ieee`), check both models, explain
    the target-test subjects (the first `subjects` only, for a smoke run). Refuses, when `strict`, unless
    the pick reproduces its reported test BA and AUC within `IEEE_TOLERANCE`."""
    import torch
    from MIL_CREDA_EEG import attention_influence as AI, criteria_pool as C, ieee_pool as I, xcompare as XC

    t0 = time.time()
    pick = json.loads(Path(picks or AI.IEEE_PICKS[tag]).read_text())["units"][unit_key]
    trial = int(pick["trial"])
    params = C.draw(AI.METHOD, I.PHASE2_SEED)[trial]
    tseed = C.train_seed(I.PHASE2_SEED, trial)
    threads = int(threads or os.environ.get("MIL_CREDA_THREADS") or os.cpu_count() or 2)
    s = I._setup(unit_key, [AI.METHOD], bases or I.BASES, threads, ieee_root)
    workdir = Path(workdir) if workdir else Path.cwd()
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / f"stf-{unit_key}-{tag}.json"
    try:
        b, tt, dev, cut = s["b"], s["sides"]["target_test"], s["dev"], s["cut"]
        phase1 = copy.deepcopy(b["prepared"])           # before training, which may touch the base
        model, _ = C.train(AI.METHOD, params, b, s["sides"], s["cfg"], dev, tseed, s["rot"], s["name"], I.EPOCHS2)
        with C._wrapper(AI.METHOD, b, params.get("tau_att", 1.0)), torch.no_grad():
            on_test = XC.snapshot(model, tt, cut, dev)
            on_p1 = XC.snapshot(phase1, tt, cut, dev)
        gap = max(abs(float(on_test["BA"]) - float(pick["BA"])), abs(float(on_test["AUC"]) - float(pick["AUC"])))
        gap1 = max(abs(float(on_p1["BA"]) - float(b["predict"]["BA"])),
                   abs(float(on_p1["AUC"]) - float(b["predict"]["AUC"])))
        out = {"unitKey": unit_key, "tag": tag, "trial": trial, "params": params, "trainSeed": tseed,
               "threads": threads, "cut": cut, "pickBA": pick["BA"], "pickAUC": pick["AUC"],
               "BAtest": on_test["BA"], "AUCtest": on_test["AUC"], "reproduction": gap,
               "reproduces": gap <= AI.IEEE_TOLERANCE, "phase1BA": on_p1["BA"], "phase1AUC": on_p1["AUC"],
               "phase1Reproduction": gap1, "strict": bool(strict), "nsamples": int(nsamples), "seed": SEED,
               "bands": [list(x) for x in BANDS], "bandLabels": list(BAND_LABELS), "channels": list(CHANNELS)}
        if out["reproduces"] or not strict:
            bags = list(tt)[:subjects] if subjects else list(tt)
            out["models"] = {"phase1": explain_bags(phase1, bags, dev, nsamples),
                             "milcreda": explain_bags(model, bags, dev, nsamples)}
    finally:
        s["stack"].close()
    out["seconds"] = round(time.time() - t0, 1)
    target.write_text(json.dumps(out))
    if "models" not in out:
        raise RuntimeError(f"{unit_key} {tag}: test BA/AUC {out['BAtest']}/{out['AUCtest']} do not reproduce "
                           f"the pick's {pick['BA']}/{pick['AUC']}")
    return out
