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
own prediction, and explains three conditions: the held-out source subjects under the phase-1 model,
the target-test subjects under the phase-1 model (before adaptation) and under MIL-CREDA (after).
Each bag gets STF-KernelSHAP and chapter 6's other model-agnostic methods (`bag_xai`: KernelSHAP,
LIME, Occlusion), on the head's logits and probabilities, plus Deletion MoRF and ROAD.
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


#: outputs of `bag_output_fn`, in order
OUTPUTS = ("logitControl", "logitADHD", "probControl", "probADHD")
#: methods explained per bag, in chapter 6's column order (model-agnostic ones only)
METHODS = ("KernelSHAP", "LIME", "Occlusion", "STF-KernelSHAP")
#: training windows averaged into the fill of KernelSHAP, LIME and Occlusion (chapter 6's LIME rule caps at 200)
FILL_WINDOWS = 200
#: conditions explained per unit: (key, model, side, domain)
CONDITIONS = (("source", "phase1", "source_test", "source"), ("targetBefore", "phase1", "target_test", "target"),
              ("targetAfter", "milcreda", "target_test", "target"))
#: training side whose windows give each domain's fill
FILL_SIDE = {"source": "source", "target": "target"}


def bag_output_fn(model, device, domain: str = "target"):
    """(m, n, C, T) -> (m, 4): the head's two logits (before the softmax) and its two probabilities,
    class 1 = ADHD, one bag per row, through `domain`'s path. Eval mode as in `two_phase.evaluate`."""
    import torch
    from MIL_CREDA_EEG import two_phase

    def fn(xb):
        bags = [torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32).to(device) for x in xb]
        modes = {m: m.training for m in model.modules()}
        model.eval()
        try:
            with torch.no_grad():
                Z = model.represent(model.bag_pairs(model.embed(bags, domain, chunk=two_phase.EVAL_CHUNK)))
                g = model.head.linear(Z).double()
        finally:
            for m, mode in modes.items():
                m.train(mode)
        return torch.cat([g, torch.softmax(g, -1)], 1).cpu().numpy()
    return fn


def _windows(b) -> np.ndarray:
    return b.windows.detach().cpu().numpy() if hasattr(b.windows, "detach") else np.asarray(b.windows)


def train_fill(bags, n: int = FILL_WINDOWS, seed: int = SEED) -> np.ndarray:
    """Mean (C, T) of `n` training windows drawn at random from `bags`: the value a removed point takes
    in KernelSHAP, LIME and Occlusion (chapter 6 fills with the mean of a training background)."""
    W = np.concatenate([_windows(b) for b in bags])
    idx = np.random.default_rng(seed).choice(len(W), min(n, len(W)), replace=False)
    return W[idx].mean(0).astype(np.float32)


def explain_subject(fn, X, fill, cut: float, seed: int, nsamples: int = NSAMPLES) -> dict:
    """The four methods on one bag, reduced to what the figures and the table need: per method the
    channel map of every output (STF-KernelSHAP: channel x band), and Deletion MoRF / ROAD toward the
    class the model predicts (p(ADHD) > cut), on probabilities as in chapter 6."""
    from MIL_CREDA_EEG import bag_xai as BX

    X = np.asarray(X, np.float32)
    C, T = X.shape[1:]
    out = fn(X[None])[0]
    pred = int(out[3] > cut)
    probs = lambda xb: fn(xb)[:, 2:]
    times, maps, rel = {}, {}, {}
    t = time.time()
    stf = BagSTFExplainer(fn, X)
    r = stf.explain_cells(nsamples=nsamples, seed=seed)
    times["STF-KernelSHAP"] = time.time() - t
    maps["STF-KernelSHAP"], rel["STF-KernelSHAP"] = r["phi"], r["phi"][2 + pred].ravel()
    t = time.time()
    ks = BX.kernelshap(fn, X, fill, seed=seed)
    times["KernelSHAP"] = time.time() - t
    maps["KernelSHAP"], rel["KernelSHAP"] = ks["phi"].mean(-1), ks["phi"][2 + pred].ravel()
    t = time.time()
    li = BX.lime(probs, X, fill, seed=seed)
    times["LIME"] = time.time() - t
    maps["LIME"], rel["LIME"] = li.mean(-1), li[pred].ravel()
    t = time.time()
    oc = BX.occlusion(fn, X, fill)
    times["Occlusion"] = time.time() - t
    maps["Occlusion"], rel["Occlusion"] = oc.mean(-1), oc[2 + pred].ravel()
    zero = np.zeros((C, T), np.float32)
    fid = {}
    for m in METHODS:
        remove = ((lambda keep: stf.coalition_to_bag(keep.astype(float))) if m == "STF-KernelSHAP"
                  else (lambda keep: BX.mask_bag(X, keep.reshape(C, T), zero)))
        fid[m] = BX.fidelity(probs, X, rel[m], remove, predicted=pred)
    return {"outputs": out.tolist(), "predicted": pred, "n": int(X.shape[0]),
            "stfBase": r["base"].tolist(), "stfFull": np.asarray(r["full"]).tolist(),
            "maps": {m: np.round(v, 8).tolist() for m, v in maps.items()}, "fidelity": fid,
            "seconds": {m: round(v, 2) for m, v in times.items()}}


def explain_bags(model, bags, device, fill, cut, domain="target", nsamples=NSAMPLES, seed=SEED) -> list[dict]:
    """One row per bag: subject, label and `explain_subject`'s result."""
    fn = bag_output_fn(model, device, domain)
    rows = []
    for k, b in enumerate(bags):
        row = explain_subject(fn, _windows(b), fill, cut, seed + k, nsamples)
        rows.append({"subject": b.subject, "label": int(b.label), **row})
    return rows


def run_unit(unit_key: str, tag: str = "cef", threads: int | None = 1, workdir=None, bases=None,
             ieee_root=None, picks=None, strict: bool = True, nsamples: int = NSAMPLES,
             subjects: int | None = None) -> dict:
    """Retrain the unit's `tag` pick (as `attention_influence.run_ieee`), check both models, and explain
    CONDITIONS: the held-out source subjects under phase 1, the target-test subjects under phase 1
    (before adaptation) and under MIL-CREDA (after). Only the first `subjects` bags of each side for a
    smoke run. Refuses, when `strict`, unless the pick reproduces its reported test BA and AUC within
    `IEEE_TOLERANCE`."""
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
        b, sides, dev, cut = s["b"], s["sides"], s["dev"], s["cut"]
        tt = sides["target_test"]
        phase1 = copy.deepcopy(b["prepared"])           # before training, which may touch the base
        model, _ = C.train(AI.METHOD, params, b, sides, s["cfg"], dev, tseed, s["rot"], s["name"], I.EPOCHS2)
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
               "phase1Reproduction": gap1, "phase1SourceTest": b.get("sourceTest"), "strict": bool(strict),
               "nsamples": int(nsamples), "seed": SEED, "outputs": list(OUTPUTS), "methods": list(METHODS),
               "bands": [list(x) for x in BANDS], "bandLabels": list(BAND_LABELS), "channels": list(CHANNELS)}
        if out["reproduces"] or not strict:
            models = {"phase1": phase1, "milcreda": model}
            fills = {d: train_fill(sides[side]) for d, side in FILL_SIDE.items()}
            out["conditions"] = {}
            for key, mkey, side, domain in CONDITIONS:
                bags = list(sides[side])[:subjects] if subjects else list(sides[side])
                out["conditions"][key] = explain_bags(models[mkey], bags, dev, fills[domain], cut, domain, nsamples)
                print(f"  {unit_key} {key}: {len(bags)} bags, {round(time.time() - t0)} s", flush=True)
    finally:
        s["stack"].close()
    out["seconds"] = round(time.time() - t0, 1)
    target.write_text(json.dumps(out))
    if "conditions" not in out:
        raise RuntimeError(f"{unit_key} {tag}: test BA/AUC {out['BAtest']}/{out['AUCtest']} do not reproduce "
                           f"the pick's {pick['BA']}/{pick['AUC']}")
    return out
