"""Stage 07, STF-KernelSHAP on MIL-CREDA: which channel x band cells drive the subject decisions on
ADHD/Control Children, before and after adaptation. It connects the thesis's MIL-CREDA chapter with its
STF-KernelSHAP chapter; it is not part of the MIL-CREDA paper.

Per unit (`stf_attribution.run_unit`): the cef pick is retrained from the frozen phase-1 base exactly as
stage 05 retrains it, and the run refuses to explain it unless it reproduces the reported test BA and AUC.
Every target-test subject is then explained under the phase-1 model and under MIL-CREDA: 95 players
(19 channels x the trunk's 5 bands), one mask shared by the subject's windows, zero spectral baseline,
500 coalitions, the logit of ADHD read before the softmax. The ten units' target-test halves partition
the cohort, so the merged rows hold each of the 121 children once.

`render` draws, per model, the difference between the median attribution of the ADHD children and that
of the controls, normalized by its largest absolute value (chapter 6's `stf_class_difference_CSR`).
"""
from __future__ import annotations

import contextlib
import json
import tempfile
from pathlib import Path

import numpy as np

from MIL_CREDA_EEG import repro

STAGE = "07_stf_kernelshap"
UNITS = tuple(f"ieee-r{r}h{h}" for r in range(5) for h in range(2))
MODELS = (("phase1", "Phase 1 (source only)"), ("milcreda", "MIL-CREDA (adapted)"))
SMOKE_UNIT, SMOKE_SUBJECTS = "ieee-r3h1", 2


def raw_path(unit: str, root) -> Path:
    return Path(root) / f"stf-{unit}-cef.json"


@contextlib.contextmanager
def _lenient(AI):
    saved = AI.IEEE_TOLERANCE
    AI.IEEE_TOLERANCE = float("inf")
    try:
        yield saved
    finally:
        AI.IEEE_TOLERANCE = saved


def run(split=None, smoke: bool = False, out=None, strict: bool = True, threads: int = 1, manifests=None,
        units=None) -> Path:
    """Explain this account's portion of `units` (default UNITS) into `out` (default `<stage>/raw`). `strict=False` explains
    even a pick that does not reproduce (the gap stays in `reproduction`). `smoke=True` explains two
    subjects of SMOKE_UNIT, non-strict, into a temporary folder unless `out` is given."""
    from MIL_CREDA_EEG import attention_influence as AI
    from MIL_CREDA_EEG import stf_attribution as SA

    M = Path(manifests) if manifests else None
    kw = dict(bases=M / "ieee_pool_bases", picks=M / "attention_influence" / "ieee_cef_picks.json") if M else {}
    root = repro.ieee_root()
    if smoke:
        units, strict, subjects = [SMOKE_UNIT], False, SMOKE_SUBJECTS
        out = Path(out) if out else Path(tempfile.mkdtemp(prefix="stage07-smoke-"))
    else:
        units, subjects = repro.portion(tuple(units or UNITS), split), None
        out = Path(out) if out else repro.results_dir(STAGE) / "raw"
    for unit in units:
        print(f"{unit} -> {out}", flush=True)
        with contextlib.nullcontext() if strict else _lenient(AI):
            try:
                SA.run_unit(unit, "cef", threads, out, ieee_root=root, strict=strict, subjects=subjects, **kw)
            except RuntimeError as e:
                print(f"  refused: {e}")
        d = json.loads(raw_path(unit, out).read_text())
        print(f"  reproduction {d['reproduction']:.3g} (phase 1 {d['phase1Reproduction']:.3g}), "
              f"explained {'conditions' in d}, {d['seconds']} s", flush=True)
    return out


def merge(out=None, raw=None) -> Path:
    """Join the raw unit files under `raw` into `<stage>/summary/stf.json` and `status.json`."""
    raw = Path(raw) if raw else repro.results_dir(STAGE) / "raw"
    out = Path(out) if out else repro.results_dir(STAGE) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    units, status = {}, {"missing": [], "notExplained": [], "notReproduced": [], "strictFalse": []}
    for unit in UNITS:
        f = raw_path(unit, raw)
        if not f.exists():
            status["missing"].append(unit)
            continue
        d = json.loads(f.read_text())
        if not d.get("reproduces"):
            status["notReproduced"].append(f"{unit} ({d['reproduction']:.3g})")
        if not d.get("strict", True):
            status["strictFalse"].append(unit)
        if "conditions" not in d:
            status["notExplained"].append(unit)
            continue
        units[unit] = d
    (out / "stf.json").write_text(json.dumps(units))
    (out / "status.json").write_text(json.dumps(status, indent=1))
    print(f"merged {len(units)} units into {out}; " + ", ".join(f"{k} {len(v)}" for k, v in status.items()))
    return out


def class_maps(summary_dir=None) -> dict:
    """Per model: subjects per class, median attribution per class, their difference (ADHD - control) and
    the difference normalized by its largest absolute value, each (channels, bands)."""
    d = json.loads((Path(summary_dir or repro.results_dir(STAGE) / "summary") / "stf.json").read_text())
    if not d:
        raise ValueError("no explained unit in the summary")
    meta = next(iter(d.values()))
    out = {"channels": meta["channels"], "bandLabels": meta["bandLabels"], "bands": meta["bands"],
           "units": sorted(d), "models": {}}
    for key, _ in MODELS:
        rows = [r for u in d.values() for r in u["models"][key]]
        phi = np.array([r["phi"] for r in rows], float)
        y = np.array([r["label"] for r in rows])
        diff = np.median(phi[y == 1], 0) - np.median(phi[y == 0], 0)
        top = float(np.max(np.abs(diff)))
        out["models"][key] = {"nADHD": int((y == 1).sum()), "nControl": int((y == 0).sum()),
                              "diff": diff.tolist(), "diffNorm": (diff / top if top > 1e-12 else diff * 0).tolist(),
                              "medianBase": float(np.median([r["base"] for r in rows])),
                              "maxFullGap": float(max(abs(r["full"] - r["logit"]) for r in rows))}
    a, b = (np.ravel(out["models"][k]["diff"]) for k, _ in MODELS)
    out["pearsonPhase1MilCreda"] = float(np.corrcoef(a, b)[0, 1])
    return out


def render(summary_dir=None, out=None) -> Path:
    """Figure: one row per model, one topographic map per band, normalized ADHD - control difference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    maps = class_maps(summary_dir)
    out = Path(out) if out else repro.results_dir(STAGE) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "summary").mkdir(exist_ok=True)
    (out.parent / "summary" / "maps.json").write_text(json.dumps(maps, indent=1))
    info = mne.create_info(ch_names=maps["channels"], sfreq=1, ch_types="eeg")
    info.set_montage("standard_1020", on_missing="ignore")
    names = [f"{lab.capitalize()}\n{a}-{b} Hz" for lab, (a, b) in zip(maps["bandLabels"], maps["bands"])]
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(len(MODELS), len(names), figsize=(6.3, 2.9), constrained_layout=True)
    im = None
    for i, (key, title) in enumerate(MODELS):
        D = np.array(maps["models"][key]["diffNorm"])
        for j, name in enumerate(names):
            ax = axes[i, j]
            im, _ = mne.viz.plot_topomap(D[:, j], info, axes=ax, show=False, names=maps["channels"], sensors=True,
                                         contours=3, cmap="RdBu_r", vlim=(-1.0, 1.0))
            for t in ax.texts:
                t.set_fontsize(5)
            if i == 0:
                ax.set_title(name, fontsize=8)
        axes[i, 0].text(-0.25, 0.5, title, transform=axes[i, 0].transAxes, rotation=90, va="center", ha="center",
                        fontsize=8)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("Normalized difference (ADHD - control)", fontsize=8)
    pdf = out / "stf-milcreda-adhd.pdf"
    fig.savefig(pdf)
    fig.savefig(out / "stf-milcreda-adhd.png", dpi=200)
    plt.close(fig)
    m = maps["models"]
    print(f"{pdf}: {m['phase1']['nADHD']} ADHD / {m['phase1']['nControl']} control; "
          f"Pearson phase 1 vs MIL-CREDA {maps['pearsonPhase1MilCreda']:.3f}")
    return pdf
