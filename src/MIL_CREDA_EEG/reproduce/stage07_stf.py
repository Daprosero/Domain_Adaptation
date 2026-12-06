"""Stage 07, chapter 6's attribution analysis on MIL-CREDA (ADHD/Control Children): which channels and
channel x band cells drive the subject decisions, in the source domain, in the target domain before
adaptation, and after it, and how faithful each explanation is. It connects the thesis's MIL-CREDA
chapter with its STF-KernelSHAP chapter; it is not part of the MIL-CREDA paper.

Per unit (`stf_attribution.run_unit`): the cef pick is retrained from the frozen phase-1 base exactly as
stage 05 retrains it, and the run refuses to explain it unless it reproduces the reported test BA and AUC.
Three conditions are explained: the held-out source subjects under phase 1 (`source`), the target-test
subjects under phase 1 (`targetBefore`) and under MIL-CREDA (`targetAfter`). Each bag gets chapter 6's
model-agnostic methods (KernelSHAP, LIME, Occlusion, STF-KernelSHAP) and Deletion MoRF / ROAD. The ten
units' target-test halves partition the cohort, so the target rows hold each of the 121 children once.

Maps follow chapter 6 (`stf_class_difference_CSR`, `plot_methods_rows_x6_topomap_difference`): the
median attribution over the ADHD children minus that over the controls, divided by its largest absolute
value. Two steps differ, both because ten models explain the cohort where chapter 6 had one. Every
subject is explained toward ADHD (the ADHD logit; LIME's ADHD probability), not toward its own class:
the head's two logits are nearly opposite, so the own-class contrast would add the two groups instead
of subtracting them. And every unit's attributions are first centered on that unit's class-balanced
median, because each model's zero-baseline offset would otherwise swamp the class difference.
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
SEED = 42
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


CONDS = (("source", "Source"), ("targetBefore", "Target, before adaptation"),
         ("targetAfter", "Target, after adaptation"))
METHOD_COLORS = {"KernelSHAP": "#1f77b4", "LIME": "#ff7f0e", "Occlusion": "#2ca02c", "STF-KernelSHAP": "#8c564b"}
#: chapter 6's figure sizes and fonts (`topoplots.py`)
CELL, FONT, LEGEND, NAMES = 3.1, 15.4, 14.3, 9.36
BOOTSTRAP = 300


def _load(summary_dir=None) -> dict:
    d = json.loads((Path(summary_dir or repro.results_dir(STAGE) / "summary") / "stf.json").read_text())
    if not d:
        raise ValueError("no explained unit in the summary")
    return d


def _outputs(rows, method) -> np.ndarray:
    """(subjects, ...) per-subject attributions toward ADHD: the ADHD logit for KernelSHAP, Occlusion and
    STF-KernelSHAP, the ADHD probability for LIME (chapter 6's topomap outputs)."""
    return np.array([r["maps"][method][1] for r in rows], float)


def _centered(A, y, units) -> np.ndarray:
    """Every unit's attributions centered on its class-balanced median (the mean of the unit's ADHD and
    control medians), so each model's offset is removed whatever the unit's class ratio."""
    A = A.copy()
    for u in set(units):
        m = units == u
        A[m] -= np.mean([np.median(A[m & (y == k)], 0) for k in (0, 1) if np.any(m & (y == k))], 0)
    return A


def _difference(A, y):
    return np.median(A[y == 1], 0) - np.median(A[y == 0], 0)


def _stable(A, y, units, reduce, rng) -> np.ndarray:
    """Cells whose class difference stays clear of zero over BOOTSTRAP resamples of the subjects
    (|z| > 2); the unit centering is redone inside every resample."""
    diff = reduce(_difference(_centered(A, y, units), y))
    B = []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(y), len(y))
        B.append(reduce(_difference(_centered(A[i], y[i], units[i]), y[i])))
    return np.abs(diff / (np.std(B, 0) + 1e-12)) > 2


def class_maps(summary_dir=None) -> dict:
    """Per condition: per method the normalized channel map (Figure A), STF-KernelSHAP's normalized
    channel x band map (Figure B), class sizes and the cells stable under a subject bootstrap."""
    d = _load(summary_dir)
    meta = next(iter(d.values()))
    out = {"channels": meta["channels"], "bandLabels": meta["bandLabels"], "bands": meta["bands"],
           "methods": meta["methods"], "units": sorted(d), "conditions": {}}
    rng = np.random.default_rng(SEED)
    for cond, _ in CONDS:
        rows = [r for u in sorted(d) for r in d[u]["conditions"][cond]]
        units = np.array([u for u in sorted(d) for _ in d[u]["conditions"][cond]])
        c = {"nADHD": int(sum(r["label"] for r in rows)), "nControl": int(sum(1 - r["label"] for r in rows)),
             "maps": {}, "stableCells": {}}
        y = np.array([r["label"] for r in rows])
        for m in meta["methods"]:
            A = _outputs(rows, m)
            channels = (lambda D: D.mean(-1)) if m == "STF-KernelSHAP" else (lambda D: D)
            if m == "STF-KernelSHAP":                             # chapter 6: cell differences, then mean
                cells = _difference(_centered(A, y, units), y)
                c["bandMap"] = (cells / (np.abs(cells).max() + 1e-12)).tolist()
                c["bandStable"] = _stable(A, y, units, lambda D: D, rng).tolist()
            diff = channels(_difference(_centered(A, y, units), y))
            c["maps"][m] = (diff / (np.abs(diff).max() + 1e-12)).tolist()
            c["stableCells"][m] = int(_stable(A, y, units, channels, rng).sum())
        c["bandStableCells"] = int(np.sum(c["bandStable"]))
        out["conditions"][cond] = c
    return out


def fidelity_table(summary_dir=None) -> dict:
    """Per condition and method: mean and std of the per-subject Deletion-AUC and ROAD-AUC, the mean
    curves, and the methods' mean rank over the two AUCs (lower Deletion, higher ROAD is better)."""
    d = _load(summary_dir)
    meta = next(iter(d.values()))
    out = {}
    for cond, _ in CONDS:
        rows = [r for u in sorted(d) for r in d[u]["conditions"][cond]]
        t = {}
        for m in meta["methods"]:
            f = [r["fidelity"][m] for r in rows]
            de, ro = np.array([x["deletionAUC"] for x in f]), np.array([x["roadAUC"] for x in f])
            t[m] = {"deletionAUC": [float(de.mean()), float(de.std(ddof=1))],
                    "roadAUC": [float(ro.mean()), float(ro.std(ddof=1))], "n": len(f),
                    "fractions": f[0]["fractions"], "morf": np.mean([x["morf"] for x in f], 0).tolist(),
                    "road": np.mean([x["road"] for x in f], 0).tolist()}
        dr = {m: r for r, m in enumerate(sorted(t, key=lambda m: t[m]["deletionAUC"][0]), 1)}
        rr = {m: r for r, m in enumerate(sorted(t, key=lambda m: -t[m]["roadAUC"][0]), 1)}
        for m in t:
            t[m]["meanRank"] = (dr[m] + rr[m]) / 2
        out[cond] = t
    return out


def _topomap(ax, values, info, names):
    import mne

    im, _ = mne.viz.plot_topomap(values, info, axes=ax, show=False, names=names, sensors=True, contours=3,
                                 cmap="RdBu_r", vlim=(-1.0, 1.0))
    for t in ax.texts:
        t.set_fontsize(NAMES)
    return im


def _colorbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Normalized difference", fontsize=FONT)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(labelsize=LEGEND)


def render(summary_dir=None, out=None) -> dict:
    """Figure A (methods x conditions, chapter 6's Figure 6.16 style), Figure B (STF-KernelSHAP bands x
    conditions, Figure 6.17), Figure C (Deletion MoRF and ROAD, Figure 6.18) and the fidelity table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import mne

    maps, table = class_maps(summary_dir), fidelity_table(summary_dir)
    out = Path(out) if out else repro.results_dir(STAGE) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    summ = out.parent / "summary"
    summ.mkdir(exist_ok=True)
    (summ / "maps.json").write_text(json.dumps(maps, indent=1))
    (summ / "fidelity.json").write_text(json.dumps(table, indent=1))
    (summ / "fidelity.tex").write_text(fidelity_latex(table))
    info = mne.create_info(ch_names=maps["channels"], sfreq=1, ch_types="eeg")
    info.set_montage("standard_1020", on_missing="ignore")
    names, methods = maps["channels"], maps["methods"]
    files = {}

    def row_label(ax, text):
        ax.text(-0.12, 0.5, text, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=FONT)

    fig, axes = plt.subplots(len(CONDS), len(methods), figsize=(CELL * len(methods), CELL * len(CONDS)))
    for i, (cond, title) in enumerate(CONDS):
        for j, m in enumerate(methods):
            im = _topomap(axes[i, j], np.array(maps["conditions"][cond]["maps"][m]), info, names)
            if i == 0:
                axes[i, j].set_title(m, fontsize=FONT, pad=8)
        row_label(axes[i, 0], title)
    fig.subplots_adjust(left=.06, right=.9, top=.94, bottom=.03, wspace=.06, hspace=.08)
    _colorbar(fig, im, [0.92, 0.2, 0.013, 0.6])
    files["methods"] = out / "stf-milcreda-xai.pdf"
    fig.savefig(files["methods"], dpi=300, bbox_inches="tight")
    fig.savefig(files["methods"].with_suffix(".png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    bands = [lab.capitalize() for lab in maps["bandLabels"]]
    fig, axes = plt.subplots(len(CONDS), len(bands), figsize=(CELL * len(bands), 3.0 * len(CONDS)))
    for i, (cond, title) in enumerate(CONDS):
        B = np.array(maps["conditions"][cond]["bandMap"])
        for j, b in enumerate(bands):
            im = _topomap(axes[i, j], B[:, j], info, names)
            if i == 0:
                axes[i, j].set_title(b, fontsize=FONT, pad=8)
        row_label(axes[i, 0], title)
    fig.subplots_adjust(left=.06, right=.9, top=.94, bottom=.03, wspace=.06, hspace=.08)
    _colorbar(fig, im, [0.92, 0.2, 0.012, 0.6])
    files["bands"] = out / "stf-milcreda-stf.pdf"
    fig.savefig(files["bands"], dpi=300, bbox_inches="tight")
    fig.savefig(files["bands"].with_suffix(".png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    styles = {"targetBefore": "--", "targetAfter": "-"}
    for cond, ls in styles.items():
        for m in methods:
            t = table[cond][m]
            for k, key in enumerate(("morf", "road")):
                ax[k].plot(t["fractions"], t[key], ls, color=METHOD_COLORS[m], marker="o", linewidth=1.4,
                           markersize=4.0)
    ax[0].set_ylabel("Predicted-class score", fontsize=FONT)
    ax[0].set_ylim(0, 1.05)
    ax[1].set_ylabel("Score gap", fontsize=FONT)
    for a in ax:
        a.set_xlabel("Percentage removed [%]", fontsize=FONT)
        a.set_xlim(0, 100)
        a.grid(alpha=0.3)
        a.tick_params(labelsize=FONT)
    handles = [Line2D([], [], color=METHOD_COLORS[m], marker="o", label=m) for m in methods]
    handles += [Line2D([], [], color="k", linestyle=styles[c], label=t) for c, t in CONDS if c in styles]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=LEGEND,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    files["fidelity"] = out / "stf-milcreda-dr.pdf"
    fig.savefig(files["fidelity"], dpi=300, bbox_inches="tight")
    fig.savefig(files["fidelity"].with_suffix(".png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    for f in list(files.values()):
        print(f)
    c = maps["conditions"]
    print("subjects:", {k: (v["nADHD"], v["nControl"]) for k, v in c.items()})
    print("stable cells:", {k: {**v["stableCells"], "bands": v["bandStableCells"]} for k, v in c.items()})
    return files


def fidelity_latex(table) -> str:
    """Chapter 6's fidelity table layout (`tab:obj3-xai-fidelity-mi`): Deletion-AUC and ROAD-AUC, one
    column per condition, methods sorted by their global mean rank over the six columns, best value per
    column in bold, the proposed method's name in bold."""
    conds = [c for c, _ in CONDS]
    heads = {"source": "Source", "targetBefore": "Before", "targetAfter": "After"}
    methods = list(next(iter(table.values())))
    cols = [(c, "deletionAUC") for c in conds] + [(c, "roadAUC") for c in conds]
    best = {}
    ranks = {m: [] for m in methods}
    for c, k in cols:
        order = sorted(methods, key=lambda m: table[c][m][k][0] * (1 if k == "deletionAUC" else -1))
        best[(c, k)] = order[0]
        for r, m in enumerate(order, 1):
            ranks[m].append(r)
    fmt = lambda v: f"{v:.3f}".replace("-", "$-$")
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             r"\textbf{Method} & \multicolumn{3}{c}{\textbf{Deletion-AUC} \boldmath{$\downarrow$}} "
             r"& \multicolumn{3}{c}{\textbf{ROAD-AUC} \boldmath{$\uparrow$}} \\",
             r"\cmidrule{2-7}",
             " & " + " & ".join(r"{\textbf{" + heads[c] + "}}" for c, _ in cols) + r" \\", r"\midrule"]
    for m in sorted(methods, key=lambda m: np.mean(ranks[m])):
        name = r"\textbf{" + m + "}" if m == "STF-KernelSHAP" else m
        cells = []
        for c, k in cols:
            mean, std = table[c][m][k]
            v = f"{fmt(mean)}~$\\pm$~{fmt(std)}"
            cells.append(r"\textbf{" + v + "}" if best[(c, k)] == m else v)
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


#: case-study units: where the adaptation helps most (r3h1, BA 0.500 -> 0.833) and where it hurts (r1h1)
CASES = ("ieee-r3h1", "ieee-r1h1")


def unit_band_maps(units=CASES, summary_dir=None) -> dict:
    """Per unit, STF-KernelSHAP's normalized channel x band map before and after adaptation. One model
    explains each unit, as in chapter 6, so no centering is applied; every subject is read on the ADHD
    output, as in `class_maps`. Also the unit's test BA under each model and how many decisions changed."""
    d = _load(summary_dir)
    out = {}
    for u in units:
        x = d[u]
        maps = {}
        for cond in ("targetBefore", "targetAfter"):
            rows = x["conditions"][cond]
            y = np.array([r["label"] for r in rows])
            D = _difference(_outputs(rows, "STF-KernelSHAP"), y)
            maps[cond] = (D / (np.abs(D).max() + 1e-12)).tolist()
        B, A = x["conditions"]["targetBefore"], x["conditions"]["targetAfter"]
        out[u] = {"maps": maps, "BAbefore": x["phase1BA"], "BAafter": x["BAtest"],
                  "AUCbefore": x["phase1AUC"], "AUCafter": x["AUCtest"],
                  "changed": int(sum(b["predicted"] != a["predicted"] for b, a in zip(B, A))), "n": len(B),
                  "nADHD": int(sum(r["label"] for r in B))}
    return out


def render_cases(units=CASES, summary_dir=None, out=None) -> Path:
    """Case-study figure: STF-KernelSHAP bands before and after adaptation for each unit of `units`,
    in chapter 6's Figure 6.17 style (one row per unit and condition)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    cases = unit_band_maps(units, summary_dir)
    meta = next(iter(_load(summary_dir).values()))
    out = Path(out) if out else repro.results_dir(STAGE) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "summary").mkdir(exist_ok=True)
    (out.parent / "summary" / "cases.json").write_text(json.dumps(cases, indent=1))
    info = mne.create_info(ch_names=meta["channels"], sfreq=1, ch_types="eeg")
    info.set_montage("standard_1020", on_missing="ignore")
    bands = [lab.capitalize() for lab in meta["bandLabels"]]
    name = lambda u: "Rotation {}, half {}".format(*(int(k) + 1 for k in u[-3::2]))   # ieee-r3h1 -> 4, 2
    rows = [(u, cond, f"{name(u)},\n{label} adaptation")
            for u in cases for cond, label in (("targetBefore", "before"), ("targetAfter", "after"))]
    fig, axes = plt.subplots(len(rows), len(bands), figsize=(CELL * len(bands), 3.0 * len(rows)))
    for i, (u, cond, title) in enumerate(rows):
        D = np.array(cases[u]["maps"][cond])
        for j, b in enumerate(bands):
            im = _topomap(axes[i, j], D[:, j], info, meta["channels"])
            if i == 0:
                axes[i, j].set_title(b, fontsize=FONT, pad=8)
        axes[i, 0].text(-0.14, 0.5, title, transform=axes[i, 0].transAxes, rotation=90, va="center",
                        ha="center", fontsize=FONT)
    fig.subplots_adjust(left=.07, right=.9, top=.95, bottom=.03, wspace=.06, hspace=.08)
    _colorbar(fig, im, [0.92, 0.25, 0.012, 0.5])
    pdf = out / "stf-milcreda-cases.pdf"
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    fig.savefig(pdf.with_suffix(".png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(pdf, {u: (c["BAbefore"], c["BAafter"], c["changed"]) for u, c in cases.items()})
    return pdf
