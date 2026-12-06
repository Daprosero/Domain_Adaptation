"""Stage 07's maps and fidelity table on a synthetic summary."""
import json

import numpy as np
import pytest

from MIL_CREDA_EEG.reproduce import stage07_stf as S

C, Q, METHODS = 19, 5, ("KernelSHAP", "LIME", "Occlusion", "STF-KernelSHAP")


def _row(label, unit_offset, rng, effect_channel=4, effect_band=1):
    """Attributions of one subject: a large per-unit offset on every output, plus, for an ADHD subject,
    an effect on the ADHD output on one channel (one channel x band for STF)."""
    def outputs(shape, n_out):
        A = unit_offset + 0.05 * rng.standard_normal((n_out,) + shape)
        idx = (1, effect_channel) if len(shape) == 1 else (1, effect_channel, effect_band)
        A[idx] += 1.0 if label == 1 else 0.0
        return A.tolist()
    fid = {"fractions": [0, 50, 100], "morf": [0.9, 0.5, 0.5], "road": [0.0, 0.3, 0.0],
           "deletionAUC": 0.6, "roadAUC": 0.15}
    return {"label": label, "maps": {"KernelSHAP": outputs((C,), 4), "LIME": outputs((C,), 2),
                                     "Occlusion": outputs((C,), 4), "STF-KernelSHAP": outputs((C, Q), 4)},
            "fidelity": {m: fid for m in METHODS}}


def _summary(tmp_path):
    rng = np.random.default_rng(0)
    d = {}
    for u, offset in (("ieee-r0h0", 50.0), ("ieee-r0h1", -80.0)):
        rows = [_row(int(k % 3 != 0), offset, rng) for k in range(12)]   # 8 ADHD, 4 controls
        d[u] = {"channels": [f"c{i}" for i in range(C)], "bandLabels": ["a", "b", "c", "d", "e"],
                "bands": [[1, 4]] * 5, "methods": list(METHODS),
                "conditions": {k: rows for k, _ in S.CONDS}}
    (tmp_path / "stf.json").write_text(json.dumps(d))
    return tmp_path


def test_maps_center_each_unit_and_find_the_adhd_effect(tmp_path):
    maps = S.class_maps(_summary(tmp_path))
    c = maps["conditions"]["targetAfter"]
    assert (c["nADHD"], c["nControl"]) == (16, 8)
    for m in METHODS:
        v = np.array(c["maps"][m])
        assert int(np.argmax(np.abs(v))) == 4, m
        assert np.abs(v).max() == pytest.approx(1.0)
    B = np.array(c["bandMap"])
    assert np.unravel_index(np.argmax(np.abs(B)), B.shape) == (4, 1)
    assert c["stableCells"]["KernelSHAP"] >= 1


def test_fidelity_table_means_and_ranks(tmp_path):
    t = S.fidelity_table(_summary(tmp_path))["source"]
    for m in METHODS:
        assert t[m]["deletionAUC"] == pytest.approx([0.6, 0.0])
        assert t[m]["n"] == 24
        assert t[m]["morf"] == pytest.approx([0.9, 0.5, 0.5])
        assert 1 <= t[m]["meanRank"] <= 4


def test_unit_band_maps_use_one_unit_without_centering(tmp_path):
    p = _summary(tmp_path)
    d = json.loads((p / "stf.json").read_text())
    for u in d:
        d[u].update({"phase1BA": 0.5, "BAtest": 0.8, "phase1AUC": 0.6, "AUCtest": 0.9})
        for cond in d[u]["conditions"]:
            for r in d[u]["conditions"][cond]:
                r["predicted"] = r["label"] if cond == "targetAfter" else 0
    (p / "stf.json").write_text(json.dumps(d))
    c = S.unit_band_maps(("ieee-r0h0",), p)["ieee-r0h0"]
    B = np.array(c["maps"]["targetAfter"])
    assert np.unravel_index(np.argmax(np.abs(B)), B.shape) == (4, 1)
    assert (c["BAbefore"], c["BAafter"], c["n"], c["nADHD"]) == (0.5, 0.8, 12, 8)
    assert c["changed"] == 8
