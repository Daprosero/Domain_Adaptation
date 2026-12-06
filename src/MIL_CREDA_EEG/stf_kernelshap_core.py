"""STF-KernelSHAP core, copied without TensorFlow from the author's STF-KernelSHAP repository.

Source: https://github.com/Daprosero/STF-KernelSHAP, commit 1c5f0d0 (2026-07-02),
`src/stf_kernelshap/xai/kernelshap.py` lines 90-536: `SegmentFFTConfig`, `SegmentFFTTransform`,
`STFCell`, `STFCellPartition` and `STFKernelSHAPExplainer`, unchanged. The Keras wrappers of that file
(`stf_kernelshap_all_xtest`, the logits helpers) are left out: the explainer needs only a
`model_predict_fn`, and `stf_attribution` supplies one for MIL-CREDA's bags.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import shap

try:
    from shap.explainers._kernel import KernelExplainer as OriginalKernelExplainer
except Exception:
    OriginalKernelExplainer = shap.KernelExplainer


@dataclass
class SegmentFFTConfig:
    fs: float = 128.0
    time_segments_sec: List[Tuple[float, float]] = field(default_factory=list)
    freq_bands_hz: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0),
            (30.0, 40.0),
        ]
    )
    nfft: int = 64


class SegmentFFTTransform:

    def __init__(self, config: SegmentFFTConfig):
        self.config = config

        self.last_freqs_ = np.fft.rfftfreq(
            self.config.nfft,
            d=1.0 / self.config.fs,
        )

        self.last_segment_indices_ = None
        self.last_original_length_ = None

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)

        if x.ndim != 2:
            raise ValueError(f"x debe ser [C, T], recibido {x.shape}")

        C, T = x.shape
        self.last_original_length_ = T

        duration_sec = T / self.config.fs
        t = np.arange(T) / self.config.fs

        segment_info = self._build_time_segment_indices(
            t=t,
            duration_sec=duration_sec,
        )

        self.last_segment_indices_ = segment_info

        S = len(segment_info)
        K = len(self.last_freqs_)

        out = np.zeros((C, S, K), dtype=np.complex128)

        for s, seg in enumerate(segment_info):
            idx = seg["sample_indices"]
            x_seg = x[:, idx]

            X_seg = np.fft.rfft(
                x_seg,
                n=self.config.nfft,
                axis=1,
            )

            out[:, s, :] = X_seg

        return out

    def inverse(
        self,
        x_tf,
        original_length: Optional[int] = None,
    ):
        x_tf = np.asarray(x_tf)

        if x_tf.ndim != 3:
            raise ValueError(f"x_tf debe ser [C, S, K], recibido {x_tf.shape}")

        if self.last_segment_indices_ is None:
            raise RuntimeError("Primero debes ejecutar forward(...).")

        C, S, K = x_tf.shape

        if K != len(self.last_freqs_):
            raise ValueError(
                f"K={K} no coincide con el eje frecuencial esperado "
                f"K={len(self.last_freqs_)}."
            )

        if S != len(self.last_segment_indices_):
            raise ValueError(
                f"S={S} no coincide con los segmentos esperados "
                f"S={len(self.last_segment_indices_)}."
            )

        T = original_length if original_length is not None else self.last_original_length_

        if T is None:
            raise RuntimeError("No se conoce original_length.")

        rec = np.zeros((C, T), dtype=np.float32)

        for s, seg in enumerate(self.last_segment_indices_):
            idx = seg["sample_indices"]
            L = len(idx)

            x_seg_rec = np.fft.irfft(
                x_tf[:, s, :],
                n=self.config.nfft,
                axis=1,
            )[:, :L]

            rec[:, idx] = np.real(x_seg_rec).astype(np.float32)

        return rec

    def _build_time_segment_indices(self, t, duration_sec):
        segment_info = []

        for seg_id, (t_start, t_end) in enumerate(
            self.config.time_segments_sec
        ):
            if t_start >= t_end:
                raise ValueError(
                    f"Segmento temporal inválido: ({t_start}, {t_end})"
                )

            if t_start >= duration_sec:
                continue

            t_end_eff = min(t_end, duration_sec)

            if t_start >= t_end_eff:
                continue

            idx = np.where((t >= t_start) & (t < t_end_eff))[0]

            if len(idx) == 0:
                continue

            segment_info.append(
                {
                    "segment_id": len(segment_info),
                    "t_start_sec": float(t_start),
                    "t_end_sec": float(t_end_eff),
                    "sample_start": int(idx[0]),
                    "sample_end": int(idx[-1] + 1),
                    "sample_indices": idx.copy(),
                    "num_samples": int(len(idx)),
                }
            )

        if len(segment_info) == 0:
            raise ValueError(
                "Ningún segmento temporal contiene muestras válidas."
            )

        return segment_info

    def get_frequency_axis_hz(self):
        return self.last_freqs_

    def get_time_segments_info(self):
        if self.last_segment_indices_ is None:
            raise RuntimeError("Primero ejecuta forward(...).")
        return self.last_segment_indices_

@dataclass
class STFCell:
    cell_id: int
    time_label: str
    freq_label: str
    segment_idx: int
    freq_idx_start: int
    freq_idx_end: int


class STFCellPartition:

    def __init__(
        self,
        time_intervals_sec,
        freq_bands_hz,
        time_labels=None,
        freq_labels=None,
    ):
        self.time_intervals_sec = time_intervals_sec
        self.freq_bands_hz = freq_bands_hz
        self.time_labels = time_labels
        self.freq_labels = freq_labels
        self.cells_ = None

    def build_cells(
        self,
        segment_info,
        freqs_hz,
    ):
        if self.time_labels is None:
            self.time_labels = [
                f"T{i}" for i in range(len(self.time_intervals_sec))
            ]

        if self.freq_labels is None:
            self.freq_labels = [
                f"F{i}" for i in range(len(self.freq_bands_hz))
            ]

        if len(self.time_labels) != len(self.time_intervals_sec):
            raise ValueError(
                "time_labels y time_intervals_sec deben tener la misma longitud."
            )

        if len(self.freq_labels) != len(self.freq_bands_hz):
            raise ValueError(
                "freq_labels y freq_bands_hz deben tener la misma longitud."
            )

        cells = []
        cell_id = 0

        for seg in segment_info:
            t0 = float(seg["t_start_sec"])
            t1 = float(seg["t_end_sec"])
            segment_idx = int(seg["segment_id"])

            try:
                time_idx = self.time_intervals_sec.index((t0, t1))
            except ValueError:
                time_idx = segment_idx

            for j, (f0, f1) in enumerate(self.freq_bands_hz):
                if f0 >= f1:
                    raise ValueError(f"Banda inválida: ({f0}, {f1})")

                fidx = np.where((freqs_hz >= f0) & (freqs_hz <= f1))[0]

                if len(fidx) == 0:
                    continue

                cells.append(
                    STFCell(
                        cell_id=cell_id,
                        time_label=self.time_labels[time_idx],
                        freq_label=self.freq_labels[j],
                        segment_idx=segment_idx,
                        freq_idx_start=int(fidx[0]),
                        freq_idx_end=int(fidx[-1] + 1),
                    )
                )

                cell_id += 1

        if len(cells) == 0:
            raise ValueError(
                "No se construyó ninguna celda STF válida."
            )

        self.cells_ = cells

        return cells

    @property
    def cells(self):
        if self.cells_ is None:
            raise RuntimeError("Primero debes llamar build_cells(...).")
        return self.cells_

class STFKernelSHAPExplainer(OriginalKernelExplainer):

    def __init__(
        self,
        model_predict_fn: Callable[[np.ndarray], np.ndarray],
        x_n,
        transform,
        partition,
        baseline_tf=None,
        link="identity",
        feature_name_prefix="stf",
    ):
        x_n = np.asarray(x_n, dtype=np.float32)

        if x_n.ndim != 2:
            raise ValueError(f"x_n debe ser [C, T], recibido {x_n.shape}")

        self.model_predict_fn = model_predict_fn
        self.x_n = x_n
        self.transform = transform
        self.partition = partition

        self.x_tf = self.transform.forward(self.x_n)

        self.C, self.S, self.K = self.x_tf.shape
        self.T = self.x_n.shape[1]

        self.partition.build_cells(
            segment_info=self.transform.get_time_segments_info(),
            freqs_hz=self.transform.get_frequency_axis_hz(),
        )

        self.Q = len(self.partition.cells)
        self.M_tilde = self.C * self.Q

        if baseline_tf is None:
            self.baseline_tf = np.zeros_like(self.x_tf)
        else:
            baseline_tf = np.asarray(baseline_tf)

            if baseline_tf.shape != self.x_tf.shape:
                raise ValueError(
                    f"baseline_tf debe tener forma {self.x_tf.shape}, "
                    f"recibido {baseline_tf.shape}."
                )

            self.baseline_tf = baseline_tf

        self.background_z = np.zeros((1, self.M_tilde), dtype=float)

        self.feature_names = [
            f"{feature_name_prefix}_{c}_{q}"
            for c in range(self.C)
            for q in range(self.Q)
        ]

        super().__init__(
            model=self._coalition_model,
            data=self.background_z,
            feature_names=self.feature_names,
            link=link,
        )

    def _h_q(self, z_tilde):
        z_tilde = np.asarray(z_tilde, dtype=float)

        if z_tilde.ndim != 1 or z_tilde.size != self.M_tilde:
            raise ValueError(
                f"z_tilde debe tener tamaño {self.M_tilde}, "
                f"recibido {z_tilde.shape}."
            )

        return z_tilde.reshape(self.C, self.Q)

    def _h_tf(self, z_cq):
        mask_tf = np.zeros((self.C, self.S, self.K), dtype=float)

        for q, cell in enumerate(self.partition.cells):
            mask_tf[
                :,
                cell.segment_idx,
                cell.freq_idx_start:cell.freq_idx_end,
            ] = z_cq[:, q][:, None]

        return mask_tf

    def coalition_to_signal(self, z_tilde):
        z_cq = self._h_q(z_tilde)
        mask_tf = self._h_tf(z_cq)

        x_tf_masked = (
            mask_tf * self.x_tf
            + (1.0 - mask_tf) * self.baseline_tf
        )

        x_rec = self.transform.inverse(
            x_tf_masked,
            original_length=self.T,
        )

        return x_rec.astype(np.float32)

    def _coalition_model(self, z_batch):
        z_batch = np.asarray(z_batch, dtype=float)

        if z_batch.ndim == 1:
            z_batch = z_batch[None, :]

        x_batch = np.stack(
            [
                self.coalition_to_signal(z_batch[i])
                for i in range(z_batch.shape[0])
            ],
            axis=0,
        )
        #self.z_bath1=z_batch

        scores = self.model_predict_fn(x_batch)
        scores = np.asarray(scores, dtype=float)

        if scores.ndim == 1:
            scores = scores[:, None]

        if scores.ndim != 2:
            raise ValueError(
                f"El modelo debe devolver [N, num_outputs], recibido {scores.shape}"
            )

        return scores

    def explain_stf(
        self,
        nsamples="auto",
        l1_reg="num_features(10)",
        silent=True,
    ):
        x_full = np.ones((1, self.M_tilde), dtype=float)

        shap_values = self.shap_values(
            x_full,
            nsamples=nsamples,
            l1_reg=l1_reg,
            silent=silent,
        )

        if isinstance(shap_values, list):
            phi = np.stack(
                [sv[0] for sv in shap_values],
                axis=0,
            )

        else:
            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                phi = np.transpose(shap_values[0], (1, 0))

            elif shap_values.ndim == 2:
                phi = shap_values[0][None, :]

            else:
                raise ValueError(
                    f"Formato inesperado de shap_values: {shap_values.shape}"
                )

        attribution_cq = phi.reshape(phi.shape[0], self.C, self.Q)

        attribution_tf = np.zeros(
            (phi.shape[0], self.C, self.S, self.K),
            dtype=np.float32,
        )

        for c_out in range(phi.shape[0]):
            for q, cell in enumerate(self.partition.cells):
                attribution_tf[
                    c_out,
                    :,
                    cell.segment_idx,
                    cell.freq_idx_start:cell.freq_idx_end,
                ] = attribution_cq[c_out, :, q][:, None]

        return attribution_tf.astype(np.float32)
