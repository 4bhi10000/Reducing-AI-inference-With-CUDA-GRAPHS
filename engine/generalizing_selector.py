"""Profile-based generalizing adaptive selector for unseen configurations and architectures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from engine.hardware_profile import HardwareFingerprint, resolve_profile_dir
from models.base import count_parameters, infer_model_type, infer_sequence_length


@dataclass(frozen=True)
class WorkloadFeatures:
    model_family: str
    parameter_count: int
    module_count: int
    batch_size: int
    input_elements: int
    sequence_length: Optional[int]


@dataclass(frozen=True)
class AnchorPoint:
    batch_size: int
    l_normal_ms: float
    l_graph_ms: float
    c_setup_ms: float
    parameter_count: int
    input_elements: int


@dataclass(frozen=True)
class GeneralizingPrediction:
    selected_strategy: str
    confidence: str
    reason: str
    pred_normal_total_ms: float
    pred_graph_total_ms: float
    pred_speedup: float
    extrapolated: bool
    is_cross_gpu_transfer: bool = False


def extract_workload_features(model: nn.Module, sample_input: torch.Tensor) -> WorkloadFeatures:
    dims = tuple(int(d) for d in sample_input.shape)
    batch_size = dims[0] if len(dims) >= 1 else 1
    elements = int(sample_input.numel())
    module_count = sum(1 for _ in model.modules())
    return WorkloadFeatures(
        model_family=infer_model_type(model),
        parameter_count=count_parameters(model),
        module_count=module_count,
        batch_size=batch_size,
        input_elements=elements,
        sequence_length=infer_sequence_length(model, sample_input),
    )


class ProfileBasedGeneralizingSelector:
    """Predicts execution strategy for unseen batch sizes and new architectures
    from held-out family anchor calibrations without measuring the target config.
    """

    def __init__(
        self,
        min_improvement_pct: float = 5.0,
        hardware_profile: Optional[HardwareFingerprint] = None,
    ) -> None:
        self.min_improvement_pct = float(min_improvement_pct)
        self.hardware_profile: Optional[HardwareFingerprint] = hardware_profile
        self.source_hardware_profile: Optional[HardwareFingerprint] = hardware_profile
        self.target_hardware_profile: Optional[HardwareFingerprint] = hardware_profile
        self.is_cross_gpu_transfer: bool = False
        self._family_anchors: dict[str, list[AnchorPoint]] = {}

    def register_anchor(self, family: str, anchor: AnchorPoint) -> None:
        self._family_anchors.setdefault(family, []).append(anchor)
        self._family_anchors[family].sort(key=lambda a: a.batch_size)

    def save_profile(
        self,
        path: str | Path,
        hardware_profile: Optional[HardwareFingerprint] = None,
    ) -> Path:
        """Persist calibrated anchor data tagged with an explicit HardwareFingerprint."""
        hw = hardware_profile if hardware_profile is not None else self.hardware_profile
        if hw is None:
            raise ValueError("Saving a calibration profile requires an explicit HardwareFingerprint.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "min_improvement_pct": self.min_improvement_pct,
            "hardware_profile": hw.to_dict(),
            "anchors": {
                family: [asdict(a) for a in anchors]
                for family, anchors in sorted(self._family_anchors.items())
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)
        return out_path

    @classmethod
    def load_profile(
        cls,
        path: str | Path,
        expected_hardware: Optional[HardwareFingerprint] = None,
        allow_transfer: bool = False,
    ) -> "ProfileBasedGeneralizingSelector":
        """Load a saved calibration profile with strict hardware isolation.

        - Raises FileNotFoundError if `path` is missing (never falls back to another GPU).
        - Raises ValueError on hardware mismatch unless `allow_transfer=True` is explicitly set.
        """
        profile_path = Path(path)
        if not profile_path.exists():
            raise FileNotFoundError(
                f"Missing calibration profile: {profile_path}. "
                "Refusing to silently fall back to another GPU's calibration data."
            )

        with open(profile_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if "hardware_profile" not in payload or not isinstance(payload["hardware_profile"], dict):
            raise ValueError(f"Profile {profile_path} is missing required 'hardware_profile' metadata.")

        stored_hw = HardwareFingerprint.from_dict(payload["hardware_profile"])
        is_transfer = False
        if expected_hardware is not None:
            mismatches = stored_hw.mismatch_reasons(expected_hardware)
            if mismatches:
                if not allow_transfer:
                    raise ValueError(
                        f"Hardware profile mismatch for {profile_path}: profile belongs to "
                        f"'{stored_hw.gpu_name}', expected '{expected_hardware.gpu_name}' "
                        f"(differences: {', '.join(mismatches)}). "
                        "Pass allow_transfer=True only for explicit cross-GPU transfer evaluation."
                    )
                is_transfer = True

        sel = cls(
            min_improvement_pct=float(payload.get("min_improvement_pct", 5.0)),
            hardware_profile=stored_hw,
        )
        sel.source_hardware_profile = stored_hw
        sel.target_hardware_profile = expected_hardware if expected_hardware is not None else stored_hw
        sel.is_cross_gpu_transfer = is_transfer

        anchors_map = payload.get("anchors", {})
        for family, items in anchors_map.items():
            for item in items:
                sel.register_anchor(
                    family,
                    AnchorPoint(
                        batch_size=int(item["batch_size"]),
                        l_normal_ms=float(item["l_normal_ms"]),
                        l_graph_ms=float(item["l_graph_ms"]),
                        c_setup_ms=float(item["c_setup_ms"]),
                        parameter_count=int(item["parameter_count"]),
                        input_elements=int(item["input_elements"]),
                    ),
                )
        return sel

    @classmethod
    def load_profile_for_hardware(
        cls,
        profiles_root: str | Path,
        filename: str,
        expected_hardware: HardwareFingerprint,
    ) -> "ProfileBasedGeneralizingSelector":
        """Load `profiles/<expected_hardware.slug>/<filename>` strictly with no cross-GPU fallback."""
        path = resolve_profile_dir(profiles_root, expected_hardware) / filename
        return cls.load_profile(path, expected_hardware=expected_hardware, allow_transfer=False)

    def predict_from_anchors(
        self,
        features: WorkloadFeatures,
        expected_replays: int,
        is_new_architecture: bool = False,
    ) -> GeneralizingPrediction:
        anchors = self._family_anchors.get(features.model_family, [])
        if not anchors:
            return GeneralizingPrediction(
                selected_strategy="Normal CUDA",
                confidence="uncertain_no_anchors",
                reason="Insufficient calibration data: no anchors registered for family; using Normal CUDA.",
                pred_normal_total_ms=0.0,
                pred_graph_total_ms=float("inf"),
                pred_speedup=1.0,
                extrapolated=True,
                is_cross_gpu_transfer=self.is_cross_gpu_transfer,
            )

        batches = np.array([a.batch_size for a in anchors], dtype=float)
        normals = np.array([a.l_normal_ms for a in anchors], dtype=float)
        graphs = np.array([a.l_graph_ms for a in anchors], dtype=float)
        setups = np.array([a.c_setup_ms for a in anchors], dtype=float)

        b = float(features.batch_size)
        extrapolated = bool(b < float(batches.min()) or b > float(batches.max()))

        if len(anchors) == 1:
            l_norm = float(normals[0])
            l_gr = float(graphs[0])
            c_setup = float(setups[0])
            extrapolated = True
        elif b <= batches.min() or b >= batches.max():
            # Piecewise linear interpolation inside range; clamped/linear slope outside
            slope_n, int_n = np.polyfit(batches, normals, 1)
            slope_g, int_g = np.polyfit(batches, graphs, 1)
            l_norm = max(float(normals.min()) * 0.5, float(slope_n * b + int_n))
            l_gr = max(float(graphs.min()) * 0.5, float(slope_g * b + int_g))
            c_setup = float(np.median(setups))
        else:
            l_norm = float(np.interp(b, batches, normals))
            l_gr = float(np.interp(b, batches, graphs))
            c_setup = float(np.interp(b, batches, setups))

        # Scale compute-sensitive replay cost if new architecture has larger params/elements
        if is_new_architecture:
            base_params = float(anchors[0].parameter_count)
            base_elems = float(anchors[0].input_elements) / max(1, anchors[0].batch_size)
            cur_elems = float(features.input_elements) / max(1, features.batch_size)
            scale = max(0.5, 0.5 * (features.parameter_count / max(1.0, base_params)) + 0.5 * (cur_elems / max(1.0, base_elems)))
            # Host launch overhead is invariant; scale only the compute-proportional portion
            launch_saving = max(0.0, float(normals[0] - graphs[0]))
            l_gr = l_gr * scale
            l_norm = max(l_gr + launch_saving, l_norm * scale)

        pred_n = expected_replays * l_norm
        pred_g = c_setup + expected_replays * l_gr
        speedup = (pred_n / pred_g) if pred_g > 0 else 1.0
        imp_pct = ((pred_n - pred_g) / pred_n * 100.0) if pred_n > 0 else 0.0

        transfer_prefix = ""
        if self.is_cross_gpu_transfer and self.source_hardware_profile and self.target_hardware_profile:
            transfer_prefix = (
                f"[CROSS-GPU TRANSFER: {self.source_hardware_profile.gpu_name} "
                f"-> {self.target_hardware_profile.gpu_name}] "
            )

        if pred_g >= pred_n:
            conf = "uncertain_extrapolated" if (extrapolated or is_new_architecture) else "confident_normal"
            return GeneralizingPrediction(
                "Normal CUDA", conf,
                f"{transfer_prefix}Predicted Normal CUDA faster ({pred_n:.2f} ms vs {pred_g:.2f} ms).",
                pred_n, pred_g, speedup, extrapolated,
                is_cross_gpu_transfer=self.is_cross_gpu_transfer,
            )
        if imp_pct < self.min_improvement_pct:
            return GeneralizingPrediction(
                "Normal CUDA", "uncertain_below_threshold",
                f"{transfer_prefix}Predicted improvement ({imp_pct:.2f}%) < {self.min_improvement_pct:.1f}% threshold.",
                pred_n, pred_g, speedup, extrapolated,
                is_cross_gpu_transfer=self.is_cross_gpu_transfer,
            )

        conf = "uncertain_unseen_arch" if is_new_architecture else ("uncertain_extrapolated" if extrapolated else "confident_graph")
        return GeneralizingPrediction(
            "CUDA Graph", conf,
            f"{transfer_prefix}Profile-based prediction: CUDA Graph {speedup:.2f}x ({imp_pct:.1f}% reduction).",
            pred_n, pred_g, speedup, extrapolated,
            is_cross_gpu_transfer=self.is_cross_gpu_transfer,
        )
