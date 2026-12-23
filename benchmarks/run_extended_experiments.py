"""Extended Workload & Held-Out Generalization Experiments (RTX 2050, 4 GB VRAM).

Evaluates three distinct generalization regimes without data leakage:
  1. previously_calibrated: baseline architectures at anchor batches [1, 16, 64]
  2. unseen_config_known_arch: baseline architectures at held-out batches [4, 32, 128]
  3. new_architecture_in_family: unseen architectures at [1, 16, 64] predicted zero-shot

Preserves all V1-V4.1 and prior generalized results. Writes to results/extended_workloads/.

Run from project root:
    python benchmarks/run_extended_experiments.py
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.adaptive_executor import AdaptiveExecutor
from engine.generalizing_selector import (
    AnchorPoint,
    ProfileBasedGeneralizingSelector,
    extract_workload_features,
)
from engine.hardware_profile import (
    HardwareFingerprint,
    ensure_output_matches_hardware,
    resolve_profile_dir,
)
from models.variants import ArchitectureVariant, get_extended_variants

DEFAULT_RESULTS_DIR = BASE_DIR / "results" / "extended_workloads"
DEFAULT_GRAPHS_DIR = BASE_DIR / "graphs" / "extended_workloads"

ANCHOR_BATCHES = [1, 16, 64]
UNSEEN_BATCHES = [4, 32, 128]
REPETITION_COUNTS = [1, 10, 100, 1000]
WARMUP_ITERATIONS = 30
TRIALS = 7
SEED = 42


def measure_actual_workload(
    executor: AdaptiveExecutor,
    model: torch.nn.Module,
    x: torch.Tensor,
    n_reps: int,
    device: torch.device,
) -> dict:
    """Measure actual Normal CUDA vs CUDA Graph (with setup) over TRIALS alternating runs."""
    handle = executor._graph_exec.capture(model, x)
    ref = executor._normal.run_once(model, x).clone()
    got = executor._graph_exec.replay_once(handle, x)
    torch.testing.assert_close(ref, got, rtol=1e-4, atol=1e-5)

    normal_walls, normal_events = [], []
    graph_walls, graph_events = [], []
    trial_records: list[dict] = []

    for t in range(1, TRIALS + 1):
        order = "normal->graph" if t % 2 == 1 else "graph->normal"
        jobs = [
            ("normal", lambda: executor._normal.run_n(model, x, n_reps)),
            ("graph", lambda: executor._graph_exec.replay_n(handle, n_reps, x)),
        ]
        if t % 2 == 0:
            jobs.reverse()
        res = {name: executor._normal.measure_fn(fn, device) for name, fn in jobs}
        nw, nc = res["normal"]
        gw_cached, gc_ev = res["graph"]
        gw_e2e = handle.capture_time_ms + gw_cached
        normal_walls.append(nw)
        normal_events.append(nc)
        graph_walls.append(gw_e2e)
        graph_events.append(gc_ev)
        trial_records.append({
            "trial": t,
            "execution_order": order,
            "graph_capture_ms": handle.capture_time_ms,
            "normal_wall_ms": nw,
            "graph_e2e_wall_ms": gw_e2e,
            "graph_cached_wall_ms": gw_cached,
            "normal_cuda_event_ms": nc,
            "graph_cuda_event_ms": gc_ev,
        })

    nw_arr = np.asarray(normal_walls, dtype=float)
    gw_arr = np.asarray(graph_walls, dtype=float)
    nc_arr = np.asarray(normal_events, dtype=float)
    gc_arr = np.asarray(graph_events, dtype=float)
    capture_ms = float(handle.capture_time_ms)

    del handle, ref, got
    return {
        "graph_capture_ms": capture_ms,
        "normal_median_ms": float(np.median(nw_arr)),
        "normal_std_ms": float(np.std(nw_arr, ddof=1)),
        "graph_e2e_median_ms": float(np.median(gw_arr)),
        "graph_e2e_std_ms": float(np.std(gw_arr, ddof=1)),
        "normal_cuda_event_ms": float(np.median(nc_arr)),
        "graph_cuda_event_ms": float(np.median(gc_arr)),
        "trial_records": trial_records,
    }


def evaluate_variant(
    variant: ArchitectureVariant,
    batches: list[int],
    eval_group: str,
    selector: ProfileBasedGeneralizingSelector,
    device: torch.device,
    skipped_rows: list[dict],
    trial_rows: Optional[list[dict]] = None,
    register_anchors: bool = True,
    use_selector_for_calibrated: bool = False,
) -> list[dict]:
    rows: list[dict] = []
    model = variant.model_factory().to(device).eval()
    executor = AdaptiveExecutor(
        model=model,
        input_factory=variant.input_factory,
        device=device,
        warmup_iterations=WARMUP_ITERATIONS,
        calibration_trials=5,
    )

    for batch in batches:
        try:
            x = variant.input_factory(batch, device)
            with torch.inference_mode():
                for _ in range(WARMUP_ITERATIONS):
                    model(x)
            torch.cuda.synchronize(device)
            feats = extract_workload_features(model, x)

            # For previously_calibrated anchors, calibrate once per batch and register anchor
            if eval_group == "previously_calibrated" and register_anchors:
                anchor_dec = executor.select_execution(expected_replays=100, batch_size=batch, sample_input=x)
                selector.register_anchor(
                    variant.family,
                    AnchorPoint(
                        batch_size=batch,
                        l_normal_ms=anchor_dec.profile.normal_cuda_per_replay_ms,
                        l_graph_ms=anchor_dec.profile.graph_replay_per_replay_ms,
                        c_setup_ms=anchor_dec.profile.graph_capture_ms,
                        parameter_count=feats.parameter_count,
                        input_elements=feats.input_elements,
                    ),
                )

            for n in REPETITION_COUNTS:
                is_transfer = False
                if eval_group == "previously_calibrated" and not use_selector_for_calibrated:
                    dec = executor.select_execution(expected_replays=n, batch_size=batch, sample_input=x)
                    sel_strategy = dec.selected_strategy
                    conf = dec.confidence
                    reason = dec.reason
                    pred_n = dec.profile.estimated_normal_total_ms
                    pred_g = dec.profile.estimated_graph_total_ms
                    pred_sp = dec.predicted_speedup
                else:
                    pred = selector.predict_from_anchors(
                        feats,
                        expected_replays=n,
                        is_new_architecture=(eval_group == "new_architecture_in_family"),
                    )
                    sel_strategy = pred.selected_strategy
                    conf = pred.confidence
                    reason = pred.reason
                    pred_n = pred.pred_normal_total_ms
                    pred_g = pred.pred_graph_total_ms
                    pred_sp = pred.pred_speedup
                    is_transfer = bool(pred.is_cross_gpu_transfer)

                actual = measure_actual_workload(executor, model, x, n, device)
                if trial_rows is not None:
                    for tr in actual["trial_records"]:
                        trial_rows.append({
                            "eval_group": eval_group,
                            "family": variant.family,
                            "variant_name": variant.variant_name,
                            "batch_size": batch,
                            "expected_replays": n,
                            **tr,
                        })

                act_faster = "CUDA Graph" if actual["graph_e2e_median_ms"] < actual["normal_median_ms"] else "Normal CUDA"
                act_sp = actual["normal_median_ms"] / actual["graph_e2e_median_ms"]
                correct = bool(sel_strategy == act_faster)
                miss_type = "correct" if correct else ("conservative_miss" if sel_strategy == "Normal CUDA" else "harmful_miss")

                rows.append({
                    "eval_group": eval_group,
                    "family": variant.family,
                    "variant_name": variant.variant_name,
                    "description": variant.description,
                    "parameter_count": feats.parameter_count,
                    "batch_size": batch,
                    "sequence_length": feats.sequence_length,
                    "expected_replays": n,
                    "pred_normal_ms": pred_n,
                    "pred_graph_ms": pred_g,
                    "pred_speedup": pred_sp,
                    "graph_capture_ms": actual["graph_capture_ms"],
                    "actual_normal_ms": actual["normal_median_ms"],
                    "actual_normal_std_ms": actual["normal_std_ms"],
                    "actual_graph_e2e_ms": actual["graph_e2e_median_ms"],
                    "actual_graph_e2e_std_ms": actual["graph_e2e_std_ms"],
                    "actual_normal_cuda_event_ms": actual["normal_cuda_event_ms"],
                    "actual_graph_cuda_event_ms": actual["graph_cuda_event_ms"],
                    "actual_speedup": act_sp,
                    "selected_strategy": sel_strategy,
                    "actual_faster_strategy": act_faster,
                    "decision_correct": correct,
                    "miss_type": miss_type,
                    "confidence": conf,
                    "is_cross_gpu_transfer": is_transfer,
                    "selection_reason": reason,
                })

            del x
            torch.cuda.empty_cache()
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            skipped_rows.append({
                "eval_group": eval_group,
                "variant_name": variant.variant_name,
                "batch_size": batch,
                "reason": f"{type(exc).__name__}: {exc}",
            })
            torch.cuda.empty_cache()

    del model, executor
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def generate_graphs(all_df, graphs_dir: Path = DEFAULT_GRAPHS_DIR, gpu_label: str = "GPU") -> None:
    import matplotlib.pyplot as plt

    graphs_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Generalization accuracy by evaluation group
    grp = all_df.groupby("eval_group", as_index=False)["decision_correct"].mean()
    grp["accuracy_pct"] = grp["decision_correct"] * 100.0
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(grp["eval_group"], grp["accuracy_pct"], color=["#2b5c8f", "#1f9d73", "#d97706"][: len(grp)])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title(f"Extended Workload Generalization Accuracy ({gpu_label})")
    for idx, row in grp.iterrows():
        ax.text(idx, row["accuracy_pct"] + 2, f"{row['accuracy_pct']:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(graphs_dir / "generalization_accuracy_by_group.png", dpi=180)
    plt.close(fig)

    # 2. Speedup across architecture variants at N=1000, B=16
    sub = all_df[(all_df["expected_replays"] == 1000) & (all_df["batch_size"] == 16)]
    if not sub.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(sub["variant_name"], sub["actual_speedup"], color="#1f9d73")
        ax.axvline(1.0, color="gray", linestyle="--")
        ax.set_xlabel("Actual CUDA Graph Speedup (x)")
        ax.set_title(f"Architecture Diversity: Speedup at Batch=16, N=1000 ({gpu_label})")
        fig.tight_layout()
        fig.savefig(graphs_dir / "family_speedup_diversity.png", dpi=180)
        plt.close(fig)


def run_extended_experiments(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    graphs_dir: Path = DEFAULT_GRAPHS_DIR,
    raw_dir: Optional[Path] = None,
    profile_dir: Optional[Path] = None,
    anchor_profile_path: Optional[Path] = None,
    allow_transfer: bool = False,
    allow_overwrite: bool = False,
) -> Path:
    import pandas as pd

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    hw = HardwareFingerprint.from_device(device)
    gpu_name = hw.gpu_name

    results_dir = Path(results_dir)
    graphs_dir = Path(graphs_dir)
    effective_raw_dir = Path(raw_dir) if raw_dir is not None else (results_dir / "raw")

    ensure_output_matches_hardware(results_dir / "extended_config.json", hw, allow_overwrite=allow_overwrite)
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    effective_raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"EXTENDED WORKLOAD GENERALIZATION EXPERIMENTS | GPU: {gpu_name}")
    print("=" * 80)

    if anchor_profile_path is not None:
        selector = ProfileBasedGeneralizingSelector.load_profile(
            anchor_profile_path,
            expected_hardware=hw,
            allow_transfer=allow_transfer,
        )
        register_anchors = False
        use_selector_for_calibrated = True
    else:
        selector = ProfileBasedGeneralizingSelector(min_improvement_pct=5.0, hardware_profile=hw)
        register_anchors = True
        use_selector_for_calibrated = False

    variants = get_extended_variants()
    all_rows: list[dict] = []
    trial_rows: list[dict] = []
    skipped_rows: list[dict] = []

    # Group A: Previously calibrated baseline configs
    for v in [v for v in variants if v.group == "baseline"]:
        print(f"[Group A: Calibrated] {v.variant_name} @ batches {ANCHOR_BATCHES}")
        all_rows.extend(
            evaluate_variant(
                v,
                ANCHOR_BATCHES,
                "previously_calibrated",
                selector,
                device,
                skipped_rows,
                trial_rows=trial_rows,
                register_anchors=register_anchors,
                use_selector_for_calibrated=use_selector_for_calibrated,
            )
        )

    # Save local anchor calibration profile (never overwrite with a transferred profile)
    if profile_dir is not None and register_anchors:
        saved_path = resolve_profile_dir(profile_dir, hw) / "extended_anchors.json"
        selector.save_profile(saved_path, hardware_profile=hw)
        print(f"Saved GPU-specific anchor profile to: {saved_path}")

    # Group B: Unseen batch sizes on known baseline architectures
    for v in [v for v in variants if v.group == "baseline"]:
        print(f"[Group B: Unseen Configs] {v.variant_name} @ batches {UNSEEN_BATCHES}")
        all_rows.extend(
            evaluate_variant(
                v,
                UNSEEN_BATCHES,
                "unseen_config_known_arch",
                selector,
                device,
                skipped_rows,
                trial_rows=trial_rows,
                register_anchors=False,
            )
        )

    # Group C: New architectures within existing families (zero-shot from family baseline anchors)
    for v in [v for v in variants if v.group == "new_architecture"]:
        print(f"[Group C: New Architecture] {v.variant_name} @ batches {ANCHOR_BATCHES}")
        all_rows.extend(
            evaluate_variant(
                v,
                ANCHOR_BATCHES,
                "new_architecture_in_family",
                selector,
                device,
                skipped_rows,
                trial_rows=trial_rows,
                register_anchors=False,
            )
        )

    all_df = pd.DataFrame(all_rows)
    trials_df = pd.DataFrame(trial_rows)
    for fam in ("mlp", "cnn", "transformer"):
        fam_df = all_df[all_df["family"] == fam]
        fam_df.to_csv(results_dir / f"extended_{fam}_results.csv", index=False)
        fam_trials = trials_df[trials_df["family"] == fam] if not trials_df.empty else trials_df
        fam_trials.to_csv(effective_raw_dir / f"extended_{fam}_trials.csv", index=False)

    summary = all_df.groupby(["eval_group", "family"], as_index=False).agg(
        configs=("decision_correct", "count"),
        correct=("decision_correct", "sum"),
        accuracy_pct=("decision_correct", lambda s: float(s.mean() * 100.0)),
        conservative_misses=("miss_type", lambda s: int((s == "conservative_miss").sum())),
        harmful_misses=("miss_type", lambda s: int((s == "harmful_miss").sum())),
        mean_actual_speedup=("actual_speedup", "mean"),
    )
    summary.to_csv(results_dir / "extended_generalization_summary.csv", index=False)
    pd.DataFrame(skipped_rows).to_csv(results_dir / "extended_skipped_configs.csv", index=False)

    generate_graphs(all_df, graphs_dir=graphs_dir, gpu_label=gpu_name)

    meta = {
        "gpu": gpu_name,
        "hardware_profile": hw.to_dict(),
        "python_version": platform.python_version(),
        "pytorch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "anchor_profile_path": str(anchor_profile_path) if anchor_profile_path is not None else None,
        "is_cross_gpu_transfer": bool(selector.is_cross_gpu_transfer),
        "total_configs_evaluated": int(len(all_df)),
        "skipped_configs": int(len(skipped_rows)),
        "total_raw_trials_saved": int(len(trials_df)),
    }
    with open(results_dir / "extended_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)

    print("\nGeneralization Summary:")
    print(summary.to_string(index=False))
    return results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extended workload generalization experiments.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--graphs-dir", type=Path, default=DEFAULT_GRAPHS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--profile-dir", type=Path, default=None, help="Root profiles/ dir to save local anchors.")
    parser.add_argument("--anchor-profile", type=Path, default=None, help="Optional saved anchor JSON to load.")
    parser.add_argument("--allow-transfer", action="store_true", help="Explicitly allow cross-GPU anchor transfer.")
    parser.add_argument("--allow-overwrite", action="store_true", help="Allow overwriting results from another GPU.")
    args = parser.parse_args()
    run_extended_experiments(
        results_dir=args.results_dir,
        graphs_dir=args.graphs_dir,
        raw_dir=args.raw_dir,
        profile_dir=args.profile_dir,
        anchor_profile_path=args.anchor_profile,
        allow_transfer=args.allow_transfer,
        allow_overwrite=args.allow_overwrite,
    )


if __name__ == "__main__":
    main()
