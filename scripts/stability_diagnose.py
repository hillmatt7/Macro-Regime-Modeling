#!/usr/bin/env python3
"""
Diagnostics script for regime stability and flip behavior.
Runs the backend pipeline (without interpretation/forecast) and prints
bootstrap stability stats, convergence rate, and choppiness metrics.
"""

import argparse
import numpy as np

from core import DataIngestionPreprocessing, GMMFittingSelection
from analysis import apply_label_smoothing


def _format_float(value, fmt="{:.4f}"):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return fmt.format(value)


def main():
    parser = argparse.ArgumentParser(description="Regime stability diagnostics")
    parser.add_argument("--window-start", default="2014-01-01")
    parser.add_argument("--window-end", default="2024-01-01")
    parser.add_argument("--k-min", type=int, default=1)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=200)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--use-demo-data", action="store_true")
    parser.add_argument("--pca", action="store_true")
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--pca-max-components", type=int, default=0)
    parser.add_argument(
        "--smoothing",
        choices=["None", "Minimum duration", "Sticky Viterbi"],
        default="None"
    )
    parser.add_argument("--min-duration", type=int, default=5)
    parser.add_argument("--sticky-strength", type=float, default=0.90)
    args = parser.parse_args()

    data_processor = DataIngestionPreprocessing()
    raw_data, processed_tensor = data_processor.ingest_and_preprocess(
        args.window_start,
        args.window_end,
        use_demo_data=args.use_demo_data
    )

    gmm_selector = GMMFittingSelection(
        k_min=args.k_min,
        k_max=args.k_max,
        random_seed=args.random_seed
    )
    gmm_selector.bootstrap_samples = args.bootstrap_samples
    gmm_selector.use_pca = args.pca
    gmm_selector.pca_variance_threshold = args.pca_variance
    gmm_selector.pca_max_components = None if args.pca_max_components == 0 else args.pca_max_components

    k_star, selection_metadata, candidates, posterior_probs = gmm_selector.fit_and_select(
        processed_tensor,
        args.window_end
    )

    labels = candidates[k_star].labels
    diagnostics = gmm_selector._compute_regime_diagnostics(labels, posterior_probs)

    print("\n=== Bootstrap Stability ===")
    print(f"k*: {k_star}")
    print(f"mean ARI: {_format_float(selection_metadata.get('bootstrap_mean_ari'))}")
    print(f"median ARI: {_format_float(selection_metadata.get('bootstrap_median_ari'))}")
    print(f"std ARI: {_format_float(selection_metadata.get('bootstrap_std_ari'))}")
    print(f"convergence rate: {_format_float(selection_metadata.get('bootstrap_convergence_rate'), '{:.1%}')}")
    print(f"n valid: {selection_metadata.get('bootstrap_n_valid', 0)}")

    print("\n=== Regime Diagnostics (raw) ===")
    print(f"flip rate: {_format_float(diagnostics.get('flip_rate'))}")
    print(f"median run length: {_format_float(diagnostics.get('median_run_length'), '{:.2f}')}")
    print(f"min regime share: {_format_float(diagnostics.get('min_regime_share'))}")
    print(f"confidence p10: {_format_float(diagnostics.get('confidence_p10'))}")
    print(f"confidence p50: {_format_float(diagnostics.get('confidence_p50'))}")
    print(f"confidence p90: {_format_float(diagnostics.get('confidence_p90'))}")

    if args.smoothing != "None":
        smoothed_labels, smoothing_metadata = apply_label_smoothing(
            labels,
            posterior_probs,
            args.smoothing,
            min_duration=args.min_duration,
            sticky_strength=args.sticky_strength
        )
        smoothed_diag = gmm_selector._compute_regime_diagnostics(
            smoothed_labels, posterior_probs
        )

        print("\n=== Regime Diagnostics (smoothed) ===")
        print(f"method: {smoothing_metadata.get('method')}")
        print(f"flip rate: {_format_float(smoothed_diag.get('flip_rate'))}")
        print(f"median run length: {_format_float(smoothed_diag.get('median_run_length'), '{:.2f}')}")
        print(f"min regime share: {_format_float(smoothed_diag.get('min_regime_share'))}")
        print(f"confidence p10: {_format_float(smoothed_diag.get('confidence_p10'))}")
        print(f"confidence p50: {_format_float(smoothed_diag.get('confidence_p50'))}")
        print(f"confidence p90: {_format_float(smoothed_diag.get('confidence_p90'))}")


if __name__ == "__main__":
    main()
