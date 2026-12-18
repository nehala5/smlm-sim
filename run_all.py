"""Regenerate every figure and CSV in the SMLM project from one command."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate all SMLM figures and CSVs.")
    parser.add_argument("--skip-ml", action="store_true", help="Skip Stage 5 PyTorch CNN benchmark.")
    args = parser.parse_args()

    from scripts.stage1_figure import main as run_stage1
    from scripts.stage2_figure import main as run_stage2
    from experiments.exp1_precision_vs_photons import run_experiment as run_exp1
    from experiments.exp2_resolvability import run_experiment as run_exp2
    from experiments.exp3_density_study import run_experiment as run_exp3
    from experiments.exp4_frc import run_experiment as run_exp4
    from experiments.exp5_drift_correction import run_experiment as run_exp5

    print("=== [1/7] Stage 1 Simulator Figure ===")
    run_stage1()
    print("\n=== [2/7] Stage 2 Reconstruction Figure ===")
    run_stage2()
    print("\n=== [3/7] Exp 1: Precision vs Photons ===")
    run_exp1()
    print("\n=== [4/7] Exp 2: Parallel-Line Resolvability ===")
    run_exp2()
    print("\n=== [5/7] Exp 3: Emitter Density Sweep ===")
    run_exp3()
    print("\n=== [6/7] Exp 4: Fourier Ring Correlation ===")
    run_exp4()
    print("\n=== [7/7] Stage 4: Drift Correction (RCC) ===")
    run_exp5()

    if not args.skip_ml:
        print("\n=== [Optional] Stage 5: PyTorch CNN vs MLE ===")
        from experiments.exp6_cnn_vs_mle import run_experiment as run_exp6

        run_exp6()

    print("\nAll figures and CSVs regenerated in figures/.")


if __name__ == "__main__":
    main()
