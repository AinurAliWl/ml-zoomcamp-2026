"""Compute homework answers from the two completed history files."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from reference_train import HairModel, seed_everything

ROOT = Path(__file__).resolve().parent

def calculate(root: Path = ROOT) -> dict:
    baseline = json.loads((root / "history_baseline.json").read_text(encoding="utf-8"))
    augmented = json.loads((root / "history_augmented.json").read_text(encoding="utf-8"))
    keys = {"train_loss", "train_accuracy", "evaluation_loss", "evaluation_accuracy"}
    for history in (baseline, augmented):
        if set(history) != keys or any(len(values) != 10 for values in history.values()):
            raise ValueError("Each history must contain all four series with exactly ten values.")
        if not all(np.isfinite(values).all() for values in history.values()):
            raise ValueError("History contains a non-finite value.")
    seed_everything()
    raw = {
        "q1_loss": "nn.BCEWithLogitsLoss()",
        "q2_parameters": sum(p.numel() for p in HairModel().parameters() if p.requires_grad),
        "q3_baseline_median_train_accuracy": float(np.median(baseline["train_accuracy"])),
        "q4_baseline_train_loss_population_std": float(np.std(baseline["train_loss"], ddof=0)),
        "q5_augmented_mean_evaluation_loss": float(np.mean(augmented["evaluation_loss"])),
        "q6_augmented_last_five_evaluation_accuracy": float(np.mean(augmented["evaluation_accuracy"][-5:])),
    }
    (root / "answers.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return raw

if __name__ == "__main__":
    answers = calculate()
    fields = list(answers.items())
    print("Q1:", fields[0][1])
    print("Q2:", fields[1][1])
    for i, precision in [(2, 2), (3, 3), (4, 3), (5, 2)]:
        print(f"Q{i+1}: {fields[i][1]:.{precision}f}")

