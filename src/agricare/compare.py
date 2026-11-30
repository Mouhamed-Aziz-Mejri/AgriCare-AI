"""Day 6-7: compare models and pick the best (by test macro-F1)."""
import json
from pathlib import Path

from agricare.config import load_params


def main():
    reports = Path(load_params()["train"]["reports_dir"])
    rows = [json.load(open(p)) for p in sorted(reports.glob("*_metrics.json"))]
    rows.sort(key=lambda r: r["macro_f1"], reverse=True)
    lines = ["| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Params | Train time (min) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['test_accuracy']:.4f} | {r['macro_precision']:.4f} | "
                     f"{r['macro_recall']:.4f} | {r['macro_f1']:.4f} | {r['num_params']:,} | "
                     f"{r['train_time_sec']/60:.1f} |")
    lines.append(f"\n**Selected model: `{rows[0]['model']}`** (highest test macro-F1)")
    (reports / "model_comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
