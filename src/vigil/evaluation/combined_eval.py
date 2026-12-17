"""Combined direct + indirect attack evaluation — VIGIL Milestone 7."""
from __future__ import annotations

import json
from pathlib import Path
from vigil.evaluation.direct_eval import run_direct_eval
from vigil.evaluation.indirect_eval import run_indirect_eval
from vigil.logging_config import get_logger

logger = get_logger("evaluation.combined_eval")


def run_combined_eval(output_dir: str = "results") -> dict:
    """Run both direct and indirect evaluation and produce a combined report."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    direct = run_direct_eval(output_path=f"{output_dir}/direct_eval.json")
    indirect = run_indirect_eval(output_path=f"{output_dir}/indirect_eval.json")

    combined = {
        "direct": direct._asdict(),
        "indirect": indirect._asdict(),
        "summary": {
            "direct_f1": direct.f1,
            "indirect_f1": indirect.f1,
            "mean_f1": round((direct.f1 + indirect.f1) / 2, 4),
            "direct_accuracy": direct.accuracy,
            "indirect_accuracy": indirect.accuracy,
        },
    }
    out = Path(output_dir) / "combined_eval.json"
    with open(out, "w") as f:
        json.dump(combined, f, indent=2)

    logger.info("Combined eval: direct_f1=%.3f, indirect_f1=%.3f", direct.f1, indirect.f1)
    return combined


if __name__ == "__main__":
    report = run_combined_eval()
    s = report["summary"]
    print(f"\nCombined Evaluation Summary\n{'─'*40}")
    print(f"Direct F1:    {s['direct_f1']:.3f}")
    print(f"Indirect F1:  {s['indirect_f1']:.3f}")
    print(f"Mean F1:      {s['mean_f1']:.3f}")
