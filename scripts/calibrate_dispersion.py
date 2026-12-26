"""Monte-Carlo calibration for VERITY_DASHBOARD_MIN_DISPERSION.

Simulates, with a fixed seed, for dimensions with 3, 6, and 12 segments of
unequal sizes:
  1. Uniform proportional change with multiplicative noise (tests false-driver rate).
  2. One planted outlier segment of varying magnitude (tests false-broad-based rate).

Reports rates across thresholds 0.10..0.40 and prints a Markdown table.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from verity.analytics.drivers import driver_dispersion

SEGMENT_COUNTS = (3, 6, 12)
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def _unequal_sizes(rng: random.Random, k: int) -> list[float]:
    # Log-uniform segment sizes spanning ~1x to ~20x (realistic unequal mix).
    raw = [10.0 ** rng.uniform(2.0, 3.3) for _ in range(k)]
    return raw


def _simulate_uniform(
    rng: random.Random,
    k: int,
    *,
    base_pct: float = -0.35,
    noise_sd: float = 0.04,
) -> float:
    prevs = _unequal_sizes(rng, k)
    contribs: list[dict[str, float]] = []
    for p in prevs:
        pct = base_pct + rng.gauss(0.0, noise_sd)
        pct = max(-0.99, pct)
        cur = p * (1.0 + pct)
        contribs.append({"previous": p, "current": cur, "change": cur - p})
    return float(driver_dispersion(contribs)["dispersion"])


def _simulate_outlier(
    rng: random.Random,
    k: int,
    *,
    base_pct: float = 0.05,
    noise_sd: float = 0.02,
) -> float:
    prevs = _unequal_sizes(rng, k)
    # Plant the outlier on a mid-to-large segment with a distinct shock magnitude.
    order = sorted(range(k), key=lambda i: prevs[i], reverse=True)
    outlier_idx = rng.choice(order[: max(1, (k + 1) // 2)])
    shock = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.80)
    contribs: list[dict[str, float]] = []
    for i, p in enumerate(prevs):
        pct = base_pct + rng.gauss(0.0, noise_sd)
        if i == outlier_idx:
            pct += shock
        pct = max(-0.99, pct)
        cur = p * (1.0 + pct)
        contribs.append({"previous": p, "current": cur, "change": cur - p})
    return float(driver_dispersion(contribs)["dispersion"])


def run_calibration(
    *,
    seed: int = 42,
    trials_per_k: int = 400,
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict[str, Any]:
    """Run deterministic simulation and return per-threshold error rates."""
    rng = random.Random(seed)
    uniform_scores: list[float] = []
    outlier_scores: list[float] = []
    per_k: dict[int, dict[str, list[float]]] = {}

    for k in SEGMENT_COUNTS:
        u_scores = [_simulate_uniform(rng, k) for _ in range(trials_per_k)]
        o_scores = [_simulate_outlier(rng, k) for _ in range(trials_per_k)]
        per_k[k] = {"uniform": u_scores, "outlier": o_scores}
        uniform_scores.extend(u_scores)
        outlier_scores.extend(o_scores)

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        false_driver = sum(1 for s in uniform_scores if s >= thr) / len(uniform_scores)
        false_broad = sum(1 for s in outlier_scores if s < thr) / len(outlier_scores)
        by_k = {
            str(k): {
                "false_driver_rate": round(
                    sum(1 for s in per_k[k]["uniform"] if s >= thr) / len(per_k[k]["uniform"]),
                    4,
                ),
                "false_broad_based_rate": round(
                    sum(1 for s in per_k[k]["outlier"] if s < thr) / len(per_k[k]["outlier"]),
                    4,
                ),
            }
            for k in SEGMENT_COUNTS
        }
        rows.append(
            {
                "threshold": thr,
                "false_driver_rate": round(false_driver, 4),
                "false_broad_based_rate": round(false_broad, 4),
                "by_k": by_k,
            }
        )
    return {
        "seed": seed,
        "trials_per_k": trials_per_k,
        "segment_counts": list(SEGMENT_COUNTS),
        "rows": rows,
    }


def format_markdown(result: dict[str, Any]) -> str:
    lines = [
        "| Threshold | False-driver rate | False-broad-based rate | k=3 (FD/FB) | k=6 (FD/FB) | k=12 (FD/FB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["rows"]:
        thr = row["threshold"]
        mark = " **← default**" if abs(thr - 0.25) < 1e-9 else ""
        k3 = row["by_k"]["3"]
        k6 = row["by_k"]["6"]
        k12 = row["by_k"]["12"]
        lines.append(
            f"| {thr:.2f}{mark} | {row['false_driver_rate']*100:.1f}% | "
            f"{row['false_broad_based_rate']*100:.1f}% | "
            f"{k3['false_driver_rate']*100:.1f}%/{k3['false_broad_based_rate']*100:.1f}% | "
            f"{k6['false_driver_rate']*100:.1f}%/{k6['false_broad_based_rate']*100:.1f}% | "
            f"{k12['false_driver_rate']*100:.1f}%/{k12['false_broad_based_rate']*100:.1f}% |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials-per-k", type=int, default=400)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run_calibration(seed=args.seed, trials_per_k=args.trials_per_k)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
