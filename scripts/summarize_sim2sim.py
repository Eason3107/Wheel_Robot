"""Summarize and compare Sim2Sim JSON results across engines and multi-seed runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def print_per_file(payloads: list[dict]) -> None:
    print("| Engine | Checkpoint | Scenario | Survived (s) | vx mean / cmd (m/s) | vx RMSE | wz mean / cmd (rad/s) | wz RMSE | Pitch RMS (deg) | z mean (m) | Shoulder Asym max (deg) |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for data in payloads:
        eng = data["engine"]
        ckpt = data.get("checkpoint", "-")
        for r in data["results"]:
            status = "" if not r["terminated"] else " (FALL)"
            print(
                f"| `{eng}` | `{ckpt}` | `{r['scenario']}` | {r['survived_s']:.2f}{status} "
                f"| {r['vx_mean']:+.3f} / {r['cmd_vx']:+.1f} | {r['vx_rmse']:.3f} "
                f"| {r['wz_mean']:+.3f} / {r['cmd_wz']:+.1f} | {r['wz_rmse']:.3f} "
                f"| {r['pitch_rms_deg']:.2f} | {r['z_mean']:.4f} | {r['shoulder_asym_max_deg']:.2f} |"
            )


def print_group_stats(payloads: list[dict]) -> None:
    """Aggregate multiple seeds per (engine, scenario) as mean +/- sample SD (ddof=1)."""
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    order: list[tuple[str, str]] = []
    for data in payloads:
        eng = data["engine"]
        for r in data["results"]:
            key = (eng, r["scenario"])
            if key not in buckets:
                order.append(key)
            buckets[key].append(r)

    def fmt(vals: list[float], prec: int = 3, signed: bool = False) -> str:
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        sign = "+" if signed else ""
        return f"{mean:{sign}.{prec}f} ± {sd:.{prec}f}"

    print("| Engine | Scenario | N | Survival Rate | vx mean (m/s) | vx RMSE | wz mean (rad/s) | wz RMSE | Pitch RMS (deg) | Shoulder Asym max (deg) |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in order:
        eng, scen = key
        rows = buckets[key]
        n = len(rows)
        surv = sum(1 for r in rows if not r["terminated"])
        print(
            f"| `{eng}` | `{scen}` | {n} | {surv}/{n} ({100.0 * surv / n:.0f}%) "
            f"| {fmt([r['vx_mean'] for r in rows], 3, signed=True)} "
            f"| {fmt([r['vx_rmse'] for r in rows], 3)} "
            f"| {fmt([r['wz_mean'] for r in rows], 3, signed=True)} "
            f"| {fmt([r['wz_rmse'] for r in rows], 3)} "
            f"| {fmt([r['pitch_rms_deg'] for r in rows], 2)} "
            f"| {fmt([r['shoulder_asym_max_deg'] for r in rows], 2)} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path, help="Evaluation JSON files to compare")
    ap.add_argument("--group-stats", action="store_true", help="Aggregate files by (engine, scenario) with mean +/- SD (ddof=1)")
    args = ap.parse_args()

    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in args.files if p.is_file()]
    if not payloads:
        raise FileNotFoundError("No valid evaluation JSON files provided.")

    if args.group_stats:
        print_group_stats(payloads)
    else:
        print_per_file(payloads)


if __name__ == "__main__":
    main()
