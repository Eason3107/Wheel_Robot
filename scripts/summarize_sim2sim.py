"""Summarize and compare Sim2Sim JSON results across MuJoCo, Newton MJWarp, and OVPhysX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path, help="Evaluation JSON files to compare")
    args = ap.parse_args()

    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in args.files if p.is_file()]
    if not payloads:
        raise FileNotFoundError("No valid evaluation JSON files provided.")

    print("| Engine | Scenario | Survived (s) | vx mean / cmd (m/s) | vx RMSE | wz mean / cmd (rad/s) | wz RMSE | Pitch RMS (deg) | z mean (m) | Shoulder Asym max (deg) |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for data in payloads:
        eng = data["engine"]
        for r in data["results"]:
            status = "" if not r["terminated"] else " (FALL)"
            print(
                f"| `{eng}` | `{r['scenario']}` | {r['survived_s']:.2f}{status} "
                f"| {r['vx_mean']:+.3f} / {r['cmd_vx']:+.1f} | {r['vx_rmse']:.3f} "
                f"| {r['wz_mean']:+.3f} / {r['cmd_wz']:+.1f} | {r['wz_rmse']:.3f} "
                f"| {r['pitch_rms_deg']:.2f} | {r['z_mean']:.4f} | {r['shoulder_asym_max_deg']:.2f} |"
            )


if __name__ == "__main__":
    main()
