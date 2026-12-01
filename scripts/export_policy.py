"""Export Phalior v2 policy to TorchScript, ONNX, and standalone NumPy weights + parity & jitter check.

Usage (from D:\\IsaacLab):
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\export_policy.py --ckpt <path.pt> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from phalior_sim import PHALIOR_DOF_ORDER
from phalior_sim.policy import load_phalior_actor


class NumpyPhaliorKernel:
    """Zero-PyTorch, allocation-minimal NumPy MLP inference + Sim2Real safety interlocks."""

    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray], clip_actions: float = 2.0) -> None:
        self.weights = [w.astype(np.float32, copy=True) for w in weights]
        self.biases = [b.astype(np.float32, copy=True) for b in biases]
        self.clip_actions = float(clip_actions)
        self.last_safe_action = np.zeros(4, dtype=np.float32)

    def forward_raw(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w.T + b
            if i < len(self.weights) - 1:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))  # ELU(alpha=1.0)
        return x

    def step_safe(self, obs: np.ndarray, watchdog_expired: bool = False) -> tuple[np.ndarray, bool]:
        """Run inference with NaN/Inf guard, watchdog timeout, and [-clip, clip] saturation."""
        if watchdog_expired or not np.all(np.isfinite(obs)):
            self.last_safe_action[:] = 0.0
            return self.last_safe_action.copy(), False
        raw = self.forward_raw(np.clip(obs, -100.0, 100.0))
        if not np.all(np.isfinite(raw)):
            self.last_safe_action[:] = 0.0
            return self.last_safe_action.copy(), False
        safe = np.clip(raw, -self.clip_actions, self.clip_actions)
        self.last_safe_action[:] = safe
        return safe, True


def export_all(ckpt_path: Path, out_dir: Path, bench_iters: int = 2000) -> dict:
    actor = load_phalior_actor(ckpt_path, device="cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. TorchScript export
    jit_path = out_dir / "policy_jit.pt"
    scripted = torch.jit.script(actor)
    scripted.save(str(jit_path))
    reloaded_jit = torch.jit.load(str(jit_path), map_location="cpu")

    # 2. ONNX export + structural verification
    onnx_path = out_dir / "policy.onnx"
    dummy = torch.zeros((1, 21), dtype=torch.float32)
    torch.onnx.export(
        actor,
        dummy,
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # 3. Standalone NumPy weights + metadata JSON (C++17 / MCU ready)
    weights, biases = [], []
    npz_dict: dict[str, np.ndarray] = {}
    layer_idx = 0
    for mod in actor.actor:
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.detach().cpu().numpy().astype(np.float32)
            b = mod.bias.detach().cpu().numpy().astype(np.float32)
            weights.append(w)
            biases.append(b)
            npz_dict[f"w{layer_idx}"] = w
            npz_dict[f"b{layer_idx}"] = b
            layer_idx += 1

    npz_path = out_dir / "policy_weights.npz"
    np.savez(str(npz_path), **npz_dict)

    # 4. Parity & safety interlock & latency verification
    rng = np.random.default_rng(12345)
    test_obs = rng.uniform(-2.0, 2.0, size=(512, 21)).astype(np.float32)
    test_obs[0] = 0.0
    test_obs[0, 5] = -1.0  # upright zero-state

    with torch.no_grad():
        t_in = torch.from_numpy(test_obs)
        y_pt = actor(t_in).numpy()
        y_jit = reloaded_jit(t_in).numpy()
    kernel = NumpyPhaliorKernel(weights, biases)
    y_np = kernel.forward_raw(test_obs)

    max_diff_jit = float(np.max(np.abs(y_pt - y_jit)))
    max_diff_np = float(np.max(np.abs(y_pt - y_np)))
    assert max_diff_jit < 1e-6, f"TorchScript parity failed: {max_diff_jit}"
    assert max_diff_np < 1e-5, f"NumPy parity failed: {max_diff_np}"

    # Safety interlock checks
    nan_obs = test_obs[0].copy()
    nan_obs[3] = float("nan")
    act_nan, ok_nan = kernel.step_safe(nan_obs)
    act_wd, ok_wd = kernel.step_safe(test_obs[0], watchdog_expired=True)
    assert not ok_nan and np.all(act_nan == 0.0), "NaN guard failed"
    assert not ok_wd and np.all(act_wd == 0.0), "Watchdog guard failed"

    # Single-step latency benchmark (microseconds)
    single_obs = test_obs[0]
    times_us = np.empty(bench_iters, dtype=np.float64)
    for i in range(bench_iters):
        t0 = time.perf_counter_ns()
        kernel.step_safe(single_obs)
        times_us[i] = (time.perf_counter_ns() - t0) / 1000.0

    meta = {
        "source_checkpoint": str(ckpt_path),
        "obs_dim": 21,
        "act_dim": 4,
        "dof_order": list(PHALIOR_DOF_ORDER),
        "wheel_pos_masked_indices": [1, 3],
        "control_hz": 200.0,
        "clip_actions": 2.0,
        "zero_state_action": [round(float(v), 5) for v in y_pt[0]],
        "parity_max_abs_diff": {"torchscript": max_diff_jit, "numpy": max_diff_np},
        "numpy_latency_us": {
            "p50": round(float(np.percentile(times_us, 50)), 2),
            "p95": round(float(np.percentile(times_us, 95)), 2),
            "p99": round(float(np.percentile(times_us, 99)), 2),
        },
        "safety_interlocks_passed": True,
    }
    meta_path = out_dir / "policy_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Export and verify Phalior v2 policy for deployment.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bench-iters", type=int, default=2000)
    args = ap.parse_args()
    meta = export_all(args.ckpt, args.out_dir, bench_iters=args.bench_iters)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
