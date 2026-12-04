# Phalior v2 — Isaac Lab 3.0 Migration & Cross-Engine Sim2Sim

Isaac Lab 3.0 simulation, RSL-RL PPO training, cross-engine evaluation, and policy export for the Phalior v2 4-DOF wheeled biped (`phalior_wheel_torque_shoulder_servo` / `PhaliorShoulderServoCfg`). The default training backend is kitless Newton MJWarp. The same policy can also run in kitless OVPhysX, Isaac Sim Kit PhysX, and the native MuJoCo evaluator.

## Evaluate an existing policy on a Kit-equipped machine

Use the Python environment for the cloud machine's complete **Isaac Lab 3.0 + Isaac Sim** installation. From the Phalior package directory, run:

```sh
python scripts/eval_sim2sim_isaaclab.py --backend isaacsim_physx --viz none --ckpt checkpoints/model_11500.pt --out results/kit_physx.json
```

`isaacsim_physx` selects PhysX TGS through Isaac Sim Kit, including for headless `--viz none`. This uses the shared USD, 1 ms physics step, five actuator updates per policy step, and four nominal 6 s scenarios. Use the same checkpoint with `--backend ovphysx` or `--backend newton_mjwarp` in a separate process for comparison. A Git-only checkout also needs the generated `assets/phalior_v2/usd/phalior_v2/` directory including all payloads, and the selected checkpoint.

```sh
# Show the policy in a Kit viewport on a machine with a graphical desktop
python scripts/play_policy.py --backend isaacsim_physx --viz kit --ckpt checkpoints/model_11500.pt

# Optional training smoke test with the training scene and DR enabled
python scripts/train_rsl_rl.py --backend isaacsim_physx --viz none --num_envs 16 --max_iterations 2
```

## Training on the randomized flat plane

Each robot shares one of 64 sampled friction coefficients across all its colliders. With unit ground friction, the target sliding contact coefficient is `(1 + mu_robot) / 2`, spanning 0.70 to 1.25. PhysX receives the raw material coefficients. MJWarp uses maximum mixing for equal-priority shapes, so its training scene encodes 0.70 on the shared plane and the target contact coefficient on each robot. This encoding applies to the Phalior flat-plane scene.

The two wheel masses and inertias share one scale per environment. The base COM translation uses that environment's randomized total-to-base mass ratio to achieve whole-robot offsets within ±5, ±10 and ±50 mm in base-frame XYZ. A push overwrites world-frame horizontal velocity at multiples of 800 episode steps, including age zero after autoreset. At each 2000-step command boundary the new command enters the reward on that same step.

## Package Layout

### Fixed B1 locked-shoulder evaluation

Run `python scripts/eval_b1_locked.py --viz none --out b1.json` in the Isaac Lab environment. The default checkpoint is the dated `robust_dr_ws_s100/model_299.pt` used for B1. Use `--ckpt PATH` to evaluate a candidate on the same cases. `--accel-scale 0` removes the point acceleration from the accelerometer input for a paired comparison.

RealFast samples the aligned IMU at 1 kHz. The observation uses gravity minus point acceleration in units of g. The filter propagates the gravity vector using the sampled gyro and corrects it at 2 s⁻¹ when the accelerometer magnitude lies strictly between 0.85 and 1.15 g, following `update_imu` in the deployment firmware. Each reset starts aligned. A shared mounting rotation maps the estimated gravity and gyro to the policy frame. The base-link COM is the evaluation reference point. Set `imu_offset_from_base_com_m` only when a body-frame offset from that COM is available. `imu_correction_per_s=None` selects the original attitude observation.

The gate tests wheel-command delays of 0, 5, 10 and 35 ms at unit gain, 10 ms torque time constant, 100 ms wheel-speed filter and 100 Hz wheel-speed reporting. Each 3 s case holds both shoulder targets at zero and retains all four previous policy actions. At 1 s, a 50 ms external load of 0.08 N·m per wheel excites either the common or differential channel. A baseline and both load polarities give five trajectories per delay. The reported response is half the difference of the two signed trajectories. Both pitch and yaw rates are measured in rad/s.

Exit status 0 requires every case to survive within 15° pitch, both baseline rate RMS values below 0.10 rad/s in the last 0.5 s, and a resolved, decaying response to each load. Resolution requires primary-axis RMS during 1.0–1.5 s to exceed twice its pre-pulse value and 0.0001 rad/s. Decay requires the norm of the two-axis RMS during 2.5–3.0 s to be below its 1.0–1.5 s value. These are simulation screening thresholds. The JSON records each component and verdict when the policy fails the gate.

Each delay runs with 0 and ±0.04 rad of mounting roll applied to gravity and gyro. The chassis starts upright. Every trajectory must also stay within the B1 static-commissioning limits of 3.50 rad/s per wheel, 1.80 rad/s left–right difference, 1.20 rad/s mounted pitch rate and 15° estimated total tilt. Wheel guards are checked on 1 kHz instantaneous speeds, simulated 100 Hz encoder differences (32768 counts/revolution, synchronized valid frames) and 100 Hz filtered speed reports. The instantaneous-speed check is an additional conservative gate. Each trajectory records the peak clipped policy torque per wheel, the peak for each guard, the first crossing time, samples over threshold and number of excursions. The simulated trajectory continues after a guard crossing so later samples characterize the motion that a hardware stop would interrupt.

### Source and scripts

- `pyproject.toml` — Standard Python package definition (`phalior-sim`).
- `assets/phalior_v2/` — Reproducibly exported analytic-collider URDF, 1:1 MuJoCo MJCF, and multi-physics Isaac Lab 3.0 USD (generated by `scripts/prepare_assets.py`).
- `phalior_sim/`
  - `actuators.py` — 1 kHz `PhaliorWheelActuator` (L/R dual-tau + delay + 210 rpm motoring curve) and `PhaliorShoulderServo` (24 ms delay + 0.40 rad/s rate-limited servo).
  - `phalior_asset_cfg.py` — Shared multi-physics `ArticulationCfg`.
  - `phalior_env_cfg.py` — `PhaliorDirectEnvCfg` for nominal evaluation and `PhaliorTrainEnvCfg` for training with 16 reward terms, three command modes, actor noise, and domain randomization.
  - `phalior_env.py` — `DirectRLEnv` implementation (`PhaliorDirectEnv`) with name-based DFS↔BFS joint mapping.
  - `rsl_rl_cfg.py` — Asymmetric Actor(21)/Critic(29) `PhaliorPPORunnerCfg` for `rsl-rl >= 5.0`.
  - `policy.py` — Standalone Actor loader supporting both legacy `rsl-rl 1.x` and `rsl-rl >= 5.0` checkpoints.
  - `tasks.py` — Gymnasium registration (`Phalior-v2-Direct-v0`, `Phalior-v2-Direct-Play-v0`).
- `scripts/`
  - `prepare_assets.py` — Export & validate URDF / MJCF / multi-physics USD.
  - `verify_migration.py` — CPU-only integrity check (assets, Gymnasium tasks, 1 kHz actuator invariants).
  - `check_episode_timing.py` — Three-environment step check for the 10 s reward command switch, the 4 s horizontal velocity overwrite, and a simultaneous autoreset. Select the backend with `--backend` and run headless with `--viz none`.
  - `train_rsl_rl.py` — RSL-RL PPO training entrypoint (`newton_mjwarp` / `ovphysx` / `isaacsim_physx`, DR & `stand_still` flags, `--resume`).
  - `play_policy.py` — Interactive playback (`--viz viser` / `--viz rerun`, recommended on Windows Optimus laptops).
  - `eval_sim2sim_mujoco.py` / `eval_sim2sim_isaaclab.py` — Standardized 4-scenario Sim2Sim benchmark.
  - `summarize_sim2sim.py` — Side-by-side comparison & multi-seed `mean ± SD (ddof=1)` aggregator.
  - `export_policy.py` — Exports TorchScript (`.pt`), ONNX (`.onnx`), and zero-PyTorch NumPy weights (`.npz`) with parity, latency, and safety interlock checks.
- `checkpoints/` & `logs/` — Local ignored directories for `.pt` weights and training runs.

## Reproducible Commands (Run from `D:\IsaacLab`)

```powershell
# 1. Verify assets, Gymnasium tasks, and 1 kHz actuator dynamics (CPU)
uv run --no-sync python D:\__Wheel\Code\sim\scripts\verify_migration.py

# 2. Train from scratch in Isaac Lab 3.0 (RSL-RL PPO, Newton MJWarp)
uv run --no-sync python D:\__Wheel\Code\sim\scripts\train_rsl_rl.py --backend newton_mjwarp --num_envs 4096 --max_iterations 800 --seed 42 --viz none

# 3. 3-Engine Sim2Sim evaluation (MuJoCo / Newton MJWarp / OVPhysX)
uv run --no-sync python D:\__Wheel\Code\sim\scripts\eval_sim2sim_mujoco.py --ckpt <ckpt.pt> --out D:\__Wheel\Code\sim\.cache\eval_mujoco.json
uv run --no-sync python D:\__Wheel\Code\sim\scripts\eval_sim2sim_isaaclab.py --backend newton_mjwarp --ckpt <ckpt.pt> --viz none --out D:\__Wheel\Code\sim\.cache\eval_newton.json
uv run --no-sync python D:\__Wheel\Code\sim\scripts\eval_sim2sim_isaaclab.py --backend ovphysx --ckpt <ckpt.pt> --viz none --out D:\__Wheel\Code\sim\.cache\eval_ovphysx.json
uv run --no-sync python D:\__Wheel\Code\sim\scripts\summarize_sim2sim.py D:\__Wheel\Code\sim\.cache\eval_mujoco.json D:\__Wheel\Code\sim\.cache\eval_newton.json D:\__Wheel\Code\sim\.cache\eval_ovphysx.json

# 4. Export TorchScript / ONNX / NumPy weights + parity & latency verification
uv run --no-sync python D:\__Wheel\Code\sim\scripts\export_policy.py --ckpt <ckpt.pt> --out-dir D:\__Wheel\Code\sim\.cache\export

# 5. Interactive visualization (Viser web viewer)
uv run --no-sync python D:\__Wheel\Code\sim\scripts\play_policy.py --ckpt <ckpt.pt> --backend newton_mjwarp --viz viser --vx 0.3 --wz 0.0
```
