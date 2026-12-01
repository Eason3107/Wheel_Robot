"""Gymnasium task registration for Phalior v2 in Isaac Lab 3.0."""

from __future__ import annotations

import gymnasium as gym

TASK_TRAIN_ID = "Phalior-v2-Direct-v0"
TASK_PLAY_ID = "Phalior-v2-Direct-Play-v0"


def register_phalior_tasks() -> None:
    """Register Phalior v2 DirectRLEnv tasks with Gymnasium (idempotent)."""
    if TASK_TRAIN_ID not in gym.registry:
        gym.register(
            id=TASK_TRAIN_ID,
            entry_point="phalior_sim.phalior_env:PhaliorDirectEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "phalior_sim.phalior_env_cfg:PhaliorTrainEnvCfg",
                "rsl_rl_cfg_entry_point": "phalior_sim.rsl_rl_cfg:PhaliorPPORunnerCfg",
            },
        )
    if TASK_PLAY_ID not in gym.registry:
        gym.register(
            id=TASK_PLAY_ID,
            entry_point="phalior_sim.phalior_env:PhaliorDirectEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "phalior_sim.phalior_env_cfg:PhaliorDirectEnvCfg",
                "rsl_rl_cfg_entry_point": "phalior_sim.rsl_rl_cfg:PhaliorPPORunnerCfg",
            },
        )


register_phalior_tasks()
