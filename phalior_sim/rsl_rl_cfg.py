"""RSL-RL PPO runner configuration for Phalior v2 (Isaac Lab 3.0 / rsl-rl >= 5.0)."""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PhaliorPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Asymmetric Actor(21) / Critic(29) PPO config matching PhaliorShoulderServoCfgPPO."""

    seed: int = 42
    num_steps_per_env: int = 48
    max_iterations: int = 35000
    save_interval: int = 500
    experiment_name: str = "phalior_v2_isaaclab3"
    run_name: str = ""
    obs_groups: dict[str, list[str]] = {
        "actor": ["policy"],
        "critic": ["critic"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=16,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
