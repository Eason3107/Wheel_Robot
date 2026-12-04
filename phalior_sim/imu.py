"""Gravity estimate for an already aligned B1 IMU (deploy_runtime.c, update_imu)."""

import torch
from torch.nn.functional import normalize


def update_gravity(estimate_b, gyro_b, negative_specific_force_g, dt, correction_per_s):
    """Vectors share one frame. The accelerometer input points down at rest, in g."""
    predicted = estimate_b + dt * torch.linalg.cross(estimate_b, gyro_b)
    magnitude = torch.linalg.vector_norm(negative_specific_force_g, dim=-1, keepdim=True)
    accepted = (magnitude > 0.85) & (magnitude < 1.15)
    correction = (negative_specific_force_g / magnitude.clamp_min(1e-8) - predicted) * (correction_per_s * dt)
    return normalize(predicted + torch.where(accepted, correction, 0.0), dim=-1)
