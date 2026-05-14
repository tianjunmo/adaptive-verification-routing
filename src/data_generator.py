"""Synthetic registration-event data generator.

The generator creates a narrow simulation for adaptive verification routing.
It does not model real users. Instead, it creates controlled feature-label
relationships that make baseline-versus-improved routing comparisons
reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for vector inputs."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_registration_data(n_samples: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic registration records.

    Parameters
    ----------
    n_samples:
        Number of registration events to generate.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Feature columns, segment labels, latent abuse probability, observed
        abuse label, and a noisy risk score available to the baseline.
    """
    rng = np.random.default_rng(seed)

    device_age_days = rng.gamma(shape=2.2, scale=18.0, size=n_samples)
    signup_velocity_1h = rng.poisson(lam=1.2, size=n_samples)
    ip_reputation = rng.beta(a=2.0, b=5.0, size=n_samples)
    email_age_days = rng.gamma(shape=2.0, scale=45.0, size=n_samples)
    country_mismatch = rng.binomial(1, 0.12, size=n_samples)
    proxy_detected = rng.binomial(1, 0.09, size=n_samples)
    typing_entropy = rng.normal(loc=0.55, scale=0.16, size=n_samples).clip(0.05, 0.98)
    session_depth = rng.poisson(lam=4.0, size=n_samples).clip(1, 18)

    segment = rng.choice(
        ["new_device", "returning_device", "high_velocity"],
        size=n_samples,
        p=[0.38, 0.47, 0.15],
    )

    # Segment-specific shifts create a contextual routing problem.
    segment_shift = np.select(
        [segment == "new_device", segment == "returning_device", segment == "high_velocity"],
        [0.28, -0.34, 0.65],
        default=0.0,
    )

    linear_risk = (
        -2.65
        - 0.018 * np.log1p(device_age_days)
        - 0.006 * np.log1p(email_age_days)
        + 1.95 * ip_reputation
        + 0.34 * signup_velocity_1h
        + 0.82 * country_mismatch
        + 1.15 * proxy_detected
        - 0.72 * typing_entropy
        - 0.055 * session_depth
        + segment_shift
        + rng.normal(0, 0.22, n_samples)
    )
    abuse_probability = sigmoid(linear_risk)
    abuse_label = rng.binomial(1, abuse_probability, size=n_samples)

    # The baseline sees a noisy aggregate score, not the full latent process.
    noisy_risk_score = (
        abuse_probability
        + rng.normal(0, 0.08, n_samples)
        + 0.04 * country_mismatch
        + 0.03 * proxy_detected
    ).clip(0, 1)

    return pd.DataFrame(
        {
            "device_age_days": device_age_days,
            "signup_velocity_1h": signup_velocity_1h,
            "ip_reputation": ip_reputation,
            "email_age_days": email_age_days,
            "country_mismatch": country_mismatch,
            "proxy_detected": proxy_detected,
            "typing_entropy": typing_entropy,
            "session_depth": session_depth,
            "segment": segment,
            "risk_score": noisy_risk_score,
            "abuse_probability": abuse_probability,
            "abuse_label": abuse_label,
        }
    )
