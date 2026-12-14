"""Demand process, shared event draws, and Monte Carlo oracle."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EventSpec:
    event_type: str  # "level_shift" | "spike" | "trend" | "negation" | "uncertainty" | "distractor" | "contradictory"
    signed_mag: float  # e.g. +0.30 or -0.30 (fractional change on baseline)
    start_h: int
    end_h: int  # inclusive
    probability: float  # stated forecast-known probability in [0, 1]
    realized: bool  # latent outcome sampled from probability (hidden at inference!)
    phenomenon: str  # diagnostic category


def event_effect_multiplier(
    spec: EventSpec, horizon: int, force_realized: bool | None = None
) -> np.ndarray:
    """Return multiplicative factor [H] applied to baseline future trajectory."""
    active = spec.realized if force_realized is None else force_realized
    mult = np.ones(horizon, dtype=np.float64)
    if not active or spec.event_type in {"negation", "contradictory"}:
        return mult
    s = max(0, min(horizon - 1, spec.start_h))
    e = max(s, min(horizon - 1, spec.end_h))
    length = e - s + 1
    if spec.event_type in {"level_shift", "spike", "uncertainty", "distractor"}:
        mult[s : e + 1] = max(0.1, 1.0 + spec.signed_mag)
    elif spec.event_type == "trend":
        ramp = np.linspace(0.0, spec.signed_mag, length)
        mult[s : e + 1] = np.maximum(0.1, 1.0 + ramp)
    return mult


def _sample_base_process(
    rng: np.random.Generator,
    history_len: int,
    horizon: int,
    split: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Sample AR(1) + 24h/168h seasonality + Student-t innovations with split-specific parameter ranges."""
    # Base parameter ranges overlap across splits.
    if split == "train":
        level = float(rng.uniform(45.0, 95.0))
        amp24 = float(rng.uniform(8.0, 18.0))
    elif split == "dev":
        level = float(rng.uniform(55.0, 105.0))
        amp24 = float(rng.uniform(10.0, 20.0))
    else:
        level = float(rng.uniform(50.0, 110.0))
        amp24 = float(rng.uniform(9.0, 21.0))

    amp168 = float(rng.uniform(2.0, 6.0))
    phase24 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase168 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi = float(rng.uniform(0.55, 0.82))
    drift = float(rng.uniform(-0.015, 0.015))
    sigma = float(rng.uniform(1.8, 3.8))
    df_t = 5.0

    total = history_len + horizon
    t = np.arange(total, dtype=np.float64)
    seasonal = (
        level
        + amp24 * np.sin(2.0 * np.pi * t / 24.0 + phase24)
        + 0.35 * amp24 * np.cos(4.0 * np.pi * t / 24.0 + 0.5 * phase24)
        + amp168 * np.sin(2.0 * np.pi * t / 168.0 + phase168)
        + drift * (t - history_len)
    )
    # AR(1) innovations with Student-t shocks scaled to unit variance
    t_scale = np.sqrt((df_t - 2.0) / df_t)
    eps = rng.standard_t(df_t, size=total) * t_scale * sigma
    ar = np.zeros(total, dtype=np.float64)
    for i in range(1, total):
        ar[i] = phi * ar[i - 1] + eps[i]

    series = np.maximum(2.0, seasonal + ar)
    history = series[:history_len]
    # Keep realized baseline future with shocks
    base_future = series[history_len:]
    params = {
        "level": level,
        "amp24": amp24,
        "amp168": amp168,
        "phase24": phase24,
        "phase168": phase168,
        "phi": phi,
        "drift": drift,
        "sigma": sigma,
        "df_t": df_t,
        "last_ar": float(ar[history_len - 1]),
    }
    return history, base_future, params


def draw_oracle_paths(
    params: dict[str, float],
    spec: EventSpec,
    history_len: int,
    horizon: int,
    n_draws: int = 10000,
    seed: int = 0,
) -> np.ndarray:
    """Sample future trajectories from the known conditional demand generator."""
    rng = np.random.default_rng(seed)
    t = np.arange(history_len, history_len + horizon, dtype=np.float64)
    seasonal = (
        params["level"]
        + params["amp24"] * np.sin(2.0 * np.pi * t / 24.0 + params["phase24"])
        + 0.35 * params["amp24"] * np.cos(4.0 * np.pi * t / 24.0 + 0.5 * params["phase24"])
        + params["amp168"] * np.sin(2.0 * np.pi * t / 168.0 + params["phase168"])
        + params["drift"] * (t - history_len)
    )
    phi = params["phi"]
    sigma = params["sigma"]
    df_t = params["df_t"]
    t_scale = np.sqrt((df_t - 2.0) / df_t)

    eps = rng.standard_t(df_t, size=(n_draws, horizon)) * t_scale * sigma
    ar = np.zeros((n_draws, horizon), dtype=np.float64)
    prev = np.full(n_draws, params["last_ar"], dtype=np.float64)
    for h in range(horizon):
        prev = phi * prev + eps[:, h]
        ar[:, h] = prev
    base_draws = np.maximum(2.0, seasonal[None, :] + ar)

    if spec.event_type == "contradictory":
        # Do not assign arbitrary truth to contradictory contexts; report baseline
        draws = base_draws
    elif spec.event_type == "negation":
        draws = base_draws
    else:
        mult_on = event_effect_multiplier(spec, horizon, force_realized=True)
        mult_off = np.ones(horizon, dtype=np.float64)
        if spec.probability >= 1.0 - 1e-9:
            draws = np.maximum(2.0, base_draws * mult_on[None, :])
        elif spec.probability <= 1e-9:
            draws = base_draws
        else:
            ber = rng.random(n_draws) < spec.probability
            draws = np.where(
                ber[:, None],
                np.maximum(2.0, base_draws * mult_on[None, :]),
                base_draws * mult_off[None, :],
            )

    return draws


def compute_oracle_distribution(
    params: dict[str, float],
    spec: EventSpec,
    history_len: int,
    horizon: int,
    n_draws: int = 10000,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Compute oracle conditional mean [H] and Monte Carlo standard error under known DGP."""
    draws = draw_oracle_paths(params, spec, history_len, horizon, n_draws, seed)
    oracle_mean = np.mean(draws, axis=0)
    mc_se = float(np.mean(np.std(draws, axis=0, ddof=1) / np.sqrt(n_draws)))
    return oracle_mean, mc_se
