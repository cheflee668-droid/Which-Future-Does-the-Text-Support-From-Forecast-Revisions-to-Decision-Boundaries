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
    phenomenon: str

def event_effect_multiplier(spec: EventSpec, horizon: int, force_realized: bool | None = None) -> np.ndarray:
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
    """Sample AR(1) + 24h/168h seasonality + Student-t innovations with split-disjoint parameter regimes."""
    # Slightly disjoint base parameter ranges per split to test out-of-regime generalization too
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
    base_future_no_shock = np.maximum(
        2.0,
        seasonal[history_len:] + (phi ** np.arange(1, horizon + 1)) * ar[history_len - 1],
    )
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

def describe(name: str, event: EventSpec) -> str:
    label = f"Filed record {name}: "
    if event.probability == 0:
        return label + "the existing demand plan stays in force throughout the horizon."
    direction = "above" if event.signed_mag > 0 else "below"
    window = f"from hour {event.start_h} through hour {event.end_h}, inclusive"
    change = f"retail demand is {round(abs(event.signed_mag)*100)}% {direction} the usual level {window}"
    if event.probability == 1:
        return label + change + "."
    chance = round(100 * event.probability)
    return label + f"there is a {chance}% chance that {change}. Otherwise keep usual demand."

def cases(kind: str, rng: np.random.Generator) -> tuple[EventSpec, EventSpec]:
    window, alternative = rng.choice([6, 12, 18], 2, replace=False).tolist()
    sign = float(rng.choice([-1, 1]))
    strength = float(rng.choice([.25, .35, .45]))
    latent = rng.random()
    def spec(start: int, magnitude: float, probability: float) -> EventSpec:
        return EventSpec("level_shift", sign*magnitude, start, start+5,
                         probability, latent < probability, kind)
    if kind == "cancellation":
        return spec(window, strength, 1), spec(window, 0, 0)
    if kind == "timing":
        return spec(window, strength, 1), spec(alternative, strength, 1)
    if kind == "magnitude":
        return spec(window, .45, 1), spec(window, .20, 1)
    return spec(window, strength, .75), spec(window, strength, .25)

def _quantiles_to_coherent_paths(q_mat: np.ndarray, q_levels: np.ndarray, n_samples: int = 25) -> np.ndarray:
    """Convert [Q, H] quantile curves to [n_samples, H] coherent quantile-grid trajectories."""
    Q = np.sort(np.asarray(q_mat, dtype=np.float64), axis=0)  # enforce non-crossing
    ql = np.asarray(q_levels, dtype=np.float64)
    u = (np.arange(n_samples, dtype=np.float64) + 0.5) / float(n_samples)
    H = Q.shape[1]
    out = np.empty((n_samples, H), dtype=np.float64)
    for t in range(H):
        col = Q[:, t]
        # Interior linear interpolation + conservative linear tail extrapolation
        vals = np.interp(u, ql, col)
        low_mask = u < ql[0]
        if np.any(low_mask) and ql.size >= 2:
            slope_lo = (col[1] - col[0]) / max(ql[1] - ql[0], 1e-6)
            vals[low_mask] = col[0] + slope_lo * (u[low_mask] - ql[0])
        hi_mask = u > ql[-1]
        if np.any(hi_mask) and ql.size >= 2:
            slope_hi = (col[-1] - col[-2]) / max(ql[-1] - ql[-2], 1e-6)
            vals[hi_mask] = col[-1] + slope_hi * (u[hi_mask] - ql[-1])
        out[:, t] = vals
    return out

def questions(text):
    import re
    a,b=re.findall(r'Filed record (\w+):',text)
    for x,y in [(a,b),(b,a)]:
        yield ("A store received the following notice. Two plans are described. "
               "Read the ruling carefully. Which plan is currently in force for the forecast? "
               "Choose the authorized plan even if it leaves demand unchanged.\n\n"+text+
               "\n\nA. "+x+"\nB. "+y+"\nRespond with one letter only.")
