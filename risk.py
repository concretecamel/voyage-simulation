from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from model import calc_charterer_metrics, calc_shipowner_metrics

# =========================================================
# DISPLAY LABELS / STRESS VARIABLES
# =========================================================

OWNER_STRESS_VARS = {
    "Freight Rate": "freight_rate",
    "Main Fuel Price": "main_fuel_price",
    "Hire Rate": "hire_rate",
    "Laden Speed": "laden_speed",
    "Ballast Speed": "ballast_speed",
    "Load Days": "load_days",
    "Discharge Days": "disch_days",
    "Port Costs": "port_costs",
    "Cargo Quantity": "cargo_qty",
}

CHARTERER_STRESS_VARS = {
    "CFR China Index": "china_price",
    "Freight Rate": "freight_rate",
    "Carbon Tax": "carbon_tax",
    "Transit Speed": "charter_speed",
    "Load Days": "load_days",
    "Discharge Days": "disch_days",
    "FOB Mine Cost": "fob_mine",
    "Rail & Port Logistics": "rail_handling",
    "Cargo Quantity": "cargo_qty",
}


# =========================================================
# INTERNAL CONSTANTS
# =========================================================

_OWNER_PREFIX = "Ship"


# =========================================================
# TYPES / CONFIG
# =========================================================


@dataclass(frozen=True)
class SamplerSpec:
    """Defines how one stochastic variable is sampled in Monte Carlo."""

    snapshot_key: str  # source key in snapshot
    output_label: str  # column label in MC output dataframe
    mode: str  # 'pct' or 'abs'
    vol_key: str  # key holding pct vol or abs std
    min_value: float = 0.0  # lower truncation bound


@dataclass(frozen=True)
class MonteCarloConfig:
    """Perspective-specific Monte Carlo configuration."""

    runs_key: str
    seed_key: str
    samplers: Tuple[SamplerSpec, ...]
    metric_fn: Callable[[dict], dict]
    metric_output_key: str
    metric_label: str
    extra_metric_map: Tuple[Tuple[str, str], ...]  # (output column, metric key)


# =========================================================
# GENERIC HELPERS
# =========================================================


def _is_owner(snapshot: dict) -> bool:
    return str(snapshot.get("perspective", "")).startswith(_OWNER_PREFIX)


def truncated_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    size: int,
    min_value: float = 0.0,
    max_value: float = np.inf,
) -> np.ndarray:
    """
    Draw from a truncated normal using simple rejection sampling.

    Notes:
    - If std <= 0, returns a constant array clipped to bounds.
    - Keeps values within [min_value, max_value].
    """
    mean = float(mean)
    std = float(std)

    if size <= 0:
        return np.array([], dtype=float)

    if std <= 0 or np.isclose(std, 0.0):
        return np.full(size, np.clip(mean, min_value, max_value), dtype=float)

    out = np.empty(size, dtype=float)
    filled = 0

    while filled < size:
        draws = rng.normal(mean, std, size - filled)
        ok = draws[(draws >= min_value) & (draws <= max_value)]
        take = min(len(ok), size - filled)
        if take > 0:
            out[filled : filled + take] = ok[:take]
            filled += take

    return out


def bounded_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    size: int,
    min_value: float = 0.0,
) -> np.ndarray:
    """
    Backward-compatible wrapper kept for API continuity.
    """
    return truncated_normal(rng, mean, std, size, min_value=min_value)


def get_perspective_config(snapshot: dict) -> dict:
    """
    Existing public API used by app/reporting.
    """
    if _is_owner(snapshot):
        return {
            "variables": OWNER_STRESS_VARS,
            "metric_name": "Net Daily PnL (After Hire)",
            "metric_key": "net_daily_pnl_after_hire",
        }
    return {
        "variables": CHARTERER_STRESS_VARS,
        "metric_name": "Margin ($/mt)",
        "metric_key": "margin",
    }


def get_pseudo_variable_value(snapshot: dict, var_key: str):
    """
    Resolves derived/pseudo variables like main_fuel_price.
    """
    if var_key == "main_fuel_price":
        return (
            snapshot["hsfo_price"] if snapshot["has_scrub"] else snapshot["vlsfo_price"]
        )
    return snapshot[var_key]


def set_pseudo_variable(snapshot: dict, var_key: str, new_value):
    """
    Returns a copied snapshot with a single variable updated.
    Uses shallow copy for speed (snapshot is expected to be flat/scalar).
    """
    s = dict(snapshot)

    if var_key == "main_fuel_price":
        value = max(0.0, float(new_value))
        if s["has_scrub"]:
            s["hsfo_price"] = value
        else:
            s["vlsfo_price"] = value
        return s

    if isinstance(new_value, (int, float, np.number)):
        s[var_key] = max(0.0, float(new_value))
    else:
        s[var_key] = new_value
    return s


def evaluate_target_metric(snapshot: dict) -> Tuple[float, dict]:
    """
    Evaluates the perspective-specific target metric and returns:
    (metric_value, full_metrics_dict)
    """
    if _is_owner(snapshot):
        m = calc_shipowner_metrics(snapshot)
        return m["net_daily_pnl_after_hire"], m

    m = calc_charterer_metrics(snapshot)
    return m["margin"], m


def apply_pct_shock(snapshot: dict, var_key: str, pct: float) -> dict:
    """
    Applies a percentage shock to a variable.
    """
    base_value = get_pseudo_variable_value(snapshot, var_key)
    shocked_value = float(base_value) * (1.0 + float(pct) / 100.0)
    return set_pseudo_variable(snapshot, var_key, shocked_value)


# =========================================================
# DETERMINISTIC RISK VIEWS
# =========================================================


def build_tornado_data(snapshot: dict, shock_pct: float):
    """
    Builds one-at-a-time low/high sensitivity data for a tornado chart.
    """
    cfg = get_perspective_config(snapshot)
    base_metric, _ = evaluate_target_metric(snapshot)

    rows: List[dict] = []
    for label, var_key in cfg["variables"].items():
        low_snap = apply_pct_shock(snapshot, var_key, -shock_pct)
        high_snap = apply_pct_shock(snapshot, var_key, shock_pct)

        low_metric, _ = evaluate_target_metric(low_snap)
        high_metric, _ = evaluate_target_metric(high_snap)

        rows.append(
            {
                "Variable": label,
                "Low": low_metric,
                "High": high_metric,
                "Low Delta": low_metric - base_metric,
                "High Delta": high_metric - base_metric,
                "Range Width": abs(high_metric - low_metric),
            }
        )

    df = pd.DataFrame(rows).sort_values(
        "Range Width", ascending=True, ignore_index=True
    )
    return df, base_metric, cfg["metric_name"]


def build_stress_matrix(snapshot: dict, var_x_key: str, var_y_key: str, shock_values):
    """
    Builds a two-factor stress matrix using percentage shocks on two variables.
    """
    cfg = get_perspective_config(snapshot)

    matrix = []
    for y_shock in shock_values:
        row = []
        for x_shock in shock_values:
            s = apply_pct_shock(snapshot, var_x_key, x_shock)
            s = apply_pct_shock(s, var_y_key, y_shock)
            metric, _ = evaluate_target_metric(s)
            row.append(metric)
        matrix.append(row)

    def _fmt_pct(v) -> str:
        return f"{float(v):+g}%"

    df = pd.DataFrame(
        matrix,
        index=[_fmt_pct(v) for v in shock_values],
        columns=[_fmt_pct(v) for v in shock_values],
    )
    return df, cfg["metric_name"]


# =========================================================
# MONTE CARLO CONFIGURATION
# =========================================================

_OWNER_MC_CONFIG = MonteCarloConfig(
    runs_key="mc_owner_runs",
    seed_key="mc_owner_seed",
    samplers=(
        SamplerSpec("freight_rate", "Freight", "pct", "mc_owner_freight_vol", 0.0),
        SamplerSpec("main_fuel_price", "Main Fuel", "pct", "mc_owner_fuel_vol", 0.0),
        SamplerSpec("hire_rate", "Hire", "pct", "mc_owner_hire_vol", 0.0),
        SamplerSpec("port_costs", "Port Costs", "pct", "mc_owner_port_cost_vol", 0.0),
        SamplerSpec("laden_speed", "Laden Speed", "pct", "mc_owner_speed_vol", 8.0),
        SamplerSpec("ballast_speed", "Ballast Speed", "pct", "mc_owner_speed_vol", 8.0),
        SamplerSpec("load_days", "Load Days", "abs", "mc_owner_load_std", 0.0),
        SamplerSpec("disch_days", "Disch Days", "abs", "mc_owner_disch_std", 0.0),
    ),
    metric_fn=calc_shipowner_metrics,
    metric_output_key="net_daily_pnl_after_hire",
    metric_label="Metric",
    extra_metric_map=(
        ("TCE", "tce_before_hire"),
        ("CO2", "total_co2_mt"),
    ),
)

_CHARTERER_MC_CONFIG = MonteCarloConfig(
    runs_key="mc_char_runs",
    seed_key="mc_char_seed",
    samplers=(
        SamplerSpec("china_price", "China Index", "pct", "mc_char_index_vol", 0.0),
        SamplerSpec("freight_rate", "Freight", "pct", "mc_char_freight_vol", 0.0),
        SamplerSpec("carbon_tax", "Carbon Tax", "pct", "mc_char_carb_vol", 0.0),
        SamplerSpec("fob_mine", "FOB Mine Cost", "pct", "mc_char_fob_vol", 0.0),
        SamplerSpec(
            "rail_handling", "Rail & Port Logistics", "pct", "mc_char_rail_vol", 0.0
        ),
        SamplerSpec("charter_speed", "Transit Speed", "pct", "mc_char_speed_vol", 8.0),
        SamplerSpec("load_days", "Load Days", "abs", "mc_char_load_std", 0.0),
        SamplerSpec("disch_days", "Disch Days", "abs", "mc_char_disch_std", 0.0),
    ),
    metric_fn=calc_charterer_metrics,
    metric_output_key="margin",
    metric_label="Metric",
    extra_metric_map=(
        ("Landed Cost", "total_landed"),
        ("CO2", "total_co2_mt"),
    ),
)


def _get_mc_config(snapshot: dict) -> MonteCarloConfig:
    return _OWNER_MC_CONFIG if _is_owner(snapshot) else _CHARTERER_MC_CONFIG


# =========================================================
# MONTE CARLO ENGINE
# =========================================================


def _sample_values(
    snapshot: dict, rng: np.random.Generator, runs: int, spec: SamplerSpec
) -> np.ndarray:
    """
    Samples one stochastic variable according to its configured mode.
    - mode='pct': std = base_value * vol_pct / 100
    - mode='abs': std = configured absolute std dev
    """
    base_value = float(get_pseudo_variable_value(snapshot, spec.snapshot_key))

    if spec.mode == "pct":
        vol_pct = float(snapshot[spec.vol_key])
        std = base_value * vol_pct / 100.0
    elif spec.mode == "abs":
        std = float(snapshot[spec.vol_key])
    else:
        raise ValueError(f"Unknown sampler mode: {spec.mode}")

    return truncated_normal(
        rng=rng,
        mean=base_value,
        std=std,
        size=runs,
        min_value=spec.min_value,
    )


def _apply_draw(
    snapshot: dict,
    samplers: Tuple[SamplerSpec, ...],
    draws: Dict[str, np.ndarray],
    i: int,
) -> dict:
    """
    Applies one Monte Carlo draw to a fresh snapshot copy.
    """
    s = dict(snapshot)
    for spec in samplers:
        value = float(draws[spec.snapshot_key][i])

        if spec.snapshot_key == "main_fuel_price":
            if s["has_scrub"]:
                s["hsfo_price"] = value
            else:
                s["vlsfo_price"] = value
        else:
            s[spec.snapshot_key] = value

    return s


def _build_record(
    snapshot_after_draw: dict, metrics: dict, cfg: MonteCarloConfig
) -> dict:
    """
    Builds one output row preserving the existing dataframe schema.
    """
    record = {
        cfg.metric_label: metrics[cfg.metric_output_key],
    }

    for output_col, metric_key in cfg.extra_metric_map:
        record[output_col] = metrics[metric_key]

    if cfg is _OWNER_MC_CONFIG:
        record.update(
            {
                "Freight": snapshot_after_draw["freight_rate"],
                "Main Fuel": (
                    snapshot_after_draw["hsfo_price"]
                    if snapshot_after_draw["has_scrub"]
                    else snapshot_after_draw["vlsfo_price"]
                ),
                "Hire": snapshot_after_draw["hire_rate"],
                "Laden Speed": snapshot_after_draw["laden_speed"],
                "Ballast Speed": snapshot_after_draw["ballast_speed"],
                "Load Days": snapshot_after_draw["load_days"],
                "Disch Days": snapshot_after_draw["disch_days"],
            }
        )
    else:
        record.update(
            {
                "China Index": snapshot_after_draw["china_price"],
                "Freight": snapshot_after_draw["freight_rate"],
                "Carbon Tax": snapshot_after_draw["carbon_tax"],
                "Transit Speed": snapshot_after_draw["charter_speed"],
                "Load Days": snapshot_after_draw["load_days"],
                "Disch Days": snapshot_after_draw["disch_days"],
            }
        )

    return record


def _run_monte_carlo(snapshot: dict, cfg: MonteCarloConfig) -> pd.DataFrame:
    runs = int(snapshot[cfg.runs_key])
    seed = int(snapshot[cfg.seed_key])
    rng = np.random.default_rng(seed)

    draws = {
        spec.snapshot_key: _sample_values(snapshot, rng, runs, spec)
        for spec in cfg.samplers
    }

    records: List[dict] = []
    for i in range(runs):
        s = _apply_draw(snapshot, cfg.samplers, draws, i)
        metrics = cfg.metric_fn(s)
        records.append(_build_record(s, metrics, cfg))

    return pd.DataFrame(records)


def run_owner_monte_carlo(snapshot: dict) -> pd.DataFrame:
    """
    Existing public API for shipowner/vessel operator Monte Carlo.
    """
    return _run_monte_carlo(snapshot, _OWNER_MC_CONFIG)


def run_charterer_monte_carlo(snapshot: dict) -> pd.DataFrame:
    """
    Existing public API for cargo owner / charterer Monte Carlo.
    """
    return _run_monte_carlo(snapshot, _CHARTERER_MC_CONFIG)


# =========================================================
# MONTE CARLO SUMMARY
# =========================================================


def monte_carlo_summary(df: pd.DataFrame) -> dict:
    """
    Summarizes the MC target metric distribution.

    Notes:
    - Keeps output keys compatible with the current app/reporting usage.
    - 'prob_negative' here uses <= 0 for backward compatibility.
    """
    if "Metric" not in df.columns:
        return {
            "mean": np.nan,
            "std": np.nan,
            "p10": np.nan,
            "p50": np.nan,
            "p90": np.nan,
            "prob_positive": np.nan,
            "prob_negative": np.nan,
            "worst_decile_mean": np.nan,
        }

    metric = pd.to_numeric(df["Metric"], errors="coerce").dropna()

    if len(metric) == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "p10": np.nan,
            "p50": np.nan,
            "p90": np.nan,
            "prob_positive": np.nan,
            "prob_negative": np.nan,
            "worst_decile_mean": np.nan,
        }

    values = metric.to_numpy(dtype=float)
    p10 = float(np.percentile(values, 10))
    p50 = float(np.percentile(values, 50))
    p90 = float(np.percentile(values, 90))
    cutoff = p10
    worst = values[values <= cutoff]

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "prob_positive": float((values > 0).mean() * 100.0),
        "prob_negative": float((values <= 0).mean() * 100.0),
        "worst_decile_mean": float(np.mean(worst)) if len(worst) > 0 else np.nan,
    }
