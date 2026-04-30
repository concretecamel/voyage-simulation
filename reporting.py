import json
from datetime import datetime

import numpy as np
import pandas as pd

from model import (
    DEFAULT_VALUES,
    SCENARIO_KEYS,
    calc_charterer_metrics,
    calc_shipowner_metrics,
)
from risk import build_tornado_data


def numeric_columns(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def format_value(v, kind="number"):
    if pd.isna(v):
        return "N/A"
    if kind == "usd":
        return f"${v:,.2f}"
    if kind == "usd0":
        return f"${v:,.0f}"
    if kind == "pct":
        return f"{v:.1f}%"
    if kind == "num2":
        return f"{v:,.2f}"
    if kind == "num4":
        return f"{v:,.4f}"
    return str(v)


def build_scenario_metrics(snapshot, note=""):
    perspective = snapshot["perspective"]

    if perspective.startswith("Ship"):
        m = calc_shipowner_metrics(snapshot)
        return {
            "Scenario": None,
            "Note": note,
            "Perspective": perspective,
            "Freight ($/mt)": snapshot["freight_rate"],
            "Main Fuel ($/mt)": m["main_fuel_price"],
            "Daily TCE Before Hire ($/day)": m["tce_before_hire"],
            "Net Daily PnL After Hire ($/day)": m["net_daily_pnl_after_hire"],
            "Breakeven Freight ($/mt)": m["breakeven_freight"],
            f"Breakeven {m['main_fuel_label']} Price ($/mt)": m[
                "breakeven_main_fuel_price_after_hire"
            ],
            "Breakeven Hire Rate ($/day)": m["breakeven_hire_rate"],
            "Total Voyage Days": m["total_days"],
            "Total CO2 (tCO2)": m["total_co2_mt"],
            "Carbon Intensity Proxy (gCO2/t-nm)": m["carbon_intensity_g_tnm"],
        }

    m = calc_charterer_metrics(snapshot)
    return {
        "Scenario": None,
        "Note": note,
        "Perspective": perspective,
        "CFR Index ($/mt)": snapshot["china_price"],
        "Freight ($/mt)": snapshot["freight_rate"],
        "Landed Cost ($/mt)": m["total_landed"],
        "Margin ($/mt)": m["margin"],
        "Breakeven CFR Index ($/mt)": m["breakeven_index_price"],
        "Breakeven Freight ($/mt)": m["breakeven_freight"],
        "Breakeven Carbon Tax ($/tCO2)": m["breakeven_carbon_tax"],
        "Transit Days": m["total_v_days"],
        "Total CO2 (tCO2)": m["total_co2_mt"],
        "Carbon Intensity Proxy (gCO2/t-nm)": m["carbon_intensity_g_tnm"],
    }


def build_decision_summary(
    snapshot, owner_metrics=None, charter_metrics=None, mc_summary=None
):
    tornado_df, _, _ = build_tornado_data(snapshot, shock_pct=15)
    top_drivers = (
        tornado_df.sort_values("Range Width", ascending=False)["Variable"]
        .head(3)
        .tolist()
    )

    if snapshot["perspective"].startswith("Ship"):
        m = (
            owner_metrics
            if owner_metrics is not None
            else calc_shipowner_metrics(snapshot)
        )
        current_metric = m["net_daily_pnl_after_hire"]
        prob_pos = mc_summary["prob_positive"] if mc_summary else np.nan

        if (current_metric > 5000) and (not pd.isna(prob_pos)) and (prob_pos >= 70):
            status = "Proceed"
            tone = "green"
        elif (current_metric > 0) and (pd.isna(prob_pos) or prob_pos >= 50):
            status = "Proceed with caution"
            tone = "orange"
        else:
            status = "Do not proceed on current economics"
            tone = "red"

        bullets = [
            f"Current Net Daily PnL (After Hire): {format_value(current_metric, 'usd0')}/day.",
            f"Breakeven freight: {format_value(m['breakeven_freight'], 'usd')}/mt.",
            f"Breakeven {m['main_fuel_label']} price (after hire): {format_value(m['breakeven_main_fuel_price_after_hire'], 'usd')}/mt.",
            f"Monte Carlo P10 / P50 / P90: "
            f"{format_value(mc_summary['p10'], 'usd0') if mc_summary else 'N/A'} / "
            f"{format_value(mc_summary['p50'], 'usd0') if mc_summary else 'N/A'} / "
            f"{format_value(mc_summary['p90'], 'usd0') if mc_summary else 'N/A'} per day.",
            f"Probability of positive daily result: {format_value(prob_pos, 'pct') if not pd.isna(prob_pos) else 'N/A'}.",
            f"Top value drivers: {', '.join(top_drivers)}.",
        ]
        return status, tone, bullets

    m = (
        charter_metrics
        if charter_metrics is not None
        else calc_charterer_metrics(snapshot)
    )
    current_metric = m["margin"]
    prob_pos = mc_summary["prob_positive"] if mc_summary else np.nan

    if (current_metric > 5.0) and (not pd.isna(prob_pos)) and (prob_pos >= 70):
        status = "Proceed"
        tone = "green"
    elif (current_metric > 0) and (pd.isna(prob_pos) or prob_pos >= 50):
        status = "Proceed with caution"
        tone = "orange"
    else:
        status = "Do not proceed on current economics"
        tone = "red"

    bullets = [
        f"Current margin: {format_value(current_metric, 'usd')}/mt.",
        f"Breakeven CFR index: {format_value(m['breakeven_index_price'], 'usd')}/mt.",
        f"Breakeven freight: {format_value(m['breakeven_freight'], 'usd')}/mt.",
        f"Monte Carlo P10 / P50 / P90: "
        f"{format_value(mc_summary['p10'], 'usd') if mc_summary else 'N/A'} / "
        f"{format_value(mc_summary['p50'], 'usd') if mc_summary else 'N/A'} / "
        f"{format_value(mc_summary['p90'], 'usd') if mc_summary else 'N/A'} per mt.",
        f"Probability of positive margin: {format_value(prob_pos, 'pct') if not pd.isna(prob_pos) else 'N/A'}.",
        f"Top value drivers: {', '.join(top_drivers)}.",
    ]
    return status, tone, bullets


def current_metrics_dataframe(snapshot, owner_metrics, charter_metrics, mc_stats):
    if snapshot["perspective"].startswith("Ship"):
        return pd.DataFrame(
            {
                "Metric": [
                    "Perspective",
                    "Freight Rate",
                    "Main Fuel Price",
                    "Daily TCE Before Hire",
                    "Net Daily PnL After Hire",
                    "Breakeven Freight",
                    "Breakeven Main Fuel Price After Hire",
                    "Breakeven Hire Rate",
                    "Total Voyage Days",
                    "Total CO2",
                    "Carbon Intensity Proxy",
                    "MC Mean",
                    "MC P10",
                    "MC P50",
                    "MC P90",
                    "MC Probability Positive",
                ],
                "Value": [
                    snapshot["perspective"],
                    snapshot["freight_rate"],
                    owner_metrics["main_fuel_price"],
                    owner_metrics["tce_before_hire"],
                    owner_metrics["net_daily_pnl_after_hire"],
                    owner_metrics["breakeven_freight"],
                    owner_metrics["breakeven_main_fuel_price_after_hire"],
                    owner_metrics["breakeven_hire_rate"],
                    owner_metrics["total_days"],
                    owner_metrics["total_co2_mt"],
                    owner_metrics["carbon_intensity_g_tnm"],
                    mc_stats["mean"],
                    mc_stats["p10"],
                    mc_stats["p50"],
                    mc_stats["p90"],
                    mc_stats["prob_positive"],
                ],
            }
        )

    return pd.DataFrame(
        {
            "Metric": [
                "Perspective",
                "CFR Index",
                "Freight Rate",
                "Landed Cost",
                "Margin",
                "Breakeven CFR Index",
                "Breakeven Freight",
                "Breakeven Carbon Tax",
                "Transit Days",
                "Total CO2",
                "Carbon Intensity Proxy",
                "MC Mean",
                "MC P10",
                "MC P50",
                "MC P90",
                "MC Probability Positive",
            ],
            "Value": [
                snapshot["perspective"],
                snapshot["china_price"],
                snapshot["freight_rate"],
                charter_metrics["total_landed"],
                charter_metrics["margin"],
                charter_metrics["breakeven_index_price"],
                charter_metrics["breakeven_freight"],
                charter_metrics["breakeven_carbon_tax"],
                charter_metrics["total_v_days"],
                charter_metrics["total_co2_mt"],
                charter_metrics["carbon_intensity_g_tnm"],
                mc_stats["mean"],
                mc_stats["p10"],
                mc_stats["p50"],
                mc_stats["p90"],
                mc_stats["prob_positive"],
            ],
        }
    )


def build_executive_memo(
    snapshot,
    owner_metrics,
    charter_metrics,
    mc_stats,
    scenario_name="",
    scenario_note="",
):
    status, _, bullets = build_decision_summary(
        snapshot,
        owner_metrics=(
            owner_metrics if snapshot["perspective"].startswith("Ship") else None
        ),
        charter_metrics=(
            charter_metrics if not snapshot["perspective"].startswith("Ship") else None
        ),
        mc_summary=mc_stats,
    )

    scenario_name = scenario_name.strip() or "Current State"
    note = scenario_note.strip()

    lines = [
        "# C5 Executive Memo",
        "",
        f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Scenario:** {scenario_name}",
        f"**Perspective:** {snapshot['perspective']}",
        "",
        "## Recommendation",
        "",
        f"**{status}**",
        "",
        "## Key Points",
        "",
    ]

    for b in bullets:
        lines.append(f"- {b}")

    lines.extend(
        [
            "",
            "## Scenario Note",
            "",
            note if note else "_No scenario note provided._",
            "",
            "## Core Assumptions",
            "",
            f"- Laden distance: {snapshot['laden_dist']:.0f} nm",
            f"- Ballast distance: {snapshot['ballast_dist']:.0f} nm",
            f"- Cargo quantity: {snapshot['cargo_qty']:,.0f} mt",
            f"- Freight rate: ${snapshot['freight_rate']:,.2f}/mt",
            f"- Laytime mode: {snapshot['laytime_mode']}",
            "",
            "## Risk Snapshot",
            "",
            f"- Monte Carlo mean: {format_value(mc_stats['mean'], 'usd0' if snapshot['perspective'].startswith('Ship') else 'usd')}",
            f"- Monte Carlo P10: {format_value(mc_stats['p10'], 'usd0' if snapshot['perspective'].startswith('Ship') else 'usd')}",
            f"- Probability positive: {format_value(mc_stats['prob_positive'], 'pct')}",
            "",
        ]
    )

    return "\n".join(lines)


def export_scenarios_json(saved_scenarios):
    payload = {
        "app": "C5 Strategic Voyage Hub",
        "version": "Phase 7 Streamlit",
        "exported_at_utc": datetime.utcnow().isoformat(),
        "scenarios": saved_scenarios,
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def import_scenarios_json(uploaded_bytes, overwrite=False, existing=None):
    existing = existing or {}
    try:
        payload = json.loads(uploaded_bytes.decode("utf-8"))
    except Exception as e:
        return False, f"Invalid JSON file. Details: {e}", existing

    if "scenarios" not in payload or not isinstance(payload["scenarios"], dict):
        return False, "JSON file does not contain a valid 'scenarios' object.", existing

    cleaned = {}
    for name, obj in payload["scenarios"].items():
        if not isinstance(obj, dict):
            continue
        if "snapshot" not in obj or not isinstance(obj["snapshot"], dict):
            continue

        snapshot = obj["snapshot"]
        normalized = {k: snapshot.get(k, DEFAULT_VALUES[k]) for k in SCENARIO_KEYS}
        cleaned[name] = {
            "snapshot": normalized,
            "note": str(obj.get("note", "")),
        }

    result = cleaned if overwrite else {**existing, **cleaned}
    return True, f"Imported {len(cleaned)} scenario(s).", result
