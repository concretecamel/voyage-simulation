from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import (
    DEFAULT_VALUES,
    SCENARIO_KEYS,
    calc_advanced_laytime,
    calc_charterer_metrics,
    calc_shipowner_metrics,
    carbon_rating_from_proxy,
    validate_inputs,
)
from reporting import (
    build_decision_summary,
    build_executive_memo,
    build_scenario_metrics,
    current_metrics_dataframe,
    export_scenarios_json,
    format_value,
    import_scenarios_json,
    numeric_columns,
)
from risk import (
    build_stress_matrix,
    build_tornado_data,
    get_perspective_config,
    monte_carlo_summary,
    run_charterer_monte_carlo,
    run_owner_monte_carlo,
)

st.set_page_config(page_title="C5 Strategic Voyage Hub", layout="wide")


# =========================================================
# STATE HELPERS
# =========================================================


def initialize_state():
    for key, val in DEFAULT_VALUES.items():
        if key not in st.session_state:
            st.session_state[key] = deepcopy(val)

    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = {}

    if "_reset_defaults_pending" not in st.session_state:
        st.session_state["_reset_defaults_pending"] = False

    if "scenario_name_input" not in st.session_state:
        st.session_state["scenario_name_input"] = ""

    if "scenario_note_input" not in st.session_state:
        st.session_state["scenario_note_input"] = ""

    # Risk run state
    if "_mc_df" not in st.session_state:
        st.session_state["_mc_df"] = None
    if "_mc_stats" not in st.session_state:
        st.session_state["_mc_stats"] = empty_mc_summary()
    if "_mc_snapshot_hash" not in st.session_state:
        st.session_state["_mc_snapshot_hash"] = None
    if "_mc_perspective" not in st.session_state:
        st.session_state["_mc_perspective"] = None


def reset_defaults():
    st.session_state["_reset_defaults_pending"] = True


def apply_pending_reset_defaults():
    if st.session_state.get("_reset_defaults_pending", False):
        for key, val in DEFAULT_VALUES.items():
            st.session_state[key] = deepcopy(val)
        st.session_state["_reset_defaults_pending"] = False

        # Invalidate MC results
        st.session_state["_mc_df"] = None
        st.session_state["_mc_stats"] = empty_mc_summary()
        st.session_state["_mc_snapshot_hash"] = None
        st.session_state["_mc_perspective"] = None


def snapshot_from_state() -> dict:
    return {k: deepcopy(st.session_state[k]) for k in SCENARIO_KEYS}


def apply_snapshot(snapshot: dict):
    for k in SCENARIO_KEYS:
        if k in snapshot:
            st.session_state[k] = deepcopy(snapshot[k])


def save_current_scenario(name: str, note: str):
    name = name.strip()
    if not name:
        return False, "Scenario name cannot be blank."

    st.session_state["saved_scenarios"][name] = {
        "snapshot": snapshot_from_state(),
        "note": note.strip(),
    }
    return True, f"Scenario '{name}' saved."


def delete_scenario(name: str):
    if name in st.session_state["saved_scenarios"]:
        del st.session_state["saved_scenarios"][name]
        return True, f"Scenario '{name}' deleted."
    return False, "Scenario not found."


def empty_mc_summary() -> dict:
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


def snapshot_hash(snapshot: dict) -> str:
    payload = json.dumps(snapshot, sort_keys=True, default=str).encode("utf-8")
    return hashlib.md5(payload).hexdigest()


@st.cache_data(show_spinner=False)
def cached_owner_mc(snapshot_hash_key: str, snapshot: dict) -> pd.DataFrame:
    return run_owner_monte_carlo(snapshot)


@st.cache_data(show_spinner=False)
def cached_charterer_mc(snapshot_hash_key: str, snapshot: dict) -> pd.DataFrame:
    return run_charterer_monte_carlo(snapshot)


def run_or_refresh_monte_carlo(snapshot: dict):
    snap_hash = snapshot_hash(snapshot)
    perspective = snapshot["perspective"]

    with st.spinner("Running Monte Carlo..."):
        if perspective.startswith("Ship"):
            mc_df = cached_owner_mc(snap_hash, snapshot)
        else:
            mc_df = cached_charterer_mc(snap_hash, snapshot)

    st.session_state["_mc_df"] = mc_df
    st.session_state["_mc_stats"] = monte_carlo_summary(mc_df)
    st.session_state["_mc_snapshot_hash"] = snap_hash
    st.session_state["_mc_perspective"] = perspective


def risk_results_are_current(snapshot: dict) -> bool:
    return (
        st.session_state.get("_mc_snapshot_hash") == snapshot_hash(snapshot)
        and st.session_state.get("_mc_perspective") == snapshot.get("perspective")
        and st.session_state.get("_mc_df") is not None
    )


def risk_results_available() -> bool:
    return st.session_state.get("_mc_df") is not None


# =========================================================
# SMALL UI HELPERS
# =========================================================


def render_metric_block_owner(owner: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Daily TCE (Before Hire)", f"${owner['tce_before_hire']:,.0f}")
    c2.metric(
        "Net Daily PnL (After Hire)", f"${owner['net_daily_pnl_after_hire']:,.0f}"
    )
    c3.metric("Breakeven Freight", f"${owner['breakeven_freight']:,.2f}/mt")
    c4.metric(
        f"Breakeven {owner['main_fuel_label']} Price",
        f"${owner['breakeven_main_fuel_price_after_hire']:,.0f}/mt",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Breakeven Hire Rate", f"${owner['breakeven_hire_rate']:,.0f}/day")
    c6.metric("Total Voyage Days", f"{owner['total_days']:.2f}")
    c7.metric("Total CO2", f"{owner['total_co2_mt']:,.0f} tCO2")
    c8.metric(
        "Carbon Intensity Proxy", f"{owner['carbon_intensity_g_tnm']:.2f} gCO2/t-nm"
    )


def render_metric_block_charterer(charterer: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Margin", f"${charterer['margin']:,.2f}/mt")
    c2.metric("Landed Cost", f"${charterer['total_landed']:,.2f}/mt")
    c3.metric("Breakeven CFR Index", f"${charterer['breakeven_index_price']:,.2f}/mt")
    c4.metric("Breakeven Freight", f"${charterer['breakeven_freight']:,.2f}/mt")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Breakeven Carbon Tax", f"${charterer['breakeven_carbon_tax']:,.2f}/tCO2")
    c6.metric("Transit Days", f"{charterer['total_v_days']:.2f}")
    c7.metric("Total CO2", f"{charterer['total_co2_mt']:,.0f} tCO2")
    c8.metric(
        "Carbon Intensity Proxy", f"{charterer['carbon_intensity_g_tnm']:.2f} gCO2/t-nm"
    )


def render_mc_summary(mc_stats: dict, perspective: str):
    if perspective.startswith("Ship"):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("MC Mean", format_value(mc_stats["mean"], "usd0"))
        c2.metric("MC P10", format_value(mc_stats["p10"], "usd0"))
        c3.metric("MC P50", format_value(mc_stats["p50"], "usd0"))
        c4.metric("MC P90", format_value(mc_stats["p90"], "usd0"))
        c5.metric("Prob Positive", format_value(mc_stats["prob_positive"], "pct"))
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("MC Mean", format_value(mc_stats["mean"], "usd"))
        c2.metric("MC P10", format_value(mc_stats["p10"], "usd"))
        c3.metric("MC P50", format_value(mc_stats["p50"], "usd"))
        c4.metric("MC P90", format_value(mc_stats["p90"], "usd"))
        c5.metric("Prob Positive", format_value(mc_stats["prob_positive"], "pct"))


# =========================================================
# APP INIT
# =========================================================

initialize_state()
apply_pending_reset_defaults()


# =========================================================
# HEADER
# =========================================================

st.title("🚢 C5 Voyage Economics Simulator")

st.selectbox(
    "Select Simulation Perspective",
    ["Shipowner / Vessel Operator", "Cargo Owner / Charterer (CIF View)"],
    key="perspective",
)

if st.sidebar.button("🔄 Reset to C5 Defaults"):
    reset_defaults()
    st.rerun()

st.sidebar.markdown("---")


# =========================================================
# SIDEBAR INPUTS
# =========================================================

with st.sidebar.expander("📍 Route & Port Specs", expanded=True):
    st.number_input("Laden Distance (nm)", min_value=1.0, key="laden_dist")
    st.number_input("Ballast Distance (nm)", min_value=0.0, key="ballast_dist")
    st.number_input("Cargo Quantity (mt)", min_value=1.0, key="cargo_qty")
    st.slider("Load Rate (mt/day)", 10000, 100000, key="load_rate")
    st.slider("Discharge Rate (mt/day)", 5000, 50000, key="disch_rate")
    st.number_input("Port DAs / Costs (USD)", min_value=0.0, key="port_costs")

with st.sidebar.expander("⚖️ Commercial Terms", expanded=True):
    st.slider("Ocean Freight (USD/mt)", 5.0, 35.0, key="freight_rate")
    st.slider("Total Commissions (%)", 0.0, 10.0, key="comm_pct")

with st.sidebar.expander("📜 Laytime & Charterparty Logic", expanded=True):
    st.selectbox(
        "Laytime Settlement Mode", ["Separate", "Reversible"], key="laytime_mode"
    )

    if st.session_state["laytime_mode"] == "Separate":
        st.number_input(
            "Load Port Demurrage Rate (USD/day)", min_value=0.0, key="dem_rate_load"
        )
        st.number_input(
            "Discharge Port Demurrage Rate (USD/day)",
            min_value=0.0,
            key="dem_rate_disch",
        )
        st.checkbox("Despatch Enabled at Load Port", key="despatch_load_enabled")
        st.checkbox("Despatch Enabled at Discharge Port", key="despatch_disch_enabled")
    else:
        st.number_input(
            "Reversible Demurrage Rate (USD/day)",
            min_value=0.0,
            key="reversible_dem_rate",
        )
        st.checkbox(
            "Despatch Enabled under Reversible Laytime",
            key="reversible_despatch_enabled",
        )

    st.checkbox("Weather Excluded from Laytime", key="weather_excluded")
    st.number_input(
        "Weather Loss at Load Port (days)", min_value=0.0, key="weather_loss_load"
    )
    st.number_input(
        "Weather Loss at Discharge Port (days)", min_value=0.0, key="weather_loss_disch"
    )
    st.checkbox("Count Turn Time", key="count_turn_time")
    st.number_input(
        "Turn Time at Load Port (days)", min_value=0.0, key="turn_time_load"
    )
    st.number_input(
        "Turn Time at Discharge Port (days)", min_value=0.0, key="turn_time_disch"
    )
    st.slider("Despatch Percent of Demurrage (%)", 0.0, 100.0, key="despatch_pct")

if st.session_state["perspective"].startswith("Ship"):
    with st.sidebar.expander("⛽ Vessel, Speed & Hire Specs", expanded=True):
        st.number_input("Daily Hire Rate (USD/day)", min_value=0.0, key="hire_rate")
        st.number_input("Reference Speed (knots)", min_value=1.0, key="ref_speed")
        st.number_input(
            "Reference Main Fuel Consumption (mt/day)", min_value=0.0, key="ref_cons"
        )
        st.number_input(
            "Ballast Consumption Factor", min_value=0.0, key="ballast_cons_factor"
        )
        st.number_input("Port Consumption (mt/day)", min_value=0.0, key="port_cons")
        st.number_input("VLSFO Price (USD/mt)", min_value=0.0, key="vlsfo_price")
        st.checkbox("Scrubber Fitted?", key="has_scrub")
        st.number_input("HSFO Price (USD/mt)", min_value=0.0, key="hsfo_price")
        st.number_input("MGO Price (USD/mt)", min_value=0.0, key="mgo_price")
        st.number_input("Laden Speed (knots)", min_value=1.0, key="laden_speed")
        st.number_input("Ballast Speed (knots)", min_value=1.0, key="ballast_speed")
else:
    with st.sidebar.expander("💰 CIF Build-up & Quality", expanded=True):
        st.number_input(
            "Index Selling Price (CFR China USD/mt)", min_value=0.0, key="china_price"
        )
        st.number_input("Quality Adjustment ($/mt)", key="grade_adj")
        st.number_input("FOB Mine Cost (USD/mt)", min_value=0.0, key="fob_mine")
        st.number_input(
            "Rail & Load Port Logistics (USD/mt)", min_value=0.0, key="rail_handling"
        )
        st.number_input("Insurance Rate (%)", min_value=0.0, key="insurance_pct")
        st.slider("WACC / Interest (%)", 0.0, 20.0, key="wacc")
        st.number_input("Carbon Tax (USD/t CO2)", min_value=0.0, key="carbon_tax")
        st.selectbox(
            "Insurance Basis",
            ["FOB_PLUS_FREIGHT_110", "CIF_110", "MANUAL"],
            key="insurance_basis",
        )
        st.number_input(
            "Manual Insurance Rate (USD/mt)",
            min_value=0.0,
            key="insurance_manual_usd_per_mt",
        )
        st.selectbox(
            "Financing Basis",
            ["FOB_ONLY", "FOB_PLUS_FREIGHT", "FULL_CIF_EX_CARBON"],
            key="financing_basis",
        )
        st.selectbox("Carbon Scope", ["LADEN_ONLY", "FULL_VOYAGE"], key="carbon_scope")
        st.number_input("Transit Speed (knots)", min_value=1.0, key="charter_speed")

with st.sidebar.expander("🌿 Carbon & ESG Assumptions", expanded=False):
    st.number_input(
        "Main Fuel Emission Factor (tCO2/t fuel)", min_value=0.0, key="main_ef"
    )
    st.number_input("MGO Emission Factor (tCO2/t fuel)", min_value=0.0, key="mgo_ef")

st.sidebar.slider("Observed Load Port Days", 0.0, 15.0, key="load_days")
st.sidebar.slider("Observed Discharge Port Days", 0.0, 25.0, key="disch_days")

st.sidebar.markdown("---")

with st.sidebar.expander("🎲 Monte Carlo Controls", expanded=False):
    if st.session_state["perspective"].startswith("Ship"):
        st.number_input(
            "Runs", min_value=200, max_value=20000, step=100, key="mc_owner_runs"
        )
        st.number_input("Random Seed", min_value=0, step=1, key="mc_owner_seed")
        st.slider("Freight Volatility (%)", 0.0, 40.0, key="mc_owner_freight_vol")
        st.slider("Main Fuel Volatility (%)", 0.0, 40.0, key="mc_owner_fuel_vol")
        st.slider("Hire Volatility (%)", 0.0, 40.0, key="mc_owner_hire_vol")
        st.slider("Port Cost Volatility (%)", 0.0, 40.0, key="mc_owner_port_cost_vol")
        st.slider("Speed Volatility (%)", 0.0, 20.0, key="mc_owner_speed_vol")
        st.slider("Load Days Std Dev (days)", 0.0, 3.0, key="mc_owner_load_std")
        st.slider("Discharge Days Std Dev (days)", 0.0, 5.0, key="mc_owner_disch_std")
    else:
        st.number_input(
            "Runs", min_value=200, max_value=20000, step=100, key="mc_char_runs"
        )
        st.number_input("Random Seed", min_value=0, step=1, key="mc_char_seed")
        st.slider("CFR Index Volatility (%)", 0.0, 40.0, key="mc_char_index_vol")
        st.slider("Freight Volatility (%)", 0.0, 40.0, key="mc_char_freight_vol")
        st.slider("Carbon Tax Volatility (%)", 0.0, 60.0, key="mc_char_carb_vol")
        st.slider("FOB Mine Cost Volatility (%)", 0.0, 30.0, key="mc_char_fob_vol")
        st.slider("Rail / Port Cost Volatility (%)", 0.0, 30.0, key="mc_char_rail_vol")
        st.slider("Transit Speed Volatility (%)", 0.0, 20.0, key="mc_char_speed_vol")
        st.slider("Load Days Std Dev (days)", 0.0, 3.0, key="mc_char_load_std")
        st.slider("Discharge Days Std Dev (days)", 0.0, 5.0, key="mc_char_disch_std")

    if st.button("▶️ Run / Refresh Monte Carlo", use_container_width=True):
        snapshot_for_risk = snapshot_from_state()
        errs, _ = validate_inputs(snapshot_for_risk)
        if errs:
            st.sidebar.error("Cannot run risk model until validation errors are fixed.")
        else:
            run_or_refresh_monte_carlo(snapshot_for_risk)

st.sidebar.markdown("---")

with st.sidebar.expander("📁 Scenario Manager", expanded=False):
    st.text_input("Scenario Name", key="scenario_name_input")
    st.text_area("Scenario Note", key="scenario_note_input", height=100)

    c_save, c_delete = st.columns(2)

    if c_save.button("💾 Save"):
        ok, msg = save_current_scenario(
            st.session_state["scenario_name_input"],
            st.session_state["scenario_note_input"],
        )
        (st.success if ok else st.error)(msg)

    saved_names = list(st.session_state["saved_scenarios"].keys())
    selected_delete_name = st.selectbox(
        "Saved Scenarios",
        options=[""] + saved_names,
        index=0,
        key="_scenario_delete_picker",
    )

    if c_delete.button("🗑️ Delete"):
        if selected_delete_name:
            ok, msg = delete_scenario(selected_delete_name)
            (st.success if ok else st.error)(msg)
        else:
            st.error("Select a scenario to delete.")

    st.download_button(
        "⬇️ Export Scenarios JSON",
        data=export_scenarios_json(st.session_state["saved_scenarios"]),
        file_name="c5_scenarios.json",
        mime="application/json",
        use_container_width=True,
    )

    uploaded = st.file_uploader("Import Scenarios JSON", type=["json"])
    overwrite_import = st.checkbox(
        "Overwrite existing scenarios on import", value=False
    )

    if uploaded is not None:
        if st.button("⬆️ Import JSON", use_container_width=True):
            ok, msg, merged = import_scenarios_json(
                uploaded.getvalue(),
                overwrite=overwrite_import,
                existing=st.session_state["saved_scenarios"],
            )
            if ok:
                st.session_state["saved_scenarios"] = merged
                st.success(msg)
            else:
                st.error(msg)


# =========================================================
# VALIDATE / PRE-CALC
# =========================================================

current_snapshot = snapshot_from_state()
errors, warnings = validate_inputs(current_snapshot)

if errors:
    for err in errors:
        st.error(err)
    st.stop()

for warn in warnings:
    st.warning(warn)

lay_shared = calc_advanced_laytime(current_snapshot)

if lay_shared["counted_load"] > lay_shared["allowed_l"] * 1.5:
    st.warning(
        "Counted load-port time materially exceeds allowed laytime. Demurrage exposure is elevated."
    )
if lay_shared["counted_disch"] > lay_shared["allowed_d"] * 1.5:
    st.warning(
        "Counted discharge-port time materially exceeds allowed laytime. Demurrage exposure is elevated."
    )

perspective = st.session_state["perspective"]
owner = calc_shipowner_metrics(current_snapshot)
charterer = calc_charterer_metrics(current_snapshot)

if risk_results_are_current(current_snapshot):
    mc_df = st.session_state["_mc_df"]
    mc_stats = st.session_state["_mc_stats"]
else:
    mc_df = st.session_state.get("_mc_df")
    mc_stats = st.session_state.get("_mc_stats", empty_mc_summary())

risk_is_stale = risk_results_available() and not risk_results_are_current(
    current_snapshot
)
risk_missing = not risk_results_available()

status, tone, decision_bullets = build_decision_summary(
    current_snapshot,
    owner_metrics=owner if perspective.startswith("Ship") else None,
    charter_metrics=charterer if not perspective.startswith("Ship") else None,
    mc_summary=mc_stats,
)

current_metrics_df = current_metrics_dataframe(
    current_snapshot, owner, charterer, mc_stats
)

executive_memo = build_executive_memo(
    current_snapshot,
    owner,
    charterer,
    mc_stats,
    scenario_name=st.session_state.get("scenario_name_input", ""),
    scenario_note=st.session_state.get("scenario_note_input", ""),
)


# =========================================================
# TABS
# =========================================================

tab_exec, tab_main, tab_risk, tab_esg, tab_scen, tab_report = st.tabs(
    [
        "🧠 Executive Summary",
        "📊 Main Simulation",
        "📉 Risk Analysis",
        "🌿 ESG & Carbon",
        "📁 Scenario Comparison",
        "📝 Reporting",
    ]
)


# =========================================================
# EXECUTIVE SUMMARY
# =========================================================

with tab_exec:
    st.subheader("Executive Summary")

    tone_map = {
        "green": "🟢",
        "orange": "🟠",
        "red": "🔴",
    }
    st.markdown(f"### {tone_map.get(tone, '⚪')} Recommendation: **{status}**")

    if risk_missing:
        st.info(
            "Monte Carlo has not been run yet for the current session. Click **Run / Refresh Monte Carlo** in the sidebar to populate stochastic risk outputs."
        )
    elif risk_is_stale:
        st.warning(
            "Monte Carlo results are stale relative to current inputs. Click **Run / Refresh Monte Carlo** in the sidebar to refresh risk outputs."
        )

    st.markdown("#### Key Points")
    for bullet in decision_bullets:
        st.write(f"- {bullet}")

    st.markdown("#### Current Metrics")
    st.dataframe(current_metrics_df, use_container_width=True, hide_index=True)

    if risk_results_available():
        st.markdown("#### Monte Carlo Snapshot")
        render_mc_summary(mc_stats, perspective)


# =========================================================
# MAIN SIMULATION
# =========================================================

with tab_main:
    st.subheader("Main Simulation")

    if perspective.startswith("Ship"):
        render_metric_block_owner(owner)
    else:
        render_metric_block_charterer(charterer)

    st.markdown("---")
    st.subheader("Port Efficiency & Settlement")

    col_p1, col_p2 = st.columns(2)

    gauge_config = {
        "axis": {"range": [None, 15]},
        "bar": {"color": "darkblue"},
        "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75},
    }

    fig_load = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=lay_shared["counted_load"],
            title={"text": "Counted Load Port Time (Days)"},
            delta={
                "reference": lay_shared["allowed_l"],
                "increasing": {"color": "red"},
                "decreasing": {"color": "green"},
            },
            gauge={
                **gauge_config,
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": lay_shared["allowed_l"],
                },
            },
        )
    )
    col_p1.plotly_chart(fig_load, use_container_width=True)

    fig_disch = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=lay_shared["counted_disch"],
            title={"text": "Counted Discharge Port Time (Days)"},
            delta={
                "reference": lay_shared["allowed_d"],
                "increasing": {"color": "red"},
                "decreasing": {"color": "green"},
            },
            gauge={
                **gauge_config,
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": lay_shared["allowed_d"],
                },
            },
        )
    )
    col_p2.plotly_chart(fig_disch, use_container_width=True)

    settlement_df = pd.DataFrame(
        {
            "Port": ["Load (WA)", "Disch (China)"],
            "Allowed": [
                f"{lay_shared['allowed_l']:.2f}",
                f"{lay_shared['allowed_d']:.2f}",
            ],
            "Observed": [
                f"{st.session_state['load_days']:.2f}",
                f"{st.session_state['disch_days']:.2f}",
            ],
            "Counted": [
                f"{lay_shared['counted_load']:.2f}",
                f"{lay_shared['counted_disch']:.2f}",
            ],
            "Settlement Type": [lay_shared["stat_l"], lay_shared["stat_d"]],
            "Settlement": [f"{lay_shared['s_l']:,.2f}", f"{lay_shared['s_d']:,.2f}"],
        }
    )
    st.table(settlement_df)

    with st.expander("ℹ️ Assumptions & Technical Notes", expanded=True):
        st.write(
            """**1. CIF Incoterms:** Seller pays for goods, marine insurance, and ocean freight.
**2. Advanced Laytime:** Supports separate or reversible laytime, optional weather exclusion, optional counted turn time, separate load/discharge demurrage rates, and configurable despatch %.
**3. Counted vs Observed Days:** Settlement uses counted laytime days; fuel and voyage time still use observed port days.
**4. Inventory:** Financing cost is interest applied to the chosen basis during total transit lead time.
**5. Carbon Methodology:** Uses a simplified voyage emissions proxy based on fuel burn and user-supplied emission factors.
**6. Cubic Law:** Sea consumption is scaled with speed using a cubic approximation: consumption ∝ speed³.
**7. ESG Output:** Carbon intensity shown here is an internal decision-support proxy, not a regulatory IMO CII output.
**8. Monte Carlo:** Directional risk tool using independent shocks around current assumptions; not a fully calibrated market risk model.
**9. Reporting Layer:** Executive summary and memo outputs are management-support tools built on current model outputs."""
        )


# =========================================================
# RISK ANALYSIS
# =========================================================

with tab_risk:
    st.subheader("Risk Analysis")

    if risk_missing:
        st.info(
            "No Monte Carlo results yet. Use **Run / Refresh Monte Carlo** in the sidebar."
        )
    elif risk_is_stale:
        st.warning(
            "Displayed Monte Carlo results are stale relative to current inputs. Refresh them from the sidebar."
        )

    sub1, sub2, sub3, sub4 = st.tabs(
        ["Base Sensitivity", "Tornado Chart", "Stress Matrix", "Monte Carlo"]
    )

    with sub1:
        st.markdown("#### Base Sensitivity")
        shock_pct = st.slider(
            "One-at-a-time shock (%)",
            min_value=1,
            max_value=40,
            value=15,
            step=1,
            key="_tornado_shock_pct",
        )
        tornado_df, base_metric, metric_name = build_tornado_data(
            current_snapshot, shock_pct=shock_pct
        )
        st.caption(f"Base {metric_name}: {base_metric:,.2f}")
        st.dataframe(tornado_df, use_container_width=True, hide_index=True)

    with sub2:
        st.markdown("#### Tornado Chart")
        tornado_df, base_metric, metric_name = build_tornado_data(
            current_snapshot, shock_pct=st.session_state["_tornado_shock_pct"]
        )
        tornado_plot_df = tornado_df.copy()

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=tornado_plot_df["Variable"],
                x=tornado_plot_df["Low Delta"],
                orientation="h",
                name=f"-{st.session_state['_tornado_shock_pct']}%",
            )
        )
        fig.add_trace(
            go.Bar(
                y=tornado_plot_df["Variable"],
                x=tornado_plot_df["High Delta"],
                orientation="h",
                name=f"+{st.session_state['_tornado_shock_pct']}%",
            )
        )
        fig.update_layout(
            barmode="overlay",
            xaxis_title=f"Delta vs Base {metric_name}",
            yaxis_title="Variable",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with sub3:
        st.markdown("#### Stress Matrix")
        cfg = get_perspective_config(current_snapshot)
        variable_options = cfg["variables"]

        col1, col2, col3 = st.columns(3)
        x_label = col1.selectbox(
            "X Variable", list(variable_options.keys()), index=0, key="_stress_x_label"
        )
        default_y_idx = 1 if len(variable_options) > 1 else 0
        y_label = col2.selectbox(
            "Y Variable",
            list(variable_options.keys()),
            index=default_y_idx,
            key="_stress_y_label",
        )
        stress_step = col3.selectbox(
            "Shock Grid", options=[5, 10, 15, 20], index=1, key="_stress_step"
        )

        shock_values = np.array(
            [-2 * stress_step, -stress_step, 0, stress_step, 2 * stress_step],
            dtype=float,
        )
        stress_df, stress_metric_name = build_stress_matrix(
            current_snapshot,
            variable_options[x_label],
            variable_options[y_label],
            shock_values,
        )

        heat = go.Figure(
            data=go.Heatmap(
                z=stress_df.values,
                x=stress_df.columns.tolist(),
                y=stress_df.index.tolist(),
                colorbar={"title": stress_metric_name},
            )
        )
        heat.update_layout(
            xaxis_title=f"{x_label} Shock",
            yaxis_title=f"{y_label} Shock",
            height=500,
        )
        st.plotly_chart(heat, use_container_width=True)
        st.dataframe(stress_df, use_container_width=True)

    with sub4:
        st.markdown("#### Monte Carlo")

        if not risk_results_available():
            st.info("Run Monte Carlo from the sidebar to see the distribution.")
        else:
            render_mc_summary(mc_stats, perspective)

            metric_series = pd.to_numeric(mc_df["Metric"], errors="coerce").dropna()
            hist = go.Figure(
                data=[
                    go.Histogram(
                        x=metric_series,
                        nbinsx=50,
                        name="Metric Distribution",
                    )
                ]
            )
            hist.update_layout(
                xaxis_title="Metric",
                yaxis_title="Frequency",
                height=450,
            )
            st.plotly_chart(hist, use_container_width=True)

            st.markdown("#### Raw Simulation Output")
            st.dataframe(mc_df, use_container_width=True, hide_index=True)


# =========================================================
# ESG & CARBON
# =========================================================

with tab_esg:
    st.subheader("ESG Metrics & Carbon")
    st.caption(
        "This tab shows a simplified voyage carbon intensity proxy. It is decision-support only and should not be treated as a regulatory-grade IMO CII calculation."
    )

    if perspective.startswith("Ship"):
        proxy = owner["carbon_intensity_g_tnm"]
        total_co2 = owner["total_co2_mt"]
    else:
        proxy = charterer["carbon_intensity_g_tnm"]
        total_co2 = charterer["total_co2_mt"]

    rating, color = carbon_rating_from_proxy(proxy)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total CO2", f"{total_co2:,.0f} tCO2")
    c2.metric("Carbon Intensity Proxy", f"{proxy:.2f} gCO2/t-nm")
    c3.metric("Carbon Rating Proxy", rating)

    st.markdown("#### Emissions Inputs")
    inputs_df = pd.DataFrame(
        {
            "Input": ["Main Fuel EF", "MGO EF"],
            "Value": [st.session_state["main_ef"], st.session_state["mgo_ef"]],
            "Unit": ["tCO2/t fuel", "tCO2/t fuel"],
        }
    )
    st.dataframe(inputs_df, use_container_width=True, hide_index=True)


# =========================================================
# SCENARIO COMPARISON
# =========================================================

with tab_scen:
    st.subheader("Scenario Comparison")

    saved = st.session_state["saved_scenarios"]
    if not saved:
        st.info("No saved scenarios yet. Save one from the sidebar to compare.")
    else:
        rows = []
        for name, obj in saved.items():
            snapshot = obj["snapshot"]
            note = obj.get("note", "")
            row = build_scenario_metrics(snapshot, note=note)
            row["Scenario"] = name
            rows.append(row)

        scen_df = pd.DataFrame(rows)

        if len(scen_df) > 0:
            first_cols = ["Scenario", "Perspective", "Note"]
            ordered_cols = first_cols + [
                c for c in scen_df.columns if c not in first_cols
            ]
            scen_df = scen_df[ordered_cols]

        st.dataframe(scen_df, use_container_width=True, hide_index=True)

        st.markdown("#### Load Scenario Into Current State")
        scenario_to_load = st.selectbox(
            "Choose Scenario", options=[""] + list(saved.keys()), index=0
        )
        if st.button("Load Selected Scenario"):
            if scenario_to_load:
                apply_snapshot(saved[scenario_to_load]["snapshot"])
                st.success(f"Loaded scenario '{scenario_to_load}'.")
                st.rerun()
            else:
                st.error("Select a scenario first.")

        numeric_cols = numeric_columns(scen_df)
        if numeric_cols:
            chart_metric = st.selectbox(
                "Chart Numeric Metric",
                options=numeric_cols,
                index=0,
                key="_scenario_chart_metric",
            )
            chart = go.Figure(
                data=[
                    go.Bar(
                        x=scen_df["Scenario"],
                        y=scen_df[chart_metric],
                        name=chart_metric,
                    )
                ]
            )
            chart.update_layout(
                xaxis_title="Scenario",
                yaxis_title=chart_metric,
                height=450,
            )
            st.plotly_chart(chart, use_container_width=True)


# =========================================================
# REPORTING
# =========================================================

with tab_report:
    st.subheader("Reporting & Export")

    st.markdown("#### Executive Memo")
    st.code(executive_memo, language="markdown")

    st.download_button(
        "⬇️ Download Executive Memo (.md)",
        data=executive_memo.encode("utf-8"),
        file_name="c5_executive_memo.md",
        mime="text/markdown",
        use_container_width=True,
    )

    st.markdown("#### Current Metrics Export")
    csv_bytes = current_metrics_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Current Metrics CSV",
        data=csv_bytes,
        file_name="c5_current_metrics.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if risk_results_available():
        st.markdown("#### Monte Carlo Export")
        mc_csv = st.session_state["_mc_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Monte Carlo CSV",
            data=mc_csv,
            file_name="c5_monte_carlo.csv",
            mime="text/csv",
            use_container_width=True,
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.caption("C5 Strategic Voyage Hub • decision-support only")
