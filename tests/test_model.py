import math

import numpy as np
import pandas as pd

from model import (
    calc_advanced_laytime,
    calc_charterer_metrics,
    calc_shipowner_metrics,
    carbon_rating_from_proxy,
    daily_cons_at_speed,
    sea_days,
    validate_inputs,
)


def test_validate_inputs_baseline_has_no_errors(base_snapshot):
    errors, warnings = validate_inputs(base_snapshot)
    assert errors == []
    assert isinstance(warnings, list)


def test_validate_inputs_rejects_invalid_values(base_snapshot):
    s = base_snapshot
    s["cargo_qty"] = 0
    s["insurance_pct"] = -1
    s["despatch_pct"] = 120

    errors, warnings = validate_inputs(s)

    assert "Cargo quantity must be greater than 0 mt." in errors
    assert "Insurance rate cannot be negative." in errors
    assert "Despatch % must be between 0 and 100." in errors


def test_sea_days_basic():
    # 240 nm at 10 kn = 1 day
    assert sea_days(240, 10) == 1.0


def test_daily_cons_cubic_law():
    # Doubling speed from ref doubles by cube => 8x consumption
    ref_speed = 10
    ref_cons = 20
    assert daily_cons_at_speed(20, ref_speed, ref_cons) == 160.0


def test_calc_advanced_laytime_separate_mode_demurrage_and_despatch(base_snapshot):
    s = base_snapshot
    s["laytime_mode"] = "Separate"
    s["cargo_qty"] = 100000
    s["load_rate"] = 50000  # allowed load = 2.0
    s["disch_rate"] = 25000  # allowed disch = 4.0
    s["load_days"] = 3.0  # 1 day demurrage
    s["disch_days"] = 3.0  # 1 day saved => despatch
    s["dem_rate_load"] = 20000
    s["dem_rate_disch"] = 30000
    s["despatch_pct"] = 50.0
    s["weather_excluded"] = False
    s["count_turn_time"] = False

    out = calc_advanced_laytime(s)

    assert out["allowed_l"] == 2.0
    assert out["allowed_d"] == 4.0
    assert out["counted_load"] == 3.0
    assert out["counted_disch"] == 3.0
    assert out["s_l"] == 20000.0  # 1 day demurrage at load
    assert out["s_d"] == -15000.0  # 1 day despatch at 50% of 30000
    assert out["s_total"] == 5000.0
    assert out["stat_l"] == "Demurrage"
    assert out["stat_d"] == "Despatch"


def test_calc_advanced_laytime_reversible_mode(base_snapshot):
    s = base_snapshot
    s["laytime_mode"] = "Reversible"
    s["cargo_qty"] = 100000
    s["load_rate"] = 50000  # 2.0 allowed
    s["disch_rate"] = 25000  # 4.0 allowed
    s["load_days"] = 4.0
    s["disch_days"] = 3.0
    s["weather_excluded"] = False
    s["count_turn_time"] = False
    s["reversible_dem_rate"] = 10000.0
    s["despatch_pct"] = 50.0

    # allowed total = 6.0, counted total = 7.0 => +1 day demurrage
    out = calc_advanced_laytime(s)

    assert out["allowed_total"] == 6.0
    assert out["counted_total"] == 7.0
    assert out["s_total"] == 10000.0
    assert "Reversible" in out["stat_l"]
    assert "Reversible" in out["stat_d"]


def test_calc_advanced_laytime_weather_and_turn_time(base_snapshot):
    s = base_snapshot
    s["laytime_mode"] = "Separate"
    s["weather_excluded"] = True
    s["count_turn_time"] = True
    s["load_days"] = 5.0
    s["disch_days"] = 6.0
    s["weather_loss_load"] = 1.0
    s["weather_loss_disch"] = 0.5
    s["turn_time_load"] = 0.25
    s["turn_time_disch"] = 0.75

    out = calc_advanced_laytime(s)

    assert out["counted_load"] == 4.25  # 5 + 0.25 - 1.0
    assert out["counted_disch"] == 6.25  # 6 + 0.75 - 0.5


def test_calc_shipowner_metrics_baseline_sanity(owner_snapshot):
    out = calc_shipowner_metrics(owner_snapshot)

    assert out["main_fuel_label"] == "VLSFO"
    assert (
        out["gross_freight"]
        == owner_snapshot["cargo_qty"] * owner_snapshot["freight_rate"]
    )
    assert out["total_days"] > 0
    assert out["fuel_exp"] > 0
    assert out["total_co2_mt"] > 0
    assert np.isfinite(out["tce_before_hire"])
    assert np.isfinite(out["net_daily_pnl_after_hire"])


def test_calc_shipowner_metrics_scrubber_switches_to_hsfo(owner_snapshot):
    s = owner_snapshot
    s["has_scrub"] = True
    s["hsfo_price"] = 500
    s["vlsfo_price"] = 700

    out = calc_shipowner_metrics(s)

    assert out["main_fuel_label"] == "HSFO"
    assert out["main_fuel_price"] == 500


def test_shipowner_breakeven_freight_drives_voyage_result_to_zero(owner_snapshot):
    base = calc_shipowner_metrics(owner_snapshot)
    be = base["breakeven_freight"]

    s = owner_snapshot.copy()
    s["freight_rate"] = float(be)

    out = calc_shipowner_metrics(s)

    assert abs(out["voyage_result_before_hire"]) < 1e-6


def test_calc_charterer_metrics_baseline_sanity(charterer_snapshot):
    out = calc_charterer_metrics(charterer_snapshot)

    assert (
        out["fob_port"]
        == charterer_snapshot["fob_mine"] + charterer_snapshot["rail_handling"]
    )
    assert out["total_landed"] > 0
    assert out["total_co2_mt"] > 0
    assert np.isfinite(out["margin"])
    assert np.isfinite(out["breakeven_index_price"])


def test_charterer_total_landed_reconciles(charterer_snapshot):
    out = calc_charterer_metrics(charterer_snapshot)

    expected = out["cif_price"] + out["s_total_mt"] + out["inv_mt"] + out["c_cost_mt"]
    assert abs(out["total_landed"] - expected) < 1e-9


def test_charterer_breakeven_freight_drives_margin_to_zero(charterer_snapshot):
    base = calc_charterer_metrics(charterer_snapshot)
    be = base["breakeven_freight"]

    s = charterer_snapshot.copy()
    s["freight_rate"] = float(be)

    out = calc_charterer_metrics(s)

    assert abs(out["margin"]) < 1e-6


def test_carbon_rating_bands():
    assert carbon_rating_from_proxy(2.5)[0].startswith("A")
    assert carbon_rating_from_proxy(3.5)[0].startswith("B")
    assert carbon_rating_from_proxy(4.5)[0].startswith("C")
    assert carbon_rating_from_proxy(5.5)[0].startswith("D/E")
    assert carbon_rating_from_proxy(np.nan)[0] == "N/A"
