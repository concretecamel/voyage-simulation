import numpy as np
import pandas as pd

from risk import (
    apply_pct_shock,
    build_stress_matrix,
    build_tornado_data,
    evaluate_target_metric,
    get_perspective_config,
    monte_carlo_summary,
    run_charterer_monte_carlo,
    run_owner_monte_carlo,
    set_pseudo_variable,
)


def test_get_perspective_config_owner(owner_snapshot):
    cfg = get_perspective_config(owner_snapshot)
    assert cfg["metric_key"] == "net_daily_pnl_after_hire"
    assert "Freight Rate" in cfg["variables"]


def test_get_perspective_config_charterer(charterer_snapshot):
    cfg = get_perspective_config(charterer_snapshot)
    assert cfg["metric_key"] == "margin"
    assert "CFR China Index" in cfg["variables"]


def test_set_pseudo_variable_main_fuel_vlsfo_when_no_scrubber(owner_snapshot):
    s = owner_snapshot
    s["has_scrub"] = False

    out = set_pseudo_variable(s, "main_fuel_price", 777)

    assert out["vlsfo_price"] == 777
    assert out["hsfo_price"] == s["hsfo_price"]


def test_set_pseudo_variable_main_fuel_hsfo_when_scrubber(owner_snapshot):
    s = owner_snapshot
    s["has_scrub"] = True

    out = set_pseudo_variable(s, "main_fuel_price", 555)

    assert out["hsfo_price"] == 555
    assert out["vlsfo_price"] == s["vlsfo_price"]


def test_apply_pct_shock_changes_variable(owner_snapshot):
    shocked = apply_pct_shock(owner_snapshot, "freight_rate", 10)
    assert shocked["freight_rate"] == owner_snapshot["freight_rate"] * 1.10


def test_build_tornado_data_returns_sorted_dataframe(owner_snapshot):
    df, base_metric, target_label = build_tornado_data(owner_snapshot, shock_pct=15)

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert "Variable" in df.columns
    assert "Range Width" in df.columns
    assert df["Range Width"].is_monotonic_increasing
    assert np.isfinite(base_metric)
    assert isinstance(target_label, str)


def test_build_stress_matrix_center_equals_base_metric(owner_snapshot):
    df, target_label = build_stress_matrix(
        owner_snapshot,
        var_x_key="freight_rate",
        var_y_key="hire_rate",
        shock_values=np.linspace(-20, 20, 5),
    )

    base_metric, _ = evaluate_target_metric(owner_snapshot)

    assert df.shape == (5, 5)
    # center of 5x5 matrix corresponds to 0% / 0%
    center_val = df.iloc[2, 2]
    assert abs(center_val - base_metric) < 1e-9


def test_owner_monte_carlo_is_reproducible(owner_snapshot):
    s = owner_snapshot.copy()
    s["mc_owner_runs"] = 200
    s["mc_owner_seed"] = 123

    df1 = run_owner_monte_carlo(s)
    df2 = run_owner_monte_carlo(s)

    pd.testing.assert_frame_equal(df1, df2)


def test_charterer_monte_carlo_is_reproducible(charterer_snapshot):
    s = charterer_snapshot.copy()
    s["mc_char_runs"] = 200
    s["mc_char_seed"] = 123

    df1 = run_charterer_monte_carlo(s)
    df2 = run_charterer_monte_carlo(s)

    pd.testing.assert_frame_equal(df1, df2)


def test_owner_monte_carlo_has_expected_columns(owner_snapshot):
    s = owner_snapshot.copy()
    s["mc_owner_runs"] = 100

    df = run_owner_monte_carlo(s)

    expected_cols = {
        "Metric",
        "TCE",
        "CO2",
        "Freight",
        "Main Fuel",
        "Hire",
        "Laden Speed",
        "Ballast Speed",
        "Load Days",
        "Disch Days",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) == 100


def test_charterer_monte_carlo_has_expected_columns(charterer_snapshot):
    s = charterer_snapshot.copy()
    s["mc_char_runs"] = 100

    df = run_charterer_monte_carlo(s)

    expected_cols = {
        "Metric",
        "Landed Cost",
        "CO2",
        "China Index",
        "Freight",
        "Carbon Tax",
        "Transit Speed",
        "Load Days",
        "Disch Days",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) == 100


def test_monte_carlo_summary_known_values():
    df = pd.DataFrame({"Metric": [-10, 0, 10, 20, 30]})
    summary = monte_carlo_summary(df)

    assert summary["mean"] == 10
    assert summary["p50"] == 10
    assert summary["prob_positive"] == 60.0
    assert summary["prob_negative"] == 40.0
    assert np.isfinite(summary["p10"])
    assert np.isfinite(summary["worst_decile_mean"])
