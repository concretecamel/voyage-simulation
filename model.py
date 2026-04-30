import numpy as np
import pandas as pd

# =========================================================
# DEFAULTS
# =========================================================
DEFAULT_VALUES = {
    "perspective": "Shipowner / Vessel Operator",
    # Route / cargo
    "laden_dist": 3540.0,
    "ballast_dist": 3540.0,
    "cargo_qty": 170000.0,
    "load_rate": 90000,
    "disch_rate": 30000,
    "port_costs": 195000.0,
    # Commercial
    "freight_rate": 13.50,
    "comm_pct": 3.75,
    # Laytime / CP logic
    "laytime_mode": "Separate",
    "dem_rate_load": 28000.0,
    "dem_rate_disch": 28000.0,
    "reversible_dem_rate": 28000.0,
    "despatch_pct": 50.0,
    "despatch_load_enabled": True,
    "despatch_disch_enabled": True,
    "reversible_despatch_enabled": True,
    "weather_excluded": True,
    "weather_loss_load": 0.0,
    "weather_loss_disch": 0.0,
    "count_turn_time": False,
    "turn_time_load": 0.0,
    "turn_time_disch": 0.0,
    # Owner vessel economics
    "vlsfo_price": 675.0,
    "hsfo_price": 550.0,
    "mgo_price": 850.0,
    "has_scrub": False,
    "ref_speed": 12.0,
    "ref_cons": 45.0,
    "ballast_cons_factor": 0.90,
    "port_cons": 2.8,
    "hire_rate": 22000.0,
    "laden_speed": 12.0,
    "ballast_speed": 12.5,
    # Charterer / CIF
    "china_price": 115.0,
    "grade_adj": 0.0,
    "fob_mine": 60.0,
    "rail_handling": 12.50,
    "insurance_pct": 5.0,  # % annual premium input
    "insurance_basis": "FOB_PLUS_FREIGHT_110",  # FOB_PLUS_FREIGHT_110 | CIF_110 | MANUAL
    "insurance_manual_usd_per_mt": 0.0,
    "wacc": 6.0,
    "financing_basis": "FOB_PLUS_FREIGHT",  # FOB_ONLY | FOB_PLUS_FREIGHT | FULL_CIF_EX_CARBON
    "carbon_tax": 80.0,
    "carbon_scope": "FULL_VOYAGE",  # LADEN_ONLY | FULL_VOYAGE
    "charter_speed": 12.5,
    # Port timing (gross observed)
    "load_days": 2.8,
    "disch_days": 5.6,
    # Carbon / ESG assumptions
    "main_ef": 3.114,
    "mgo_ef": 3.206,
    # Monte Carlo defaults - owner
    "mc_owner_runs": 2000,
    "mc_owner_seed": 42,
    "mc_owner_freight_vol": 10.0,
    "mc_owner_fuel_vol": 15.0,
    "mc_owner_hire_vol": 10.0,
    "mc_owner_port_cost_vol": 10.0,
    "mc_owner_speed_vol": 5.0,
    "mc_owner_load_std": 0.6,
    "mc_owner_disch_std": 1.0,
    # Monte Carlo defaults - charterer
    "mc_char_runs": 2000,
    "mc_char_seed": 42,
    "mc_char_index_vol": 10.0,
    "mc_char_freight_vol": 10.0,
    "mc_char_carb_vol": 20.0,
    "mc_char_fob_vol": 8.0,
    "mc_char_rail_vol": 8.0,
    "mc_char_speed_vol": 5.0,
    "mc_char_load_std": 0.6,
    "mc_char_disch_std": 1.0,
}

SCENARIO_KEYS = list(DEFAULT_VALUES.keys())

VALID_INSURANCE_BASIS = {"FOB_PLUS_FREIGHT_110", "CIF_110", "MANUAL"}
VALID_FINANCING_BASIS = {"FOB_ONLY", "FOB_PLUS_FREIGHT", "FULL_CIF_EX_CARBON"}
VALID_CARBON_SCOPE = {"LADEN_ONLY", "FULL_VOYAGE"}


# =========================================================
# CORE UTILITIES
# =========================================================
def sea_days(distance_nm, speed_knots):
    if speed_knots <= 0:
        return 0.0
    return distance_nm / (speed_knots * 24.0)


def daily_cons_at_speed(speed_knots, ref_speed_knots, ref_cons_mt_day, factor=1.0):
    if ref_speed_knots <= 0:
        return 0.0
    return ref_cons_mt_day * factor * (speed_knots / ref_speed_knots) ** 3


# =========================================================
# VALIDATION
# =========================================================
def validate_inputs(snapshot):
    errors = []
    warnings = []

    # Hard validation
    if snapshot["cargo_qty"] <= 0:
        errors.append("Cargo quantity must be greater than 0 mt.")
    if snapshot["laden_dist"] <= 0:
        errors.append("Laden distance must be greater than 0 nm.")
    if snapshot["load_rate"] <= 0 or snapshot["disch_rate"] <= 0:
        errors.append("Load and discharge rates must be greater than 0.")
    if snapshot["ref_speed"] <= 0:
        errors.append("Reference speed must be greater than 0.")
    if snapshot["laden_speed"] <= 0:
        errors.append("Laden speed must be greater than 0.")
    if snapshot["ballast_speed"] <= 0:
        errors.append("Ballast speed must be greater than 0.")
    if snapshot["charter_speed"] <= 0:
        errors.append("Charter transit speed must be greater than 0.")
    if snapshot["ref_cons"] < 0 or snapshot["port_cons"] < 0:
        errors.append("Fuel consumption values cannot be negative.")
    if snapshot["ballast_cons_factor"] < 0:
        errors.append("Ballast consumption factor cannot be negative.")
    if snapshot["main_ef"] < 0 or snapshot["mgo_ef"] < 0:
        errors.append("Emission factors cannot be negative.")
    if snapshot["insurance_pct"] < 0:
        errors.append("Insurance rate cannot be negative.")
    if snapshot["despatch_pct"] < 0 or snapshot["despatch_pct"] > 100:
        errors.append("Despatch % must be between 0 and 100.")
    if snapshot["weather_loss_load"] < 0 or snapshot["weather_loss_disch"] < 0:
        errors.append("Weather loss days cannot be negative.")
    if snapshot["turn_time_load"] < 0 or snapshot["turn_time_disch"] < 0:
        errors.append("Turn time days cannot be negative.")
    if snapshot["insurance_basis"] not in VALID_INSURANCE_BASIS:
        errors.append(
            f"Insurance basis must be one of: {', '.join(sorted(VALID_INSURANCE_BASIS))}."
        )
    if snapshot["financing_basis"] not in VALID_FINANCING_BASIS:
        errors.append(
            f"Financing basis must be one of: {', '.join(sorted(VALID_FINANCING_BASIS))}."
        )
    if snapshot["carbon_scope"] not in VALID_CARBON_SCOPE:
        errors.append(
            f"Carbon scope must be one of: {', '.join(sorted(VALID_CARBON_SCOPE))}."
        )

    # Guard against impossible CIF insurance math
    if snapshot["insurance_basis"] == "CIF_110":
        insur_rate = snapshot["insurance_pct"] / 100.0
        if 1 - 1.10 * insur_rate <= 0:
            errors.append(
                "Insurance Rate (%) is too high for CIF_110 basis; denominator becomes non-positive."
            )

    # Soft warnings
    cargo = snapshot["cargo_qty"]
    if cargo < 100000 or cargo > 220000:
        warnings.append(
            "Cargo quantity sits outside a typical Capesize C5 operating range; check if this is intentional."
        )

    if snapshot["laden_speed"] < 10.5 or snapshot["laden_speed"] > 14.5:
        warnings.append(
            "Laden speed is outside a common commercial operating band; economics may be sensitive."
        )

    if snapshot["ballast_speed"] < 10.5 or snapshot["ballast_speed"] > 15.5:
        warnings.append(
            "Ballast speed is outside a common commercial operating band; check if this is intentional."
        )

    if snapshot["ballast_cons_factor"] > 1.0:
        warnings.append(
            "Ballast consumption factor is above 1.0, meaning ballast daily consumption exceeds laden daily consumption."
        )

    if snapshot["port_costs"] > 400000:
        warnings.append(
            "Port costs look high versus the baseline assumption; verify DA and agency inputs."
        )

    if snapshot["insurance_pct"] > 10:
        warnings.append(
            "Insurance % looks high for a standard CIF build-up; verify whether this is intentional."
        )

    return errors, warnings


# =========================================================
# ADVANCED LAYTIME
# =========================================================
def calc_advanced_laytime(snapshot):
    cargo_qty = snapshot["cargo_qty"]
    load_rate = snapshot["load_rate"]
    disch_rate = snapshot["disch_rate"]

    load_days = snapshot["load_days"]
    disch_days = snapshot["disch_days"]

    allowed_l = cargo_qty / load_rate if load_rate else 0.0
    allowed_d = cargo_qty / disch_rate if disch_rate else 0.0

    weather_excluded = snapshot["weather_excluded"]
    count_turn_time = snapshot["count_turn_time"]

    weather_load = snapshot["weather_loss_load"] if weather_excluded else 0.0
    weather_disch = snapshot["weather_loss_disch"] if weather_excluded else 0.0

    turn_load = snapshot["turn_time_load"] if count_turn_time else 0.0
    turn_disch = snapshot["turn_time_disch"] if count_turn_time else 0.0

    counted_load = max(0.0, load_days + turn_load - weather_load)
    counted_disch = max(0.0, disch_days + turn_disch - weather_disch)

    laytime_mode = snapshot["laytime_mode"]
    despatch_frac = snapshot["despatch_pct"] / 100.0

    if laytime_mode == "Separate":
        diff_l = counted_load - allowed_l
        diff_d = counted_disch - allowed_d

        if diff_l > 0:
            s_l = diff_l * snapshot["dem_rate_load"]
            stat_l = "Demurrage"
        else:
            if snapshot["despatch_load_enabled"]:
                s_l = diff_l * snapshot["dem_rate_load"] * despatch_frac
                stat_l = "Despatch"
            else:
                s_l = 0.0
                stat_l = "No Despatch"

        if diff_d > 0:
            s_d = diff_d * snapshot["dem_rate_disch"]
            stat_d = "Demurrage"
        else:
            if snapshot["despatch_disch_enabled"]:
                s_d = diff_d * snapshot["dem_rate_disch"] * despatch_frac
                stat_d = "Despatch"
            else:
                s_d = 0.0
                stat_d = "No Despatch"

        s_total = s_l + s_d
        allowed_total = allowed_l + allowed_d
        counted_total = counted_load + counted_disch

    else:
        allowed_total = allowed_l + allowed_d
        counted_total = counted_load + counted_disch
        diff_total = counted_total - allowed_total
        rev_rate = snapshot["reversible_dem_rate"]

        if diff_total > 0:
            s_total = diff_total * rev_rate
            total_status = "Demurrage"
        else:
            if snapshot["reversible_despatch_enabled"]:
                s_total = diff_total * rev_rate * despatch_frac
                total_status = "Despatch"
            else:
                s_total = 0.0
                total_status = "No Despatch"

        total_counted = max(counted_total, 1e-9)
        alloc_load = counted_load / total_counted
        alloc_disch = counted_disch / total_counted

        s_l = s_total * alloc_load
        s_d = s_total * alloc_disch
        stat_l = f"{total_status} (Reversible)"
        stat_d = f"{total_status} (Reversible)"

    s_total_mt = s_total / cargo_qty if cargo_qty > 0 else np.nan

    return {
        "allowed_l": allowed_l,
        "allowed_d": allowed_d,
        "counted_load": counted_load,
        "counted_disch": counted_disch,
        "s_l": s_l,
        "s_d": s_d,
        "stat_l": stat_l,
        "stat_d": stat_d,
        "s_total": s_total,
        "s_total_mt": s_total_mt,
        "allowed_total": allowed_total,
        "counted_total": counted_total,
    }


# =========================================================
# SHIPOWNER ECONOMICS (UNCHANGED STRUCTURE)
# =========================================================
def calc_shipowner_metrics(
    snapshot, laden_speed=None, ballast_speed=None, fuel_price_override=None
):
    cargo_qty = snapshot["cargo_qty"]
    laden_dist = snapshot["laden_dist"]
    ballast_dist = snapshot["ballast_dist"]
    port_costs = snapshot["port_costs"]

    freight_rate = snapshot["freight_rate"]
    comm_pct = snapshot["comm_pct"] / 100.0

    vlsfo_p = snapshot["vlsfo_price"]
    hsfo_p = snapshot["hsfo_price"]
    mgo_p = snapshot["mgo_price"]
    has_scrub = snapshot["has_scrub"]

    ref_speed = snapshot["ref_speed"]
    ref_cons = snapshot["ref_cons"]
    ballast_cons_factor = snapshot["ballast_cons_factor"]
    port_cons = snapshot["port_cons"]
    hire_rate = snapshot["hire_rate"]

    load_days = snapshot["load_days"]
    disch_days = snapshot["disch_days"]

    main_ef = snapshot["main_ef"]
    mgo_ef = snapshot["mgo_ef"]

    lay = calc_advanced_laytime(snapshot)

    if laden_speed is None:
        laden_speed = snapshot["laden_speed"]
    if ballast_speed is None:
        ballast_speed = snapshot["ballast_speed"]

    main_fuel_price = hsfo_p if has_scrub else vlsfo_p
    if fuel_price_override is not None:
        main_fuel_price = fuel_price_override

    main_fuel_label = "HSFO" if has_scrub else "VLSFO"

    laden_days = sea_days(laden_dist, laden_speed)
    ballast_days = sea_days(ballast_dist, ballast_speed)
    total_days = laden_days + ballast_days + load_days + disch_days

    laden_cons_day = daily_cons_at_speed(laden_speed, ref_speed, ref_cons, factor=1.0)
    ballast_cons_day = daily_cons_at_speed(
        ballast_speed, ref_speed, ref_cons, factor=ballast_cons_factor
    )

    sea_fuel_laden_mt = laden_days * laden_cons_day
    sea_fuel_ballast_mt = ballast_days * ballast_cons_day
    sea_fuel_total_mt = sea_fuel_laden_mt + sea_fuel_ballast_mt

    port_fuel_mt = (load_days + disch_days) * port_cons

    sea_fuel_cost = sea_fuel_total_mt * main_fuel_price
    port_fuel_cost = port_fuel_mt * mgo_p
    fuel_exp = sea_fuel_cost + port_fuel_cost

    gross_freight = cargo_qty * freight_rate
    comm_exp = gross_freight * comm_pct

    voyage_result_before_hire = (
        (gross_freight + lay["s_total"]) - fuel_exp - port_costs - comm_exp
    )
    tce_before_hire = (
        voyage_result_before_hire / total_days if total_days > 0 else np.nan
    )
    net_daily_pnl_after_hire = (
        tce_before_hire - hire_rate if not pd.isna(tce_before_hire) else np.nan
    )

    breakeven_freight = (
        (fuel_exp + port_costs - lay["s_total"]) / (cargo_qty * (1 - comm_pct))
        if cargo_qty > 0 and (1 - comm_pct) > 0
        else np.nan
    )

    total_co2_mt = (sea_fuel_total_mt * main_ef) + (port_fuel_mt * mgo_ef)
    co2_per_cargo_mt = total_co2_mt / cargo_qty if cargo_qty > 0 else np.nan

    carbon_intensity_g_tnm = (
        (total_co2_mt * 1_000_000.0) / (cargo_qty * laden_dist)
        if cargo_qty > 0 and laden_dist > 0
        else np.nan
    )

    numerator_fuel_be = (
        gross_freight
        + lay["s_total"]
        - port_costs
        - comm_exp
        - port_fuel_cost
        - (hire_rate * total_days)
    )
    breakeven_main_fuel_price_after_hire = (
        numerator_fuel_be / sea_fuel_total_mt if sea_fuel_total_mt > 0 else np.nan
    )

    breakeven_hire_rate = tce_before_hire

    return {
        "main_fuel_label": main_fuel_label,
        "main_fuel_price": main_fuel_price,
        "laden_days": laden_days,
        "ballast_days": ballast_days,
        "total_days": total_days,
        "laden_cons_day": laden_cons_day,
        "ballast_cons_day": ballast_cons_day,
        "sea_fuel_laden_mt": sea_fuel_laden_mt,
        "sea_fuel_ballast_mt": sea_fuel_ballast_mt,
        "sea_fuel_total_mt": sea_fuel_total_mt,
        "port_fuel_mt": port_fuel_mt,
        "sea_fuel_cost": sea_fuel_cost,
        "port_fuel_cost": port_fuel_cost,
        "fuel_exp": fuel_exp,
        "gross_freight": gross_freight,
        "comm_exp": comm_exp,
        "voyage_result_before_hire": voyage_result_before_hire,
        "tce_before_hire": tce_before_hire,
        "net_daily_pnl_after_hire": net_daily_pnl_after_hire,
        "breakeven_freight": breakeven_freight,
        "breakeven_main_fuel_price_after_hire": breakeven_main_fuel_price_after_hire,
        "breakeven_hire_rate": breakeven_hire_rate,
        "total_co2_mt": total_co2_mt,
        "co2_per_cargo_mt": co2_per_cargo_mt,
        "carbon_intensity_g_tnm": carbon_intensity_g_tnm,
        **lay,
    }


# =========================================================
# CARGO OWNER / CHARTERER (IMPROVED BUSINESS LOGIC)
# =========================================================
def _insurance_components(snapshot, fob_port, freight_rate):
    """
    Returns:
      insurance_cost_current: current insurance cost at current freight
      insurance_const: fixed portion of insurance wrt freight
      insurance_coeff: coefficient on freight in insurance formula
    """
    insur_rate = snapshot["insurance_pct"] / 100.0
    basis = snapshot["insurance_basis"]
    manual = snapshot["insurance_manual_usd_per_mt"]

    if basis == "MANUAL":
        insurance_const = manual
        insurance_coeff = 0.0
        insurance_cost_current = manual

    elif basis == "FOB_PLUS_FREIGHT_110":
        a = 1.10 * insur_rate
        insurance_const = a * fob_port
        insurance_coeff = a
        insurance_cost_current = insurance_const + insurance_coeff * freight_rate

    elif basis == "CIF_110":
        # insurance = 1.10 * rate * CIF
        # CIF = FOB + freight + insurance
        # => insurance = b * (FOB + freight), where b = a / (1 - a), a = 1.10*rate
        a = 1.10 * insur_rate
        denom = max(1e-9, 1 - a)
        b = a / denom
        insurance_const = b * fob_port
        insurance_coeff = b
        insurance_cost_current = insurance_const + insurance_coeff * freight_rate

    else:
        raise ValueError("Unknown insurance basis")

    return insurance_cost_current, insurance_const, insurance_coeff


def _financing_components(
    snapshot,
    fob_port,
    freight_rate,
    cif_price,
    insurance_const,
    insurance_coeff,
    total_v_days,
):
    """
    Returns:
      inventory_cost_current
      inventory_const
      inventory_coeff  (coefficient on freight)
    """
    wacc_daily = (snapshot["wacc"] / 100.0) / 365.0
    basis = snapshot["financing_basis"]

    if basis == "FOB_ONLY":
        finance_base_current = fob_port
        inventory_const = wacc_daily * total_v_days * fob_port
        inventory_coeff = 0.0

    elif basis == "FOB_PLUS_FREIGHT":
        finance_base_current = fob_port + freight_rate
        inventory_const = wacc_daily * total_v_days * fob_port
        inventory_coeff = wacc_daily * total_v_days * 1.0

    elif basis == "FULL_CIF_EX_CARBON":
        finance_base_current = cif_price
        # CIF = (fob_port + insurance_const) + (1 + insurance_coeff) * freight
        inventory_const = wacc_daily * total_v_days * (fob_port + insurance_const)
        inventory_coeff = wacc_daily * total_v_days * (1.0 + insurance_coeff)

    else:
        raise ValueError("Unknown financing basis")

    inventory_cost_current = wacc_daily * total_v_days * finance_base_current
    return inventory_cost_current, inventory_const, inventory_coeff


def calc_charterer_metrics(snapshot, speed_override=None):
    """
    Improved cargo-owner / charterer economics with:
    - explicit insurance basis
    - explicit financing basis
    - explicit carbon scope
    - unified margin-zero break-even logic
    """
    cargo_qty = snapshot["cargo_qty"]
    laden_dist = snapshot["laden_dist"]
    freight_rate = snapshot["freight_rate"]

    china_p = snapshot["china_price"]
    grade_adj = snapshot["grade_adj"]
    fob_mine = snapshot["fob_mine"]
    rail_port = snapshot["rail_handling"]
    carb_tax = snapshot["carbon_tax"]

    ref_speed = snapshot["ref_speed"]
    ref_cons = snapshot["ref_cons"]
    port_cons = snapshot["port_cons"]
    main_ef = snapshot["main_ef"]
    mgo_ef = snapshot["mgo_ef"]

    load_days = snapshot["load_days"]
    disch_days = snapshot["disch_days"]

    carbon_scope = snapshot["carbon_scope"]

    lay = calc_advanced_laytime(snapshot)
    speed = snapshot["charter_speed"] if speed_override is None else speed_override

    # -----------------------------
    # Core supply chain value
    # -----------------------------
    fob_port = fob_mine + rail_port

    # -----------------------------
    # Insurance
    # -----------------------------
    insurance_cost, insurance_const, insurance_coeff = _insurance_components(
        snapshot, fob_port, freight_rate
    )

    cif_price = fob_port + freight_rate + insurance_cost

    # -----------------------------
    # Voyage timing
    # -----------------------------
    sea_days_laden = sea_days(laden_dist, speed)
    total_v_days = sea_days_laden + load_days + disch_days

    # -----------------------------
    # Financing / inventory
    # -----------------------------
    inv_mt, inv_const, inv_coeff = _financing_components(
        snapshot,
        fob_port=fob_port,
        freight_rate=freight_rate,
        cif_price=cif_price,
        insurance_const=insurance_const,
        insurance_coeff=insurance_coeff,
        total_v_days=total_v_days,
    )

    # -----------------------------
    # Fuel and carbon
    # -----------------------------
    sea_cons_day = daily_cons_at_speed(speed, ref_speed, ref_cons, factor=1.0)
    sea_fuel_mt = sea_days_laden * sea_cons_day
    port_fuel_mt = (load_days + disch_days) * port_cons

    if carbon_scope == "LADEN_ONLY":
        total_co2_mt = sea_fuel_mt * main_ef
    elif carbon_scope == "FULL_VOYAGE":
        total_co2_mt = (sea_fuel_mt * main_ef) + (port_fuel_mt * mgo_ef)
    else:
        raise ValueError("Unknown carbon scope")

    c_cost_mt = (total_co2_mt * carb_tax) / cargo_qty if cargo_qty > 0 else np.nan

    # -----------------------------
    # Price realization
    # -----------------------------
    realized_price = china_p + grade_adj

    # -----------------------------
    # Total landed cost and margin
    # -----------------------------
    total_landed = cif_price + lay["s_total_mt"] + inv_mt + c_cost_mt
    margin = realized_price - total_landed

    # -----------------------------
    # Break-evens (all on margin = 0 basis)
    # -----------------------------
    breakeven_index_price = total_landed - grade_adj

    fixed_costs_ex_freight = (
        fob_port + insurance_const + inv_const + lay["s_total_mt"] + c_cost_mt
    )
    variable_freight_coeff = 1.0 + insurance_coeff + inv_coeff

    breakeven_freight = (
        (realized_price - fixed_costs_ex_freight) / variable_freight_coeff
        if variable_freight_coeff != 0
        else np.nan
    )

    non_carbon_costs = cif_price + lay["s_total_mt"] + inv_mt
    breakeven_carbon_tax = (
        ((realized_price - non_carbon_costs) * cargo_qty) / total_co2_mt
        if total_co2_mt > 0 and cargo_qty > 0
        else np.nan
    )

    # -----------------------------
    # Internal carbon intensity proxy
    # -----------------------------
    carbon_intensity_g_tnm = (
        (total_co2_mt * 1_000_000.0) / (cargo_qty * laden_dist)
        if cargo_qty > 0 and laden_dist > 0
        else np.nan
    )

    return {
        "speed": speed,
        "fob_port": fob_port,
        "insur_cost": insurance_cost,
        "cif_price": cif_price,
        "sea_days_laden": sea_days_laden,
        "total_v_days": total_v_days,
        "inv_mt": inv_mt,
        "sea_cons_day": sea_cons_day,
        "sea_fuel_mt": sea_fuel_mt,
        "port_fuel_mt": port_fuel_mt,
        "total_co2_mt": total_co2_mt,
        "c_cost_mt": c_cost_mt,
        "realized_price": realized_price,
        "total_landed": total_landed,
        "margin": margin,
        "carbon_intensity_g_tnm": carbon_intensity_g_tnm,
        "breakeven_index_price": breakeven_index_price,
        "breakeven_freight": breakeven_freight,
        "breakeven_carbon_tax": breakeven_carbon_tax,
        # helpful diagnostics
        "insurance_const": insurance_const,
        "insurance_coeff": insurance_coeff,
        "inv_const": inv_const,
        "inv_coeff": inv_coeff,
        "freight_variable_coeff": variable_freight_coeff,
        **lay,
    }


# =========================================================
# ESG RATING HELPER
# =========================================================
def carbon_rating_from_proxy(proxy_g_tnm):
    if pd.isna(proxy_g_tnm):
        return "N/A", "gray"
    if proxy_g_tnm < 3.0:
        return "A (Excellent)", "green"
    elif proxy_g_tnm < 4.0:
        return "B (Good)", "blue"
    elif proxy_g_tnm < 5.0:
        return "C (Standard)", "orange"
    return "D/E (At Risk)", "red"
