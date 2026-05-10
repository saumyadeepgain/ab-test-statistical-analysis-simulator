"""
Pre-Experiment Design: Sample Size, Power Analysis, and Test Duration Engine.
Provides analytical formulas and statsmodels cross-validation for experiment planning.
"""

from typing import Dict, List, Optional, Tuple, Union
import math
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower, TTestIndPower
import statsmodels.stats.proportion as sm_prop


def calculate_sample_size_proportion(
    baseline_p: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
    is_relative: bool = True,
) -> Dict[str, Union[int, float]]:
    """
    Calculates the required sample size per variant for a two-proportion test.
    
    Parameters
    ----------
    baseline_p : float
        Current baseline conversion rate (e.g., 0.10 for 10%).
    mde : float
        Minimum Detectable Effect (e.g., 0.15 for 15% relative lift, or 0.015 for 1.5pp absolute lift).
    alpha : float, default=0.05
        Significance level (Type I error rate).
    power : float, default=0.80
        Desired statistical power (1 - Type II error rate, beta).
    alternative : str, default='two-sided'
        Hypothesis direction ('two-sided' or 'one-sided').
    is_relative : bool, default=True
        Whether MDE is relative to baseline_p or absolute percentage points.
        
    Returns
    -------
    dict
        Dictionary containing sample size per variant, total sample size,
        treatment rate, effect size (Cohen's h), and statsmodels cross-check.
    """
    if not (0 < baseline_p < 1):
        raise ValueError("baseline_p must be between 0 and 1.")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1.")
    if not (0 < power < 1):
        raise ValueError("power must be between 0 and 1.")

    p1 = baseline_p
    if is_relative:
        p2 = p1 * (1.0 + mde)
        abs_diff = abs(p2 - p1)
    else:
        p2 = p1 + mde
        abs_diff = abs(mde)

    if not (0 < p2 < 1):
        raise ValueError(f"Resulting treatment rate p2={p2:.4f} is outside (0, 1). Adjust MDE.")
    if abs_diff < 1e-7:
        raise ValueError("MDE cannot be zero.")

    # Critical values for standard normal
    z_alpha = stats.norm.ppf(1 - alpha / 2) if alternative == "two-sided" else stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)

    # Standard formula using pooled variance for H0 and unpooled for H1
    p_bar = (p1 + p2) / 2.0
    numerator = (
        z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    denominator = (p2 - p1) ** 2
    n_analytical = math.ceil(numerator / denominator)

    # Cross-validation using Cohen's h with statsmodels
    cohen_h = 2 * (math.asin(math.sqrt(p2)) - math.asin(math.sqrt(p1)))
    power_analysis = NormalIndPower()
    sm_ratio = 1.0
    n_statsmodels = math.ceil(
        power_analysis.solve_power(
            effect_size=abs(cohen_h),
            alpha=alpha,
            power=power,
            ratio=sm_ratio,
            alternative=alternative,
        )
    )

    return {
        "baseline_rate": p1,
        "treatment_rate": p2,
        "absolute_lift": p2 - p1,
        "relative_lift": (p2 - p1) / p1,
        "cohen_h": cohen_h,
        "sample_size_per_arm": n_analytical,
        "total_sample_size": n_analytical * 2,
        "sample_size_statsmodels": n_statsmodels,
        "alpha": alpha,
        "power": power,
    }


def calculate_sample_size_continuous(
    baseline_mean: float,
    mde: float,
    std_dev: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
    is_relative: bool = True,
) -> Dict[str, Union[int, float]]:
    """
    Calculates the required sample size per variant for a continuous metric (e.g., ARPU).
    
    Parameters
    ----------
    baseline_mean : float
        Baseline mean value (e.g., $45.00).
    mde : float
        Minimum detectable effect (relative or absolute).
    std_dev : float
        Estimated standard deviation of the metric.
    alpha : float, default=0.05
        Significance level.
    power : float, default=0.80
        Desired power.
    alternative : str, default='two-sided'
        Hypothesis test direction.
    is_relative : bool, default=True
        Whether MDE is relative to baseline_mean.
    """
    if std_dev <= 0:
        raise ValueError("std_dev must be positive.")

    if is_relative:
        delta = abs(baseline_mean * mde)
    else:
        delta = abs(mde)

    if delta < 1e-7:
        raise ValueError("MDE cannot be zero.")

    cohen_d = delta / std_dev
    z_alpha = stats.norm.ppf(1 - alpha / 2) if alternative == "two-sided" else stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)

    # Standard formula for two independent groups
    n_analytical = math.ceil(2 * ((z_alpha + z_beta) ** 2) / (cohen_d ** 2))

    # Statsmodels validation
    ttest_power = TTestIndPower()
    n_statsmodels = math.ceil(
        ttest_power.solve_power(
            effect_size=cohen_d,
            alpha=alpha,
            power=power,
            ratio=1.0,
            alternative=alternative,
        )
    )

    return {
        "baseline_mean": baseline_mean,
        "expected_mean": baseline_mean + (delta if mde > 0 else -delta),
        "std_dev": std_dev,
        "delta": delta,
        "cohen_d": cohen_d,
        "sample_size_per_arm": n_analytical,
        "total_sample_size": n_analytical * 2,
        "sample_size_statsmodels": n_statsmodels,
        "alpha": alpha,
        "power": power,
    }


def generate_mde_curve(
    baseline_p: float,
    mde_range: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    power: float = 0.80,
    is_relative: bool = True,
) -> pd.DataFrame:
    """
    Generates sample size requirements across a range of MDE values.
    
    Returns a DataFrame suitable for plotting the sample-size-vs-MDE curve.
    """
    if mde_range is None:
        if is_relative:
            mde_range = np.linspace(0.01, 0.30, 30)  # 1% to 30% relative lift
        else:
            mde_range = np.linspace(0.002, 0.05, 30)  # 0.2pp to 5pp

    records = []
    for m in mde_range:
        try:
            res = calculate_sample_size_proportion(
                baseline_p=baseline_p,
                mde=float(m),
                alpha=alpha,
                power=power,
                is_relative=is_relative,
            )
            records.append({
                "mde": float(m),
                "mde_pct": float(m) * 100 if is_relative else float(m) * 100,
                "sample_size_per_arm": res["sample_size_per_arm"],
                "total_sample_size": res["total_sample_size"],
            })
        except ValueError:
            continue

    return pd.DataFrame(records)


def generate_power_curve(
    baseline_p: float,
    mde: float,
    sample_sizes: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    is_relative: bool = True,
) -> pd.DataFrame:
    """
    Generates achieved statistical power across sample sizes at a fixed MDE.
    """
    if is_relative:
        p2 = baseline_p * (1.0 + mde)
    else:
        p2 = baseline_p + mde

    cohen_h = 2 * (math.asin(math.sqrt(p2)) - math.asin(math.sqrt(baseline_p)))
    power_analysis = NormalIndPower()

    if sample_sizes is None:
        # Base size for 80% power
        base_n = calculate_sample_size_proportion(baseline_p, mde, alpha=alpha, power=0.8, is_relative=is_relative)["sample_size_per_arm"]
        sample_sizes = np.linspace(max(100, int(base_n * 0.1)), int(base_n * 2.0), 40)

    records = []
    for n in sample_sizes:
        pw = power_analysis.power(
            effect_size=abs(cohen_h),
            nobs1=float(n),
            alpha=alpha,
            ratio=1.0,
        )
        records.append({
            "sample_size_per_arm": int(n),
            "total_sample_size": int(n * 2),
            "power": float(pw),
            "power_pct": float(pw * 100),
        })

    return pd.DataFrame(records)


def calculate_test_duration(
    sample_size_per_arm: int,
    daily_traffic: int,
    traffic_allocation: float = 1.0,
    split_ratio: float = 0.5,
    min_business_cycles: int = 1,
) -> Dict[str, Union[int, float]]:
    """
    Translates required sample size into estimated calendar runtime in days,
    incorporating business cycle guardrails (e.g. 7 or 14 full days).
    
    Parameters
    ----------
    sample_size_per_arm : int
        Required sample size per variant.
    daily_traffic : int
        Total daily eligible visitors / users.
    traffic_allocation : float, default=1.0
        Fraction of total traffic included in the experiment (0.1 to 1.0).
    split_ratio : float, default=0.5
        Split ratio to treatment (e.g. 0.5 for 50/50).
    min_business_cycles : int, default=1
        Minimum number of 7-day weekly cycles to run to control for seasonality.
    """
    if daily_traffic <= 0:
        raise ValueError("daily_traffic must be positive.")
    if not (0 < traffic_allocation <= 1.0):
        raise ValueError("traffic_allocation must be in (0, 1].")

    effective_daily = daily_traffic * traffic_allocation
    smaller_arm_fraction = min(split_ratio, 1.0 - split_ratio)
    daily_per_arm = effective_daily * smaller_arm_fraction

    if daily_per_arm <= 0:
        raise ValueError("Daily traffic allocated to arm is zero.")

    raw_days_needed = sample_size_per_arm / daily_per_arm
    calendar_days_ceil = math.ceil(raw_days_needed)

    # Minimum recommended days based on full 7-day cycles (e.g., weekend behavior vs weekday)
    min_cycle_days = min_business_cycles * 7
    recommended_days = max(calendar_days_ceil, min_cycle_days)

    return {
        "sample_size_per_arm": sample_size_per_arm,
        "daily_eligible_traffic": daily_traffic,
        "traffic_allocation_pct": traffic_allocation * 100,
        "effective_daily_traffic": effective_daily,
        "daily_traffic_per_arm": daily_per_arm,
        "raw_days_needed": round(raw_days_needed, 2),
        "calendar_days": calendar_days_ceil,
        "min_cycle_days": min_cycle_days,
        "recommended_days": recommended_days,
        "seasonality_warning": calendar_days_ceil < min_cycle_days,
    }


def benchmark_power_implementations(
    baseline_rates: Optional[List[float]] = None,
    mde_relative_list: Optional[List[float]] = None,
    alpha: float = 0.05,
    power: float = 0.80,
) -> pd.DataFrame:
    """
    Generates a side-by-side validation table comparing custom analytical formula
    against statsmodels.stats.power.NormalIndPower across realistic product test parameters.
    """
    if baseline_rates is None:
        baseline_rates = [0.02, 0.05, 0.10, 0.15, 0.25]
    if mde_relative_list is None:
        mde_relative_list = [0.05, 0.10, 0.15, 0.20]

    records = []
    for p in baseline_rates:
        for mde in mde_relative_list:
            res = calculate_sample_size_proportion(
                baseline_p=p,
                mde=mde,
                alpha=alpha,
                power=power,
                is_relative=True,
            )
            n_custom = res["sample_size_per_arm"]
            n_sm = res["sample_size_statsmodels"]
            diff = abs(n_custom - n_sm)
            diff_pct = (diff / n_sm) * 100

            records.append({
                "baseline_rate_pct": f"{p*100:.1f}%",
                "mde_relative_pct": f"{mde*100:.1f}%",
                "custom_analytical_n": n_custom,
                "statsmodels_n": n_sm,
                "abs_diff": diff,
                "pct_error": round(diff_pct, 2),
                "is_aligned": diff_pct < 4.0,  # within standard normal vs arcsine tolerance
            })

    return pd.DataFrame(records)

