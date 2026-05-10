"""
Frequentist Hypothesis Testing Engine.
Provides rigorous two-proportion z-tests, Welch's t-tests (unequal variance),
empirical bootstrapped confidence intervals, and multiple-testing corrections (Bonferroni / Benjamini-Hochberg).
"""

from typing import Dict, List, Optional, Tuple, Union
import math
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.stats.proportion as sm_prop
from statsmodels.stats.multitest import multipletests


def two_proportion_z_test(
    count_control: int,
    nobs_control: int,
    count_treatment: int,
    nobs_treatment: int,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Dict[str, Union[int, float, bool, str]]:
    """
    Performs a two-sample Z-test for proportions with unpooled CI for absolute and relative lift.
    
    Parameters
    ----------
    count_control : int
        Conversions in control.
    nobs_control : int
        Total visitors in control.
    count_treatment : int
        Conversions in treatment.
    nobs_treatment : int
        Total visitors in treatment.
    alpha : float, default=0.05
        Significance level.
    alternative : str, default='two-sided'
        'two-sided', 'larger', or 'smaller'.
    """
    if nobs_control <= 0 or nobs_treatment <= 0:
        raise ValueError("Sample sizes must be positive.")
    if count_control < 0 or count_treatment < 0:
        raise ValueError("Conversions cannot be negative.")

    p1 = count_control / nobs_control
    p2 = count_treatment / nobs_treatment

    # Pooled proportion under H0 (p1 == p2)
    p_pool = (count_control + count_treatment) / (nobs_control + nobs_treatment)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / nobs_control + 1.0 / nobs_treatment))

    # Test statistic
    z_stat = (p2 - p1) / (se_pool + 1e-12)

    # p-value calculation
    if alternative == "two-sided":
        p_value = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))
    elif alternative == "larger":
        p_value = 1.0 - stats.norm.cdf(z_stat)
    elif alternative == "smaller":
        p_value = stats.norm.cdf(z_stat)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    # Unpooled standard error for confidence intervals
    se_unpool = math.sqrt((p1 * (1.0 - p1) / nobs_control) + (p2 * (1.0 - p2) / nobs_treatment))
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)

    # Absolute lift CI
    abs_lift = p2 - p1
    ci_abs_lower = abs_lift - z_crit * se_unpool
    ci_abs_upper = abs_lift + z_crit * se_unpool

    # Relative lift CI via Delta method
    rel_lift = (p2 - p1) / (p1 + 1e-12)
    # Delta method approximation for Var(p2/p1)
    if p1 > 0 and p2 > 0:
        var_rel = ((p2 / p1) ** 2) * (
            ((1.0 - p1) / (nobs_control * p1)) + ((1.0 - p2) / (nobs_treatment * p2))
        )
        se_rel = math.sqrt(var_rel)
        ci_rel_lower = rel_lift - z_crit * se_rel
        ci_rel_upper = rel_lift + z_crit * se_rel
    else:
        ci_rel_lower, ci_rel_upper = np.nan, np.nan

    # Statsmodels cross-check
    sm_z, sm_p = sm_prop.proportions_ztest(
        count=[count_treatment, count_control],
        nobs=[nobs_treatment, nobs_control],
        alternative=alternative,
    )

    is_significant = bool(p_value < alpha)

    return {
        "control_conversions": count_control,
        "control_users": nobs_control,
        "control_rate": float(p1),
        "treatment_conversions": count_treatment,
        "treatment_users": nobs_treatment,
        "treatment_rate": float(p2),
        "z_statistic": round(float(z_stat), 4),
        "p_value": float(p_value),
        "p_value_statsmodels": float(sm_p),
        "is_significant": is_significant,
        "alpha": alpha,
        "absolute_lift": float(abs_lift),
        "ci_abs_lower": float(ci_abs_lower),
        "ci_abs_upper": float(ci_abs_upper),
        "relative_lift": float(rel_lift),
        "ci_rel_lower": float(ci_rel_lower),
        "ci_rel_upper": float(ci_rel_upper),
    }


def welch_t_test(
    values_control: Union[np.ndarray, pd.Series, List[float]],
    values_treatment: Union[np.ndarray, pd.Series, List[float]],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Dict[str, Union[int, float, bool, str]]:
    """
    Performs Welch's two-sample t-test (assumes unequal group variances).
    Crucial for continuous product metrics like Revenue Per User or Session Duration.
    """
    c_arr = np.asarray(values_control, dtype=float)
    t_arr = np.asarray(values_treatment, dtype=float)

    n1, n2 = len(c_arr), len(t_arr)
    if n1 < 2 or n2 < 2:
        raise ValueError("Need at least 2 samples per group.")

    mean1, mean2 = np.mean(c_arr), np.mean(t_arr)
    var1, var2 = np.var(c_arr, ddof=1), np.var(t_arr, ddof=1)

    # Standard error of the difference
    se_diff = math.sqrt((var1 / n1) + (var2 / n2))
    diff = mean2 - mean1

    # Welch-Satterthwaite degrees of freedom
    num_df = ((var1 / n1) + (var2 / n2)) ** 2
    den_df = (((var1 / n1) ** 2) / (n1 - 1)) + (((var2 / n2) ** 2) / (n2 - 1))
    df = num_df / (den_df + 1e-12)

    t_stat = diff / (se_diff + 1e-12)

    # p-value
    if alternative == "two-sided":
        p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df))
    elif alternative == "larger":
        p_val = 1.0 - stats.t.cdf(t_stat, df=df)
    elif alternative == "smaller":
        p_val = stats.t.cdf(t_stat, df=df)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    # Confidence interval using t distribution
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=df)
    ci_lower = diff - t_crit * se_diff
    ci_upper = diff + t_crit * se_diff

    # Relative difference
    rel_diff = diff / (mean1 + 1e-12)

    # Scipy cross-check
    scipy_res = stats.ttest_ind(t_arr, c_arr, equal_var=False, alternative=alternative)

    return {
        "control_n": n1,
        "treatment_n": n2,
        "control_mean": float(mean1),
        "treatment_mean": float(mean2),
        "control_std": float(math.sqrt(var1)),
        "treatment_std": float(math.sqrt(var2)),
        "diff_mean": float(diff),
        "rel_diff": float(rel_diff),
        "se_diff": float(se_diff),
        "degrees_of_freedom": round(float(df), 2),
        "t_statistic": round(float(t_stat), 4),
        "p_value": float(p_val),
        "p_value_scipy": float(scipy_res.pvalue),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "is_significant": bool(p_val < alpha),
        "alpha": alpha,
    }


def bootstrap_ci(
    values_control: Union[np.ndarray, pd.Series, List[float]],
    values_treatment: Union[np.ndarray, pd.Series, List[float]],
    n_resamples: int = 2500,
    alpha: float = 0.05,
    statistic: str = "mean_diff",
    random_state: int = 42,
) -> Dict[str, Union[float, List[float]]]:
    """
    Non-parametric bootstrap confidence interval for continuous/skewed metrics.
    Validates analytical Welch t-test results without assuming normality.
    """
    c_arr = np.asarray(values_control, dtype=float)
    t_arr = np.asarray(values_treatment, dtype=float)
    n1, n2 = len(c_arr), len(t_arr)

    rng = np.random.default_rng(random_state)
    boot_diffs = np.empty(n_resamples)

    for i in range(n_resamples):
        sample_c = rng.choice(c_arr, size=n1, replace=True)
        sample_t = rng.choice(t_arr, size=n2, replace=True)
        if statistic == "mean_diff":
            boot_diffs[i] = np.mean(sample_t) - np.mean(sample_c)
        elif statistic == "median_diff":
            boot_diffs[i] = np.median(sample_t) - np.median(sample_c)
        else:
            raise ValueError(f"Unsupported statistic: {statistic}")

    observed_diff = (
        (np.mean(t_arr) - np.mean(c_arr))
        if statistic == "mean_diff"
        else (np.median(t_arr) - np.median(c_arr))
    )

    lower_pct = (alpha / 2.0) * 100
    upper_pct = (1.0 - alpha / 2.0) * 100

    ci_lower = float(np.percentile(boot_diffs, lower_pct))
    ci_upper = float(np.percentile(boot_diffs, upper_pct))
    boot_se = float(np.std(boot_diffs))

    return {
        "observed_diff": float(observed_diff),
        "bootstrap_mean_diff": float(np.mean(boot_diffs)),
        "bootstrap_se": boot_se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "resamples_sample": boot_diffs[:200].tolist(),  # subset for plotting
    }


def multiple_testing_correction(
    p_values: List[float],
    labels: Optional[List[str]] = None,
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Applies Bonferroni or Benjamini-Hochberg FDR correction across multiple metrics/variants.
    """
    p_arr = np.asarray(p_values, dtype=float)
    reject, pvals_corrected, _, _ = multipletests(p_arr, alpha=alpha, method=method)

    if labels is None:
        labels = [f"Hypothesis {i+1}" for i in range(len(p_arr))]

    return pd.DataFrame({
        "label": labels,
        "original_p_value": p_arr,
        "corrected_p_value": pvals_corrected,
        "is_significant": reject,
        "method": method,
        "alpha": alpha,
    })


def generate_bootstrap_convergence(
    baseline_p: float = 0.12,
    treatment_p: float = 0.14,
    sample_sizes: Optional[List[int]] = None,
    n_resamples: int = 1500,
    alpha: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generates side-by-side analytical vs bootstrap confidence intervals as N grows,
    empirically demonstrating the Central Limit Theorem and convergence.
    """
    if sample_sizes is None:
        sample_sizes = [100, 300, 750, 1500, 3000, 6000]

    rng = np.random.default_rng(random_state)
    records = []

    for n in sample_sizes:
        # Generate binary outcomes
        c_events = rng.binomial(1, baseline_p, size=n)
        t_events = rng.binomial(1, treatment_p, size=n)

        p1_hat = np.mean(c_events)
        p2_hat = np.mean(t_events)
        diff_hat = p2_hat - p1_hat

        # Analytical unpooled CI
        se_unpool = math.sqrt(p1_hat * (1 - p1_hat) / n + p2_hat * (1 - p2_hat) / n)
        z_crit = stats.norm.ppf(1 - alpha / 2.0)
        ana_l = diff_hat - z_crit * se_unpool
        ana_u = diff_hat + z_crit * se_unpool

        # Bootstrap CI
        boot_diffs = np.empty(n_resamples)
        for i in range(n_resamples):
            b_c = rng.choice(c_events, size=n, replace=True)
            b_t = rng.choice(t_events, size=n, replace=True)
            boot_diffs[i] = np.mean(b_t) - np.mean(b_c)

        boot_l = float(np.percentile(boot_diffs, (alpha / 2.0) * 100))
        boot_u = float(np.percentile(boot_diffs, (1.0 - alpha / 2.0) * 100))

        abs_diff_bounds = (abs(ana_l - boot_l) + abs(ana_u - boot_u)) / 2.0

        records.append({
            "sample_size_n": n,
            "observed_lift": round(diff_hat * 100, 2),
            "analytical_ci_lower": round(ana_l * 100, 2),
            "analytical_ci_upper": round(ana_u * 100, 2),
            "bootstrap_ci_lower": round(boot_l * 100, 2),
            "bootstrap_ci_upper": round(boot_u * 100, 2),
            "analytical_ci_width": round((ana_u - ana_l) * 100, 2),
            "bootstrap_ci_width": round((boot_u - boot_l) * 100, 2),
            "bound_difference_pp": round(abs_diff_bounds * 100, 3),
        })

    return pd.DataFrame(records)


def simulate_aa_test(
    n_simulations: int = 2000,
    n_users_per_arm: int = 2500,
    baseline_p: float = 0.12,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, Union[float, int, List[float], pd.DataFrame, bool]]:
    """
    Runs an explicit A/A test Monte Carlo simulation under H0 (null effect).
    Both control and treatment cohorts are drawn from identical distributions.
    
    Validates:
    1. Nominal Type I error rate calibration (~5% at alpha=0.05).
    2. Uniform p-value distribution U(0, 1) via Kolmogorov-Smirnov test.
    """
    rng = np.random.default_rng(random_state)
    p_values = np.empty(n_simulations)

    c_counts = rng.binomial(n_users_per_arm, baseline_p, size=n_simulations)
    t_counts = rng.binomial(n_users_per_arm, baseline_p, size=n_simulations)

    for i in range(n_simulations):
        c_k = c_counts[i]
        t_k = t_counts[i]
        p_pool = (c_k + t_k) / (2 * n_users_per_arm)
        if 0 < p_pool < 1:
            se = math.sqrt(2 * p_pool * (1.0 - p_pool) / n_users_per_arm)
            z = (t_k / n_users_per_arm - c_k / n_users_per_arm) / (se + 1e-12)
            p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
        else:
            p_val = 1.0
        p_values[i] = p_val

    # False positive rate at alpha
    fps_alpha = int(np.sum(p_values < alpha))
    empirical_fpr = float(fps_alpha / n_simulations)

    # Multi-alpha calibration table
    calib_records = []
    for test_a in [0.01, 0.05, 0.10]:
        fp_cnt = int(np.sum(p_values < test_a))
        calib_records.append({
            "nominal_alpha": test_a,
            "false_positives": fp_cnt,
            "empirical_fpr": round(fp_cnt / n_simulations, 4),
            "empirical_fpr_pct": round((fp_cnt / n_simulations) * 100, 2),
            "is_calibrated": bool(abs(fp_cnt / n_simulations - test_a) <= 0.02),
        })
    df_calibration = pd.DataFrame(calib_records)

    # Kolmogorov-Smirnov test for uniformity U(0, 1)
    ks_res = stats.kstest(p_values, "uniform")

    return {
        "n_simulations": n_simulations,
        "n_users_per_arm": n_users_per_arm,
        "baseline_p": baseline_p,
        "alpha": alpha,
        "false_positives": fps_alpha,
        "empirical_fpr": round(empirical_fpr, 4),
        "empirical_fpr_pct": round(empirical_fpr * 100, 2),
        "is_calibrated": bool(abs(empirical_fpr - alpha) <= 0.025),
        "ks_statistic": round(float(ks_res.statistic), 4),
        "ks_p_value": float(ks_res.pvalue),
        "is_uniform": bool(ks_res.pvalue > 0.01),
        "p_values": p_values.tolist(),
        "calibration_table": df_calibration,
    }

