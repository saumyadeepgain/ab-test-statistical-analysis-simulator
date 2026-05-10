"""
Pre-Test Statistical Assumption Verification Engine.
Tests for Normality and Homoscedasticity (Equal Variance) before running hypothesis tests,
mathematically justifying whether to use Student's t-test, Welch's t-test, or Mann-Whitney U.
"""

from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats


def check_normality_and_variance(
    values_control: Union[np.ndarray, pd.Series, List[float]],
    values_treatment: Union[np.ndarray, pd.Series, List[float]],
    alpha_threshold: float = 0.05,
) -> Dict[str, Union[float, bool, str, Dict]]:
    """
    Evaluates key statistical assumptions for continuous metrics:
    1. Normality: D'Agostino-Pearson omnibus test (for large N) or Shapiro-Wilk (for small N)
    2. Homoscedasticity (Equal Variance): Levene's test (robust to non-normality)
    
    Returns structured recommendations on test selection:
    - Normal + Equal Variance   -> Student's t-test
    - Normal + Unequal Variance -> Welch's t-test
    - Severe Non-Normal Skew    -> Welch's t-test with Bootstrapping or Mann-Whitney U
    """
    c_arr = np.asarray(values_control, dtype=float)
    t_arr = np.asarray(values_treatment, dtype=float)

    n_c, n_t = len(c_arr), len(t_arr)

    # 1. Normality Check (D'Agostino-Pearson for n >= 20, Shapiro-Wilk for n < 20)
    if n_c >= 20 and n_t >= 20:
        stat_c_norm, p_c_norm = stats.normaltest(c_arr)
        stat_t_norm, p_t_norm = stats.normaltest(t_arr)
        norm_test_name = "D'Agostino-Pearson Omnibus Test"
    else:
        stat_c_norm, p_c_norm = stats.shapiro(c_arr)
        stat_t_norm, p_t_norm = stats.shapiro(t_arr)
        norm_test_name = "Shapiro-Wilk Test"

    # Skewness and Kurtosis
    skew_c = float(stats.skew(c_arr))
    skew_t = float(stats.skew(t_arr))
    kurt_c = float(stats.kurtosis(c_arr))
    kurt_t = float(stats.kurtosis(t_arr))

    is_normal_c = bool(p_c_norm >= alpha_threshold)
    is_normal_t = bool(p_t_norm >= alpha_threshold)
    is_both_normal = is_normal_c and is_normal_t

    # 2. Homoscedasticity Check: Levene's test (centered at median - Brown-Forsythe)
    levene_stat, levene_p = stats.levene(c_arr, t_arr, center="median")
    is_equal_variance = bool(levene_p >= alpha_threshold)
    var_c = float(np.var(c_arr, ddof=1))
    var_t = float(np.var(t_arr, ddof=1))
    var_ratio = max(var_c, var_t) / (min(var_c, var_t) + 1e-12)

    # 3. Method Selection Justification
    if is_both_normal and is_equal_variance and var_ratio < 1.5:
        recommended_test = "Student's Two-Sample t-Test"
        justification = (
            "Data passes normality checks and variances are homogeneous (Levene p >= 0.05). "
            "Classical Student's t-test is appropriate."
        )
    elif is_both_normal and not is_equal_variance:
        recommended_test = "Welch's t-Test"
        justification = (
            f"Data is normally distributed, but variances are unequal (Levene p = {levene_p:.4e}, "
            f"variance ratio = {var_ratio:.2f}x). Welch's t-test is required because it does not assume equal variances."
        )
    else:
        # Non-normal skewness detected
        # Central Limit Theorem protects sample mean for N > 30, but Welch's t-test with bootstrap CI is preferred
        recommended_test = "Welch's t-Test with Bootstrapped CI (or Mann-Whitney U)"
        justification = (
            f"Significant departure from normality detected (Control skew={skew_c:.2f}, Treatment skew={skew_t:.2f}). "
            f"For large N (>500), Welch's t-test remains asymptotically valid via the CLT for evaluating differences in means, "
            f"but non-parametric Bootstrapped Confidence Intervals or Mann-Whitney U should be used as a primary robustness cross-check."
        )

    # Mann-Whitney U test execution for reference
    mwu_stat, mwu_p = stats.mannwhitneyu(t_arr, c_arr, alternative="two-sided")

    return {
        "normality_test_name": norm_test_name,
        "control_normality_p": float(p_c_norm),
        "treatment_normality_p": float(p_t_norm),
        "is_both_normal": is_both_normal,
        "control_skewness": round(skew_c, 3),
        "treatment_skewness": round(skew_t, 3),
        "control_kurtosis": round(kurt_c, 3),
        "treatment_kurtosis": round(kurt_t, 3),
        "levene_statistic": round(float(levene_stat), 4),
        "levene_p_value": float(levene_p),
        "is_equal_variance": is_equal_variance,
        "variance_control": round(var_c, 3),
        "variance_treatment": round(var_t, 3),
        "variance_ratio": round(var_ratio, 2),
        "recommended_test": recommended_test,
        "justification": justification,
        "mann_whitney_p_value": float(mwu_p),
        "mann_whitney_u_stat": float(mwu_stat),
    }
