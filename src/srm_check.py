"""
Pre-Flight Integrity Engine: Sample Ratio Mismatch (SRM) Diagnostic.
Applies Pearson's Chi-Square Goodness-of-Fit test to ensure traffic allocation
matches the pre-experiment design split, preventing invalid downstream decisions.
"""

from typing import Dict, Union
from scipy import stats


def check_srm(
    observed_control: int,
    observed_treatment: int,
    expected_split_treatment: float = 0.5,
    alpha_threshold: float = 0.001,
) -> Dict[str, Union[int, float, bool, str]]:
    """
    Checks for Sample Ratio Mismatch (SRM) using Pearson's Chi-Square test.
    
    In industry (Kohavi et al., 2020), an alpha of 0.001 is standard for SRM
    because large sample sizes will detect trivial variations, but a p < 0.001
    strongly indicates fundamental data pipeline errors or selection bias.
    
    Parameters
    ----------
    observed_control : int
        Number of visitors assigned to control.
    observed_treatment : int
        Number of visitors assigned to treatment.
    expected_split_treatment : float, default=0.5
        Intended probability of assignment to treatment (e.g., 0.5 for 50/50).
    alpha_threshold : float, default=0.001
        Significance threshold for SRM alert.
        
    Returns
    -------
    dict
        Diagnostic summary with test statistics, p-value, and actionable guidance.
    """
    total_observed = observed_control + observed_treatment
    if total_observed == 0:
        raise ValueError("Total observed users cannot be zero.")

    expected_treatment = total_observed * expected_split_treatment
    expected_control = total_observed * (1.0 - expected_split_treatment)

    observed = [observed_control, observed_treatment]
    expected = [expected_control, expected_treatment]

    # Pearson Chi-square test (1 degree of freedom)
    chi2_stat, p_value = stats.chisquare(f_obs=observed, f_exp=expected)

    actual_split_treatment = observed_treatment / total_observed
    actual_split_control = observed_control / total_observed

    is_srm_detected = bool(p_value < alpha_threshold)

    if p_value < 0.0001:
        severity = "CRITICAL_SRM"
        status = "FAIL"
        guidance = (
            "🚨 CRITICAL SAMPLE RATIO MISMATCH DETECTED (p < 0.0001). "
            "Traffic assignment is systematically broken. Common root causes: "
            "1) Broken client-side redirect dropping users before telemetry fires; "
            "2) Bot-detection filters disproportionately purging one variant; "
            "3) Severe latency disparity causing timeout drops. "
            "DO NOT evaluate conversion metrics. Downstream statistical conclusions are INVALID."
        )
    elif p_value < alpha_threshold:
        severity = "WARNING_SRM"
        status = "WARNING"
        guidance = (
            "⚠️ Sample Ratio Mismatch detected (p < 0.001). "
            "Allocation deviates significantly from the planned design split. "
            "Investigate tracking triggers and logging pipelines before trusting results."
        )
    else:
        severity = "HEALTHY"
        status = "PASS"
        guidance = (
            "✅ SRM Check Passed (p >= 0.001). "
            "Traffic allocation is consistent with the experimental design. "
            "Safe to proceed to primary metric hypothesis testing."
        )

    return {
        "status": status,
        "severity": severity,
        "is_srm": is_srm_detected,
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": float(p_value),
        "total_sample": total_observed,
        "observed_control": observed_control,
        "observed_treatment": observed_treatment,
        "observed_pct_control": round(actual_split_control * 100, 2),
        "observed_pct_treatment": round(actual_split_treatment * 100, 2),
        "expected_pct_treatment": round(expected_split_treatment * 100, 2),
        "guidance": guidance,
    }
