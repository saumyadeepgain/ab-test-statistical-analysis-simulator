"""
Bayesian A/B Testing Engine: Beta-Binomial Conjugate Models.
Computes posterior probability of treatment superiority, credible intervals,
expected loss (risk), and posterior distribution curves for product dashboards.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class BayesianABResult:
    """Container for Bayesian A/B evaluation results."""
    prob_b_beats_a: float
    expected_loss_b: float
    expected_loss_a: float
    ci_abs_lower: float
    ci_abs_upper: float
    ci_rel_lower: float
    ci_rel_upper: float
    control_posterior_mean: float
    treatment_posterior_mean: float
    median_relative_lift: float
    verdict: str
    control_alpha_post: float
    control_beta_post: float
    treatment_alpha_post: float
    treatment_beta_post: float


def beta_binomial_test(
    count_control: int,
    nobs_control: int,
    count_treatment: int,
    nobs_treatment: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_samples: int = 50000,
    credible_level: float = 0.95,
    random_state: int = 42,
) -> BayesianABResult:
    """
    Performs a Beta-Binomial conjugate Bayesian analysis of an A/B test.
    
    Parameters
    ----------
    count_control : int
        Conversions in control.
    nobs_control : int
        Visitors in control.
    count_treatment : int
        Conversions in treatment.
    nobs_treatment : int
        Visitors in treatment.
    prior_alpha : float, default=1.0
        Beta prior alpha (1.0 = uniform / uninformative).
    prior_beta : float, default=1.0
        Beta prior beta (1.0 = uniform).
    n_samples : int, default=50000
        Monte Carlo samples drawn from posteriors for lift & risk integration.
    credible_level : float, default=0.95
        Width of equal-tailed credible interval (0.95 for 95% CI).
    """
    # Posterior hyperparameters
    a_ctrl = prior_alpha + count_control
    b_ctrl = prior_beta + (nobs_control - count_control)

    a_trt = prior_alpha + count_treatment
    b_trt = prior_beta + (nobs_treatment - count_treatment)

    # Posterior means
    post_mean_ctrl = a_ctrl / (a_ctrl + b_ctrl)
    post_mean_trt = a_trt / (a_trt + b_trt)

    # Monte Carlo simulation for exact distribution of differences
    rng = np.random.default_rng(random_state)
    theta_ctrl = rng.beta(a_ctrl, b_ctrl, size=n_samples)
    theta_trt = rng.beta(a_trt, b_trt, size=n_samples)

    # 1. Probability that Treatment beats Control
    prob_b_beats_a = float(np.mean(theta_trt > theta_ctrl))

    # 2. Difference distributions
    diff_abs = theta_trt - theta_ctrl
    diff_rel = diff_abs / theta_ctrl

    # 3. Equal-tailed Credible Intervals
    alpha_tail = (1.0 - credible_level) / 2.0
    ci_abs_lower = float(np.percentile(diff_abs, alpha_tail * 100))
    ci_abs_upper = float(np.percentile(diff_abs, (1.0 - alpha_tail) * 100))

    ci_rel_lower = float(np.percentile(diff_rel, alpha_tail * 100))
    ci_rel_upper = float(np.percentile(diff_rel, (1.0 - alpha_tail) * 100))

    # 4. Expected Loss (Risk of choosing B if A is better, and vice versa)
    # Expected Loss of choosing B = E[max(A - B, 0)]
    loss_b = np.maximum(theta_ctrl - theta_trt, 0.0)
    expected_loss_b = float(np.mean(loss_b))

    # Expected Loss of choosing A = E[max(B - A, 0)]
    loss_a = np.maximum(theta_trt - theta_ctrl, 0.0)
    expected_loss_a = float(np.mean(loss_a))

    # 5. Product Decision Verdict
    if prob_b_beats_a >= 0.95 and expected_loss_b < 0.001:
        verdict = "STRONG_WIN"
    elif prob_b_beats_a >= 0.90:
        verdict = "MODERATE_WIN"
    elif prob_b_beats_a <= 0.10:
        verdict = "STRONG_LOSS"
    else:
        verdict = "INCONCLUSIVE"

    return BayesianABResult(
        prob_b_beats_a=prob_b_beats_a,
        expected_loss_b=expected_loss_b,
        expected_loss_a=expected_loss_a,
        ci_abs_lower=ci_abs_lower,
        ci_abs_upper=ci_abs_upper,
        ci_rel_lower=ci_rel_lower,
        ci_rel_upper=ci_rel_upper,
        control_posterior_mean=post_mean_ctrl,
        treatment_posterior_mean=post_mean_trt,
        median_relative_lift=float(np.median(diff_rel)),
        verdict=verdict,
        control_alpha_post=float(a_ctrl),
        control_beta_post=float(b_ctrl),
        treatment_alpha_post=float(a_trt),
        treatment_beta_post=float(b_trt),
    )


def get_posterior_curves(
    res: BayesianABResult,
    n_points: int = 300,
) -> pd.DataFrame:
    """
    Computes PDF coordinates for plotting overlaid Beta posterior distributions.
    """
    # Range covering both distributions
    all_means = [res.control_posterior_mean, res.treatment_posterior_mean]
    x_min = max(0.0001, min(all_means) * 0.7)
    x_max = min(0.9999, max(all_means) * 1.3)
    x = np.linspace(x_min, x_max, n_points)

    pdf_ctrl = stats.beta.pdf(x, res.control_alpha_post, res.control_beta_post)
    pdf_trt = stats.beta.pdf(x, res.treatment_alpha_post, res.treatment_beta_post)

    return pd.DataFrame({
        "conversion_rate": x,
        "control_density": pdf_ctrl,
        "treatment_density": pdf_trt,
    })
