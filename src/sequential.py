"""
Sequential Testing & Continuous Monitoring Engine.
Simulates the 'Peeking Problem' demonstrating Type I error rate inflation,
and implements Mixture Sequential Probability Ratio Test (mSPRT) always-valid p-values.
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd
from scipy import stats


def simulate_peeking_problem(
    n_simulations: int = 1000,
    n_users_per_arm: int = 2500,
    baseline_p: float = 0.10,
    peek_frequencies: List[int] = [1, 2, 5, 10, 25, 50],
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Demonstrates the Peeking Problem via Monte Carlo simulation under the Null (A/A test).
    
    Shows that continually checking p-values and stopping early inflates
    the false positive rate from the nominal 5% to over 20%-35%.
    """
    rng = np.random.default_rng(random_state)

    # For trajectory plots: save p-value trajectories for 10 representative runs
    trajectory_runs = 8
    trajectories = []
    checkpoint_counts = np.linspace(100, n_users_per_arm, 50, dtype=int)

    # Store whether each simulation triggered a false positive at each frequency
    freq_results = {f: 0 for f in peek_frequencies}

    for sim_idx in range(n_simulations):
        # Generate full sequences under H0 (identical conversion probability)
        c_events = rng.binomial(n=1, p=baseline_p, size=n_users_per_arm)
        t_events = rng.binomial(n=1, p=baseline_p, size=n_users_per_arm)

        c_cum = np.cumsum(c_events)
        t_cum = np.cumsum(t_events)

        # Save trajectory for the first few runs
        if sim_idx < trajectory_runs:
            run_p_vals = []
            for n_step in checkpoint_counts:
                k1 = c_cum[n_step - 1]
                k2 = t_cum[n_step - 1]
                p_pool = (k1 + k2) / (2 * n_step)
                se = math.sqrt(2 * p_pool * (1 - p_pool) / n_step) if 0 < p_pool < 1 else 1e-6
                z = (k2 / n_step - k1 / n_step) / (se + 1e-12)
                p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
                run_p_vals.append(p_val)
            trajectories.append(run_p_vals)

        # Test against different peeking frequencies
        for f in peek_frequencies:
            check_points = np.linspace(
                max(20, n_users_per_arm // f),
                n_users_per_arm,
                f,
                dtype=int,
            )
            ever_rejected = False
            for n_step in check_points:
                k1 = c_cum[n_step - 1]
                k2 = t_cum[n_step - 1]
                p_pool = (k1 + k2) / (2 * n_step)
                if 0 < p_pool < 1:
                    se = math.sqrt(2 * p_pool * (1 - p_pool) / n_step)
                    z = (k2 / n_step - k1 / n_step) / (se + 1e-12)
                    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
                    if p_val < alpha:
                        ever_rejected = True
                        break
            if ever_rejected:
                freq_results[f] += 1

    # Format summary table
    summary_records = []
    for f in peek_frequencies:
        fps = freq_results[f]
        fpr = fps / n_simulations
        summary_records.append({
            "peeks_count": f,
            "false_positives": fps,
            "false_positive_rate": fpr,
            "false_positive_rate_pct": round(fpr * 100, 2),
            "inflation_multiplier": round(fpr / alpha, 2),
        })

    df_summary = pd.DataFrame(summary_records)

    df_trajectories = pd.DataFrame(
        trajectories,
        columns=[f"n_{n}" for n in checkpoint_counts],
    ).T
    df_trajectories["sample_size"] = checkpoint_counts

    return {
        "summary": df_summary,
        "trajectories": df_trajectories,
        "checkpoint_counts": checkpoint_counts,
        "nominal_alpha": alpha,
        "n_simulations": n_simulations,
    }


def compute_msprt_p_value(
    count_control: int,
    nobs_control: int,
    count_treatment: int,
    nobs_treatment: int,
    mixing_variance_tau2: float = 0.01,
) -> Dict[str, float]:
    """
    Calculates the Mixture Sequential Probability Ratio Test (mSPRT) always-valid p-value.
    
    Based on Robbins (1970) and Johari et al. (2017 - Stanford/Optimizely).
    Provides a valid p-value at any arbitrary sample size under continuous monitoring.
    
    Parameters
    ----------
    count_control : int
        Conversions in control.
    nobs_control : int
        Sample size in control.
    count_treatment : int
        Conversions in treatment.
    nobs_treatment : int
        Sample size in treatment.
    mixing_variance_tau2 : float, default=0.01
        Prior variance on the effect size (mixing parameter tau^2).
    """
    if nobs_control <= 0 or nobs_treatment <= 0:
        return {"always_valid_p_value": 1.0, "likelihood_ratio": 1.0}

    p1 = count_control / nobs_control
    p2 = count_treatment / nobs_treatment
    delta_hat = p2 - p1

    p_pool = (count_control + count_treatment) / (nobs_control + nobs_treatment)
    if p_pool <= 0 or p_pool >= 1:
        return {"always_valid_p_value": 1.0, "likelihood_ratio": 1.0}

    # Variance of the difference
    sigma2 = p_pool * (1.0 - p_pool) * (1.0 / nobs_control + 1.0 / nobs_treatment)

    # mSPRT likelihood ratio Lambda_n
    # Lambda_n = sqrt(sigma^2 / (sigma^2 + tau^2)) * exp( (tau^2 * delta^2) / (2 * sigma^2 * (sigma^2 + tau^2)) )
    term1 = math.sqrt(sigma2 / (sigma2 + mixing_variance_tau2))
    exponent = (mixing_variance_tau2 * (delta_hat ** 2)) / (2.0 * sigma2 * (sigma2 + mixing_variance_tau2))
    # Clip exponent to avoid overflow
    exponent = min(exponent, 700.0)
    lambda_n = term1 * math.exp(exponent)

    # By Ville's inequality, always-valid p-value = min(1, 1 / Lambda_n)
    always_valid_p = float(min(1.0, 1.0 / (lambda_n + 1e-12)))

    return {
        "always_valid_p_value": always_valid_p,
        "likelihood_ratio_lambda": float(lambda_n),
        "observed_lift": float(delta_hat),
        "variance_diff": float(sigma2),
    }
