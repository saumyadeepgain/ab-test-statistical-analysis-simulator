"""
Expected-Value ($) Error Calibration Engine.
Quantifies the actual dollar consequences of Type I vs. Type II errors and optimizes
significance level (alpha) and power (1-beta) based on business risk asymmetry.
"""

from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd


def calculate_expected_value_tradeoff(
    annual_gain_if_true_winner: float = 300_000.0,
    annual_cost_if_false_positive: float = 60_000.0,
    prior_prob_true_effect: float = 0.20,
    alpha_options: List[float] = [0.01, 0.05, 0.10, 0.15],
    power_options: List[float] = [0.70, 0.80, 0.90],
) -> Dict[str, Union[pd.DataFrame, Dict]]:
    """
    Evaluates the Expected Net Business Value across different (alpha, power) design settings.
    
    Expected Value = 
      P(True Win) * Power * Gain_Win
      - P(Null) * Alpha * Cost_False_Positive
      
    Parameters
    ----------
    annual_gain_if_true_winner : float
        Projected annual profit/revenue gain if a true innovation is shipped.
    annual_cost_if_false_positive : float
        Annualized developer maintenance, technical debt, and server overhead
        incurred by mistakenly shipping a neutral/ineffective feature.
    prior_prob_true_effect : float
        Base rate probability that a tested idea has a genuine positive effect (typically 15%-25% in tech).
    alpha_options : list of float
        Significance levels to evaluate.
    power_options : list of float
        Power levels to evaluate.
    """
    records = []
    p_h1 = prior_prob_true_effect
    p_h0 = 1.0 - prior_prob_true_effect

    for a in alpha_options:
        for pw in power_options:
            expected_gain = p_h1 * pw * annual_gain_if_true_winner
            expected_loss = p_h0 * a * annual_cost_if_false_positive
            net_ev = expected_gain - expected_loss

            records.append({
                "alpha": a,
                "alpha_pct": f"{a*100:.0f}%",
                "power": pw,
                "power_pct": f"{pw*100:.0f}%",
                "expected_gain_annual": round(expected_gain, 2),
                "expected_cost_false_alarm": round(expected_loss, 2),
                "expected_net_value": round(net_ev, 2),
            })

    df_ev = pd.DataFrame(records)
    best_row = df_ev.loc[df_ev["expected_net_value"].idxmax()]

    # Contextual recommendation based on cost ratio
    cost_ratio = annual_cost_if_false_positive / max(1.0, annual_gain_if_true_winner)
    if cost_ratio > 0.5:
        posture = "RISK-AVERSE (Infrastructure / Checkout)"
        recommended_alpha = 0.01
        reasoning = "High technical debt / failure penalty justifies strict false positive control (alpha=0.01)."
    elif cost_ratio < 0.1:
        posture = "AGGRESSIVE GROWTH (Marketing / Copywriting)"
        recommended_alpha = 0.10
        reasoning = "Low downside maintenance cost allows accepting higher alpha (0.10) to move faster and capture more wins."
    else:
        posture = "BALANCED PRODUCT FEATURE"
        recommended_alpha = 0.05
        reasoning = "Balanced cost-to-gain ratio aligns with standard industry alpha=0.05."

    return {
        "df_tradeoffs": df_ev,
        "optimal_setting": {
            "alpha": best_row["alpha"],
            "power": best_row["power"],
            "max_expected_net_value": best_row["expected_net_value"],
        },
        "cost_ratio": round(cost_ratio, 3),
        "posture": posture,
        "recommended_alpha": recommended_alpha,
        "reasoning": reasoning,
    }
