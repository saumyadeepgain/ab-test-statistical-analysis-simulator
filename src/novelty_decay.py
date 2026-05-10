"""
Novelty & Primacy Effect Decay Simulator.
Models how initial user curiosity or change aversion artificially distorts metrics
in early days of an experiment and demonstrates the danger of premature victory.
"""

from typing import Dict, List, Tuple
import math
import numpy as np
import pandas as pd
from scipy import stats


def simulate_novelty_decay(
    n_days: int = 14,
    daily_traffic_per_arm: int = 1000,
    baseline_rate: float = 0.10,
    steady_state_lift: float = 0.04,
    initial_novelty_boost: float = 0.25,
    decay_half_life_days: float = 3.0,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Simulates an A/B test where the treatment suffers from a decaying novelty effect.
    
    True lift on day t:
    Lift(t) = steady_state_lift + initial_novelty_boost * exp(-lambda * (t - 1))
    where lambda = ln(2) / decay_half_life_days
    
    Parameters
    ----------
    n_days : int, default=14
        Duration of simulated test.
    daily_traffic_per_arm : int, default=1000
        Users arriving per variant each day.
    baseline_rate : float, default=0.10
        True control conversion rate.
    steady_state_lift : float, default=0.04
        True long-term steady state lift (+4%).
    initial_novelty_boost : float, default=0.25
        Initial novelty spike (+25% extra lift on Day 1).
    decay_half_life_days : float, default=3.0
        Half-life in days over which the novelty boost diminishes.
    """
    rng = np.random.default_rng(random_state)
    lam = math.log(2.0) / max(0.5, decay_half_life_days)

    records = []
    cum_conv_c = 0
    cum_conv_t = 0
    cum_n_c = 0
    cum_n_t = 0

    for day in range(1, n_days + 1):
        # Calculate true lift for this specific day
        novelty_component = initial_novelty_boost * math.exp(-lam * (day - 1))
        daily_true_lift = steady_state_lift + novelty_component
        daily_p_treatment = np.clip(baseline_rate * (1.0 + daily_true_lift), 0.001, 0.99)

        # Simulate day's cohort
        events_c = rng.binomial(n=1, p=baseline_rate, size=daily_traffic_per_arm)
        events_t = rng.binomial(n=1, p=daily_p_treatment, size=daily_traffic_per_arm)

        day_conv_c = int(np.sum(events_c))
        day_conv_t = int(np.sum(events_t))

        # Accumulate totals
        cum_conv_c += day_conv_c
        cum_conv_t += day_conv_t
        cum_n_c += daily_traffic_per_arm
        cum_n_t += daily_traffic_per_arm

        rate_c_cum = cum_conv_c / cum_n_c
        rate_t_cum = cum_conv_t / cum_n_t
        cum_rel_lift = (rate_t_cum - rate_c_cum) / rate_c_cum

        # Compute cumulative p-value
        p_pool = (cum_conv_c + cum_conv_t) / (cum_n_c + cum_n_t)
        se_pool = math.sqrt(2 * p_pool * (1 - p_pool) / cum_n_c)
        z_stat = (rate_t_cum - rate_c_cum) / (se_pool + 1e-12)
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))

        records.append({
            "day": day,
            "daily_true_lift_pct": round(daily_true_lift * 100, 2),
            "novelty_extra_pct": round(novelty_component * 100, 2),
            "daily_rate_control": round(day_conv_c / daily_traffic_per_arm * 100, 2),
            "daily_rate_treatment": round(day_conv_t / daily_traffic_per_arm * 100, 2),
            "cum_users_per_arm": cum_n_c,
            "cum_rate_control_pct": round(rate_c_cum * 100, 2),
            "cum_rate_treatment_pct": round(rate_t_cum * 100, 2),
            "cum_observed_lift_pct": round(cum_rel_lift * 100, 2),
            "cum_p_value": float(p_val),
            "is_significant": bool(p_val < 0.05),
        })

    df_timeline = pd.DataFrame(records)

    day2_lift = df_timeline.loc[df_timeline["day"] == 2, "cum_observed_lift_pct"].values[0]
    final_lift = df_timeline.loc[df_timeline["day"] == n_days, "cum_observed_lift_pct"].values[0]

    return {
        "df_timeline": df_timeline,
        "day2_cumulative_lift": day2_lift,
        "final_cumulative_lift": final_lift,
        "decay_percentage": round(((day2_lift - final_lift) / day2_lift) * 100, 1) if day2_lift > 0 else 0.0,
        "steady_state_lift_pct": steady_state_lift * 100,
    }
