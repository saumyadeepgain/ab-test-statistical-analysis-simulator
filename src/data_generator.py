"""
Synthetic Experiment Data Generator.
Simulates realistic user-level experimentation cohorts with binary conversions,
continuous revenue with realistic positive skew, pre-experiment covariates for CUPED,
traffic timestamps, guardrail metrics, and configurable Sample Ratio Mismatch (SRM).
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class SyntheticExperiment:
    """Container for simulated experiment data and cohort metadata."""
    df: pd.DataFrame
    baseline_p: float
    treatment_p: float
    true_lift_relative: float
    traffic_split: float
    has_srm: bool
    srm_true_ratio: float


class ExperimentDataGenerator:
    """
    Generates synthetic A/B test data reflecting real-world product distributions.
    """

    def __init__(self, seed: Optional[int] = 42):
        self.rng = np.random.default_rng(seed)

    def generate_experiment(
        self,
        n_users: int = 10000,
        baseline_p: float = 0.10,
        mde_relative: float = 0.15,
        traffic_split: float = 0.5,
        srm_actual_split: Optional[float] = None,
        revenue_baseline_mean: float = 45.0,
        revenue_log_sigma: float = 0.8,
        covariate_correlation: float = 0.65,
        duration_days: int = 14,
        guardrail_latency_diff_ms: float = 0.0,
    ) -> SyntheticExperiment:
        """
        Generates a synthetic A/B experiment dataframe.
        
        Parameters
        ----------
        n_users : int
            Total users arriving during the test period.
        baseline_p : float
            Control group conversion probability.
        mde_relative : float
            True relative lift in treatment (e.g. 0.15 = +15% conversion lift).
            Set to 0.0 for A/A null test.
        traffic_split : float
            Configured/intended fraction routed to treatment (e.g., 0.5 for 50/50).
        srm_actual_split : float, optional
            Actual delivery split if broken/mismatched (e.g., 0.47 instead of 0.50).
            If None, equals traffic_split.
        revenue_baseline_mean : float
            Average order value / spend among converters.
        revenue_log_sigma : float
            Shape parameter for log-normal spending distribution (creates long-tail).
        covariate_correlation : float
            Correlation between pre-experiment metric (X) and experiment metric (Y) for CUPED.
        duration_days : int
            Number of days over which visitors arrived.
        guardrail_latency_diff_ms : float
            Simulated change in latency for treatment (e.g. +120ms regression).
        """
        actual_split = srm_actual_split if srm_actual_split is not None else traffic_split
        has_srm = abs(actual_split - traffic_split) > 0.005

        # 1. Variant assignment
        is_treatment = self.rng.binomial(n=1, p=actual_split, size=n_users)
        group = np.where(is_treatment == 1, "treatment", "control")

        # 2. Arrival timeline (days 1 to duration_days)
        arrival_day = self.rng.integers(1, duration_days + 1, size=n_users)
        arrival_day = np.sort(arrival_day)  # sequential ordering

        # 3. Pre-experiment baseline metrics (historical 30-day activity & spend)
        covariate_pre = self.rng.lognormal(mean=2.5, sigma=0.7, size=n_users)
        z_pre = (covariate_pre - np.mean(covariate_pre)) / (np.std(covariate_pre) + 1e-9)

        # Continuous engagement metric (e.g. session minutes or engagement index)
        # Directly calibrated to covariate_correlation (rho) for clean CUPED demonstration
        rho = np.clip(covariate_correlation, 0.0, 0.95)
        independent_noise = self.rng.normal(0, 1, size=n_users)
        correlated_factor = rho * z_pre + np.sqrt(1.0 - rho**2) * independent_noise
        
        # Treatment effect on continuous engagement
        treatment_engagement_lift = 5.0 * mde_relative if mde_relative > 0 else 0.0
        post_activity = 50.0 + (is_treatment * treatment_engagement_lift) + 15.0 * correlated_factor
        post_activity = np.clip(post_activity, 5.0, 250.0)

        # 4. Conversion probability per user
        p_treatment = baseline_p * (1.0 + mde_relative)
        p_user = np.where(is_treatment == 1, p_treatment, baseline_p)

        # Propensity shift from pre-activity
        propensity_shift = 0.03 * np.clip(z_pre, -2, 2)
        adjusted_p = np.clip(p_user + propensity_shift, 0.005, 0.99)
        converted = self.rng.binomial(n=1, p=adjusted_p)

        # 5. Continuous Spend / Revenue
        mu_log = np.log(revenue_baseline_mean) - (revenue_log_sigma**2) / 2.0
        treatment_spend_multiplier = 1.0 + (0.05 * mde_relative)
        base_spend = np.exp(mu_log + revenue_log_sigma * (0.6 * correlated_factor + 0.4 * independent_noise))
        spend = np.where(
            is_treatment == 1,
            base_spend * treatment_spend_multiplier,
            base_spend,
        )
        revenue = np.where(converted == 1, np.round(spend, 2), 0.0)
        pre_revenue = np.where(covariate_pre > np.median(covariate_pre), np.round(base_spend * 0.9, 2), 0.0)

        # 6. Guardrail metric: Page Load Latency (ms)
        base_latency = self.rng.normal(loc=450.0, scale=80.0, size=n_users)
        latency = np.where(
            is_treatment == 1,
            np.clip(base_latency + guardrail_latency_diff_ms, 50, 2500),
            np.clip(base_latency, 50, 2500),
        )

        user_ids = [f"usr_{i:07d}" for i in range(1, n_users + 1)]

        df = pd.DataFrame({
            "user_id": user_ids,
            "group": group,
            "is_treatment": is_treatment,
            "arrival_day": arrival_day,
            "pre_experiment_activity": np.round(covariate_pre, 2),
            "activity_score": np.round(post_activity, 2),
            "pre_revenue": pre_revenue,
            "converted": converted,
            "revenue": revenue,
            "page_latency_ms": np.round(latency, 1),
        })

        return SyntheticExperiment(
            df=df,
            baseline_p=baseline_p,
            treatment_p=p_treatment,
            true_lift_relative=mde_relative,
            traffic_split=traffic_split,
            has_srm=has_srm,
            srm_true_ratio=actual_split,
        )

    @classmethod
    def get_preset_scenario(cls, preset_name: str, n_users: int = 15000, seed: int = 42) -> SyntheticExperiment:
        """
        Returns a pre-configured realistic industry scenario.
        Presets:
          - 'ecommerce_checkout': CTA redesign on checkout page (baseline 12%, +15% lift)
          - 'mobile_game_retention': Push notification test (baseline 38%, +4% lift)
          - 'pricing_arpu': Pricing tier change (+8% revenue lift, continuous skew)
          - 'broken_srm_experiment': Experiment suffering from redirect bot-filter SRM (47/53 split)
        """
        gen = cls(seed=seed)
        if preset_name == "ecommerce_checkout":
            return gen.generate_experiment(
                n_users=n_users,
                baseline_p=0.12,
                mde_relative=0.15,
                traffic_split=0.50,
                revenue_baseline_mean=68.50,
                revenue_log_sigma=0.9,
                covariate_correlation=0.70,
                guardrail_latency_diff_ms=15.0,
            )
        elif preset_name == "mobile_game_retention":
            return gen.generate_experiment(
                n_users=n_users,
                baseline_p=0.38,
                mde_relative=0.04,
                traffic_split=0.50,
                revenue_baseline_mean=12.0,
                revenue_log_sigma=1.2,
                covariate_correlation=0.55,
                guardrail_latency_diff_ms=0.0,
            )
        elif preset_name == "pricing_arpu":
            return gen.generate_experiment(
                n_users=n_users,
                baseline_p=0.08,
                mde_relative=0.10,
                traffic_split=0.50,
                revenue_baseline_mean=115.0,
                revenue_log_sigma=1.1,
                covariate_correlation=0.75,
                guardrail_latency_diff_ms=30.0,
            )
        elif preset_name == "broken_srm_experiment":
            return gen.generate_experiment(
                n_users=n_users,
                baseline_p=0.10,
                mde_relative=0.12,
                traffic_split=0.50,
                srm_actual_split=0.472,  # Definite SRM violation
                revenue_baseline_mean=50.0,
                guardrail_latency_diff_ms=450.0,
            )
        else:
            raise ValueError(f"Unknown preset: {preset_name}")
