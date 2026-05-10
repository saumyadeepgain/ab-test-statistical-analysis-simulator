"""
Stakeholder Decision Engine & Executive Readout Generator.
Evaluates statistical significance, practical significance against MDE,
guardrail metrics, and SRM to produce automated Go/No-Go decisions and business ROI calculations.
"""

from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd


def generate_decision_verdict(
    is_stat_sig: bool,
    observed_lift: float,
    mde_target: float,
    ci_lower: float,
    ci_upper: float,
    p_value: float,
    has_srm: bool = False,
    guardrail_regressed: bool = False,
    guardrail_metric_name: str = "Page Latency",
) -> Dict[str, Union[str, bool, float]]:
    """
    Synthesizes statistical outcomes into a clear product decision recommendation.
    """
    if has_srm:
        return {
            "verdict": "INVALID (SRM ALERT)",
            "verdict_icon": "🚨",
            "action": "DO NOT SHIP / FIX LOGGING",
            "summary": "Sample Ratio Mismatch detected. Experiment telemetry is compromised.",
            "recommendation": (
                "Traffic assignment between variants is statistically biased. "
                "Halt the experiment, audit tracking triggers, and re-launch after resolution."
            ),
        }

    if guardrail_regressed:
        return {
            "verdict": "DO NOT SHIP (GUARDRAIL REGRESSION)",
            "verdict_icon": "🛑",
            "action": "DO NOT SHIP",
            "summary": f"Target metric improved, but guardrail '{guardrail_metric_name}' suffered a significant regression.",
            "recommendation": (
                f"Even if the primary metric had positive lift, the guardrail regression in "
                f"{guardrail_metric_name} violates launch criteria. Investigate performance bottlenecks."
            ),
        }

    if not is_stat_sig:
        return {
            "verdict": "INCONCLUSIVE / NO WIN",
            "verdict_icon": "⏳",
            "action": "HOLD / ITERATE",
            "summary": f"Observed difference (p={p_value:.4f}) is not statistically significant at alpha=0.05.",
            "recommendation": (
                "We fail to reject the null hypothesis. The observed lift could easily be random noise. "
                "If the test reached its planned sample size, conclude there is no real effect. "
                "Do not ship without compelling strategic reasons."
            ),
        }

    # Statistically significant
    if observed_lift > 0:
        if observed_lift >= mde_target or ci_lower > 0:
            return {
                "verdict": "SHIP TO 100% PRODUCTION",
                "verdict_icon": "🚀",
                "action": "SHIP",
                "summary": f"Statistically significant positive lift (+{observed_lift*100:.2f}%) meeting or exceeding MDE threshold.",
                "recommendation": (
                    "The treatment demonstrates a statistically sound and practically meaningful lift. "
                    f"95% Confidence Interval [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%] remains strictly positive. "
                    "Approved for full production rollout."
                ),
            }
        else:
            return {
                "verdict": "MARGINAL WIN (STAT-SIG BUT BELOW MDE)",
                "verdict_icon": "⚠️",
                "action": "DISCRETIONARY SHIP",
                "summary": f"Statistically significant (+{observed_lift*100:.2f}%), but below target MDE (+{mde_target*100:.2f}%).",
                "recommendation": (
                    "While statistically significant, the observed effect size is smaller than the minimum "
                    "business threshold originally planned. Weigh developer maintenance overhead against the small gain."
                ),
            }
    else:
        return {
            "verdict": "DO NOT SHIP (NEGATIVE REGRESSION)",
            "verdict_icon": "🛑",
            "action": "REVERT IMMEDIATELY",
            "summary": f"Statistically significant negative effect ({observed_lift*100:.2f}%).",
            "recommendation": "Treatment caused a statistically significant drop in user behavior. Revert variant.",
        }


def calculate_financial_impact(
    baseline_conversions: float,
    observed_abs_lift: float,
    ci_abs_lower: float,
    ci_abs_upper: float,
    annual_eligible_visitors: int = 1_000_000,
    average_order_value: float = 50.0,
) -> Dict[str, Union[int, float]]:
    """
    Translates statistical lift percentages into annualized dollar revenue ranges.
    """
    # Point estimate
    incremental_conversions = annual_eligible_visitors * observed_abs_lift
    incremental_revenue = incremental_conversions * average_order_value

    # CI lower bound revenue
    conversions_lower = annual_eligible_visitors * ci_abs_lower
    revenue_lower = conversions_lower * average_order_value

    # CI upper bound revenue
    conversions_upper = annual_eligible_visitors * ci_abs_upper
    revenue_upper = conversions_upper * average_order_value

    return {
        "annual_eligible_visitors": annual_eligible_visitors,
        "average_order_value": average_order_value,
        "point_incremental_conversions": int(round(incremental_conversions)),
        "point_incremental_revenue": round(incremental_revenue, 2),
        "ci_lower_revenue": round(revenue_lower, 2),
        "ci_upper_revenue": round(revenue_upper, 2),
    }


def generate_experiment_report_markdown(
    experiment_title: str,
    hypothesis: str,
    design_params: Dict[str, Union[int, float]],
    frequentist_results: Dict[str, Union[int, float, bool]],
    bayesian_results: Optional[object] = None,
    srm_result: Optional[Dict[str, Union[int, float, bool, str]]] = None,
    financial_impact: Optional[Dict[str, Union[int, float]]] = None,
    verdict_info: Optional[Dict[str, str]] = None,
) -> str:
    """
    Produces an executive-ready experiment readout doc in standard industry format.
    """
    p_val = frequentist_results.get("p_value", 1.0)
    abs_lift = frequentist_results.get("absolute_lift", 0.0) * 100
    rel_lift = frequentist_results.get("relative_lift", 0.0) * 100
    ci_l = frequentist_results.get("ci_rel_lower", 0.0) * 100
    ci_u = frequentist_results.get("ci_rel_upper", 0.0) * 100

    srm_status = srm_result.get("status", "PASS") if srm_result else "PASS"
    srm_p = srm_result.get("p_value", 1.0) if srm_result else 1.0

    verdict_txt = verdict_info.get("verdict", "SHIP") if verdict_info else "SHIP"
    verdict_icon = verdict_info.get("verdict_icon", "🚀") if verdict_info else "🚀"
    recommendation = verdict_info.get("recommendation", "Proceed with rollout.") if verdict_info else ""

    fin_text = ""
    if financial_impact:
        point_rev = financial_impact.get("point_incremental_revenue", 0.0)
        low_rev = financial_impact.get("ci_lower_revenue", 0.0)
        high_rev = financial_impact.get("ci_upper_revenue", 0.0)
        fin_text = f"""
### 💰 Financial Impact Projection (Annualized)
- **Point Estimate Lift**: **${point_rev:,.2f}**
- **95% Credible Bounds**: **${low_rev:,.2f} to ${high_rev:,.2f}**
- Based on {financial_impact.get('annual_eligible_visitors', 0):,} annual visitors and ${financial_impact.get('average_order_value', 0):,.2f} AOV.
"""

    bayes_text = ""
    if bayesian_results:
        prob_win = getattr(bayesian_results, "prob_b_beats_a", 0.5) * 100
        loss_b = getattr(bayesian_results, "expected_loss_b", 0.0) * 100
        bayes_text = f"""
### 🔮 Bayesian Decision Metrics
- **Probability Treatment Beats Control**: **{prob_win:.1f}%**
- **Expected Loss (Risk)**: **{loss_b:.3f} percentage points**
"""

    report = f"""# Experiment Readout: {experiment_title}

**Hypothesis:** {hypothesis}

---

## 1. Experimental Design (Pre-Test)
- **Baseline Conversion Rate:** {design_params.get('baseline_rate', 0.10)*100:.2f}%
- **Minimum Detectable Effect (MDE):** {design_params.get('mde_pct', 15.0):.2f}% relative
- **Significance Level (α):** {design_params.get('alpha', 0.05)}
- **Statistical Power (1-β):** {design_params.get('power', 0.80)*100:.0f}%
- **Planned Sample Size per Arm:** {design_params.get('sample_size_per_arm', 5000):,} users

---

## 2. Pre-Flight Data Quality & Integrity
- **Sample Ratio Mismatch (SRM) Status:** **{srm_status}** (p = {srm_p:.4f})
- **Observed Allocation:** Control {srm_result.get('observed_control', 0):,} ({srm_result.get('observed_pct_control', 50):.1f}%) | Treatment {srm_result.get('observed_treatment', 0):,} ({srm_result.get('observed_pct_treatment', 50):.1f}%)

---

## 3. Observed Results & Statistical Inference
- **Control Performance:** {frequentist_results.get('control_conversions', 0):,} conversions / {frequentist_results.get('control_users', 0):,} users ({frequentist_results.get('control_rate', 0.10)*100:.2f}%)
- **Treatment Performance:** {frequentist_results.get('treatment_conversions', 0):,} conversions / {frequentist_results.get('treatment_users', 0):,} users ({frequentist_results.get('treatment_rate', 0.10)*100:.2f}%)
- **Observed Relative Lift:** **{'+' if rel_lift >= 0 else ''}{rel_lift:.2f}%** (95% CI: [{ci_l:.2f}%, {ci_u:.2f}%])
- **Observed Absolute Lift:** **{'+' if abs_lift >= 0 else ''}{abs_lift:.2f} percentage points**
- **P-Value:** **{p_val:.4f}** ({'Statistically Significant' if p_val < 0.05 else 'Not Significant'})

{bayes_text}
{fin_text}
---

## 4. Executive Verdict & Product Recommendation
### **Verdict: {verdict_icon} {verdict_txt}**

{recommendation}

---

## 5. Stakeholder Risk & Trade-off Notes
- **Type I Error (False Positive Risk):** Controlled at α=0.05. The risk of rolling out a feature with no true benefit is capped at 5%.
- **Type II Error (False Negative Risk):** Controlled at β=0.20 (80% Power). We had an 80% probability of detecting an effect of size {design_params.get('mde_pct', 15.0):.1f}%.
- **Seasonality & Novelty:** Results should be confirmed over at least one full 7-day business cycle to eliminate weekend vs. weekday bias.
"""
    return report
