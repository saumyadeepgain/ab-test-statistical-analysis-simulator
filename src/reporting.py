"""
Stakeholder Decision Engine & Executive Readout Generator.
Evaluates statistical significance, practical significance against MDE,
guardrail metrics, and SRM to produce illustrative review flags and conditional revenue scenarios.
"""

from typing import Dict, Optional, Union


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
    Synthesizes statistical outcomes into review flags; never authorizes rollout.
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
            "summary": f"Guardrail '{guardrail_metric_name}' breached its launch threshold.",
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
            "summary": f"Observed difference (p={p_value:.4f}) is not statistically significant at the selected threshold.",
            "recommendation": (
                "We fail to reject the null hypothesis. The observed lift could easily be random noise. "
                "Check the confidence interval for effects that still matter to the business. "
                "Do not ship without compelling strategic reasons."
            ),
        }

    # Statistically significant
    if observed_lift > 0:
        if observed_lift >= mde_target and ci_lower > 0:
            return {
                "verdict": "POSITIVE SIGNAL / REVIEW REQUIRED",
                "verdict_icon": "⚠️",
                "action": "REVIEW REQUIRED",
                "summary": f"Statistically significant positive lift (+{observed_lift*100:.2f}%) meeting or exceeding MDE threshold.",
                "recommendation": (
                    "The illustrative point estimate meets the design MDE, not a validated business decision threshold. "
                    f"Confidence interval [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%] remains strictly positive. "
                    "No rollout approval; independently validate design, worthwhile effect, guardrails, and business risks."
                ),
            }
        else:
            return {
                "verdict": "REVIEW EFFECT SIZE",
                "verdict_icon": "⚠️",
                "action": "REVIEW REQUIRED",
                "summary": f"Statistically significant (+{observed_lift*100:.2f}%), review the target (+{mde_target*100:.2f}%) and interval.",
                "recommendation": (
                    "Check whether the interval and lift justify the "
                    "further investigation after accounting for costs. No rollout approval."
                ),
            }
    else:
        return {
            "verdict": "DO NOT SHIP (NEGATIVE REGRESSION)",
            "verdict_icon": "🛑",
            "action": "DO NOT SHIP",
            "summary": f"Statistically significant negative effect ({observed_lift*100:.2f}%).",
            "recommendation": "The illustrative comparison shows a negative signal. Investigate and independently validate before any operational change.",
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
    Illustrative annualized gross revenue scenario using fixed traffic and order value; not a forecast, profit estimate or observed revenue.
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
    Produces an educational review-only readout; no rollout authorization.
    """
    p_val = frequentist_results.get("p_value", 1.0)
    abs_lift = frequentist_results.get("absolute_lift", 0.0) * 100
    rel_lift = frequentist_results.get("relative_lift", 0.0) * 100
    ci_l = frequentist_results.get("ci_rel_lower", 0.0) * 100
    ci_u = frequentist_results.get("ci_rel_upper", 0.0) * 100

    alpha = float(frequentist_results.get("alpha", design_params.get("alpha", 0.05)))
    power = float(design_params.get("power", 0.80))
    confidence = f"{1-alpha:.0%}"
    srm = srm_result or {}
    srm_status = srm.get("status", "NOT CHECKED")
    srm_p = f"{srm['p_value']:.4f}" if "p_value" in srm else "not available"
    supplied = verdict_info or {}
    allowed = {"INVALID (SRM ALERT)", "DO NOT SHIP (GUARDRAIL REGRESSION)",
               "INCONCLUSIVE / NO WIN", "POSITIVE SIGNAL / REVIEW REQUIRED",
               "REVIEW EFFECT SIZE", "DO NOT SHIP (NEGATIVE REGRESSION)"}
    verdict_txt = supplied.get("verdict", "REVIEW REQUIRED")
    if verdict_txt not in allowed:
        verdict_txt = "REVIEW REQUIRED"
    if not srm_result and verdict_txt not in {"INVALID (SRM ALERT)", "DO NOT SHIP (GUARDRAIL REGRESSION)", "DO NOT SHIP (NEGATIVE REGRESSION)"}:
        verdict_txt = "REVIEW REQUIRED"
    verdict_icon = "⚠️"
    recommendation = "No rollout approval. Verify experiment design, data integrity, adverse guardrails and business trade-offs independently."

    fin_text = ""
    if financial_impact:
        point_rev = financial_impact.get("point_incremental_revenue", 0.0)
        low_rev = financial_impact.get("ci_lower_revenue", 0.0)
        high_rev = financial_impact.get("ci_upper_revenue", 0.0)
        fin_text = f"""
### 💰 Illustrative Annualized Gross Revenue Scenario
- **Point Estimate Lift**: **${point_rev:,.2f}**
- **{confidence} conversion-effect confidence limits translated to gross revenue**: **${low_rev:,.2f} to ${high_rev:,.2f}**
- Based on {financial_impact.get('annual_eligible_visitors', 0):,} annual visitors and ${financial_impact.get('average_order_value', 0):,.2f} AOV (assumed constant). This is not observed revenue, profit, an expected return or a forecast; ignores uncertainty in traffic, AOV, cost and future effect.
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

**Educational review only — no production approval.**

---

## 1. Experimental Design (Pre-Test)
- **Baseline Conversion Rate:** {design_params.get('baseline_rate', 0.10)*100:.2f}%
- **Minimum Detectable Effect (MDE):** {design_params.get('mde_pct', 15.0):.2f}% relative
- **Significance Level (α):** {alpha:.0%}
- **Statistical Power (1-β):** {power:.0%}
- **Planned Sample Size per Arm:** {design_params.get('sample_size_per_arm', 5000):,} users

---

## 2. Pre-Flight Data Quality & Integrity
- **Sample Ratio Mismatch (SRM) Status:** **{srm_status}** (p = {srm_p})
- **Observed Allocation:** Control {srm.get('observed_control', 'unknown')} | Treatment {srm.get('observed_treatment', 'unknown')}

---

## 3. Observed Results & Statistical Inference
- **Control Performance:** {frequentist_results.get('control_conversions', 0):,} conversions / {frequentist_results.get('control_users', 0):,} users ({frequentist_results.get('control_rate', 0.10)*100:.2f}%)
- **Treatment Performance:** {frequentist_results.get('treatment_conversions', 0):,} conversions / {frequentist_results.get('treatment_users', 0):,} users ({frequentist_results.get('treatment_rate', 0.10)*100:.2f}%)
- **Observed Relative Lift:** **{'+' if rel_lift >= 0 else ''}{rel_lift:.2f}%** ({confidence} CI: [{ci_l:.2f}%, {ci_u:.2f}%])
- **Observed Absolute Lift:** **{'+' if abs_lift >= 0 else ''}{abs_lift:.2f} percentage points**
- **P-Value:** **{p_val:.4f}** ({'Statistically Significant' if p_val < alpha else 'Not Significant'})

{bayes_text}
{fin_text}
---

## 4. Executive Verdict & Product Recommendation
### **Verdict: {verdict_icon} {verdict_txt}**

{recommendation}

---

## 5. Stakeholder Risk & Trade-off Notes
- **Type I Error (False Positive Risk):** Nominal α={alpha:.0%} under the null for a valid pre-specified fixed-horizon test and its assumptions; not the probability that this treatment has no benefit or that a rollout is unsafe.
- **Type II Error (False Negative Risk):** Planned β={1-power:.0%} ({power:.0%} power), under design assumptions and the planned sample size, for an effect of size {design_params.get('mde_pct', 15.0):.1f}%.
- **Seasonality & Novelty:** Results should be confirmed over at least one full 7-day business cycle to help assess weekday patterns; this does not eliminate seasonality or novelty bias.
"""
    return report
