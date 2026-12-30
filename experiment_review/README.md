# Fixed-horizon aggregate decision review

An additional case study in product experimentation: a significant increase in a primary conversion metric is not enough to justify a launch if customer harm is uncertain, the assignment is suspect, or the practical increase is too small.

Open tab **10. Fixed-horizon review** in the existing Streamlit app. The interface accepts synthetic counts and absolute percentage-point margins, evaluates one declared final read and exports a decision JSON. It leaves all older simulator engines intact. The independent Python function supports one primary binary benefit plus 1–5 adverse binary guardrails, sharing complete assigned-user denominators.

### Method and decision rules

Assume independently randomized unique users with Bernoulli assignment and independent users within each arm, one binary observation per endpoint per assigned user, no post-assignment exclusion or missing outcomes, and a fixed endpoint list, margins, α and horizon chosen before looking at outcomes. Guardrails are adverse events, so larger rates are worse.

1. The exact two-sided **binomial SRM test** checks assigned treatment count against the planned treatment probability. This is not appropriate for fixed-quota or cluster assignment; a passing check does not establish telemetry validity.
2. Refuse interpretation if SRM is flagged, the final-read assertion is missing, or either plan minimum is unmet. Aggregate values cannot prove the plan was predeclared or the actual horizon completed; the exercise requires a truthful assertion.
3. For `m` endpoints and family error budget α, calculate each of the `2m` binomial arm intervals using the two-sided Clopper–Pearson method at per-arm error α/(2m). For sample successes k from n, the beta quantiles have parameters (k,n−k+1) for the lower tail and (k+1,n−k) for upper; use exact 0/1 limits at boundaries. A union bound implies simultaneous coverage at least 1−α of the arm probabilities (under the stated marginal binomial assumptions, no independence between endpoint estimates required). Hence each risk difference has a conservative simultaneous interval `[treatment lower − control upper, treatment upper − control lower]`.
4. Candidate for human review only when primary lower bound **exceeds** its predeclared minimum worthwhile positive change and **every** adverse guardrail upper bound is at most its permitted increase. If any guardrail lower bound exceeds its limit, or primary upper bound is no greater than the benefit margin, do not advance. Otherwise hold as uncertain; failure to establish harm is not evidence of safety.

This conservative procedure can have low power, especially for rare outcomes and several endpoints. MDE remains a design/power target, not a minimum worthwhile margin. The SRM test has a separate diagnostic threshold; it is not part of the confidence interval family. No assertion of posterior success probability, continuous monitoring validity, causal quality beyond assumptions, or measured ROI.

## Synthetic walkthrough

12,000 independent users in each arm, family α=5%, allocation 50/50, 10,000 minimum planned per arm, one declared final read:

| Endpoint | Control events | Treatment events | T−C (pp) | Simultaneous conservative bounds (pp) | Threshold |
|---|---:|---:|---:|---:|---:|
| Primary success | 1,200 | 1,800 | +5.000 | [+3.407,+6.589] | Benefit >1 pp |
| Support complaints | 240 | 250 | +0.083 | [−0.607,+0.773] | Harm ≤1 pp |
| Refund requests | 120 | 125 | +0.042 | [−0.452,+0.535] | Harm ≤1 pp |

These synthetic counts meet the margin criteria. SRM p=1.0. The result is `CANDIDATE_FOR_HUMAN_REVIEW`, not permission to launch. Set final-read assertion false to hold, a complaint harm limit of 0 pp to hold (uncertain harm), or increase treatment complaints to 900 under a 1 pp limit to decline advancement. No real customer outcomes, deployment, or gains are claimed.

## Use the engine independently

From the repository root, with SciPy installed:

```python
from experiment_review.engine import Endpoint, review_fixed_horizon

result = review_fixed_horizon(
    control_users=12000, treatment_users=12000,
    min_control_users=10000, min_treatment_users=10000,
    treatment_allocation=.5, family_alpha=.05, srm_alpha=.001,
    primary=Endpoint("Primary success",1200,1800,.01),
    guardrails=[Endpoint("Support complaints",240,250,.01),
                Endpoint("Refund requests",120,125,.01)],
    final_read=True,
)
print(result["decision"])
```

All fractions are decimal proportions, not percent; the UI converts explicitly. Input validation rejects nonintegral/bool counts, counts outside denominators, missing/duplicate guardrails, invalid margins, nonfinite settings and unsupported sample sizes. Incomplete/SRM-invalid results omit outcome intervals entirely. JSON is synthetic aggregate output only.

```sh
python -m unittest discover -s tests -p test_fixed_horizon.py -v
```

The deterministic unit tests cover exact interval endpoints, enumerated small-sample binomial coverage and risk-difference coverage, incomplete records, SRM, uncertain harm, high harm, benefit below margin, zero/all-success outcomes, invalid inputs and interval widening when adding endpoints. They exercise computations, not claim external performance. The optional Streamlit AppTest (`python -m unittest discover -s tests -p test_fixed_horizon_ui.py -v`) exercises the form, refusal, candidate table, rerun persistence and invalid input. The previous app still uses its existing dependency list and its tests should be run in the documented full environment.

## References

- [SciPy: exact Clopper–Pearson confidence interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html)
- [SciPy: two-sided exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)
- [NIST exact binomial](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm)

## Offline visual decision card

Open [fixed_horizon_review.html](fixed_horizon_review.html) locally. It renders only the already-saved synthetic aggregate result with a common percentage-point scale, interval and predeclared margin for each endpoint. Regenerate from the repository root with `python experiment_review/render_review.py` (standard library only). It is a static visual, separate from the ten-tab Streamlit application. The audit checked exact fixture replay and desktop/mobile Chromium rendering (1440, 390 and 360 px; no document overflow, uncaught page errors or external requests). This does not establish current live website or production readiness.
