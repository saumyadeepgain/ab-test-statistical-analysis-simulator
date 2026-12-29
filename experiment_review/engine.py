"""Conservative, fixed-horizon binary-outcome decision review.

Uses exact per-arm Clopper–Pearson intervals and Bonferroni over all arm
proportions, then subtracts opposite interval endpoints. No live action.
"""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Integral, Real
from math import isfinite
from scipy.stats import beta, binomtest

MAX_N = 10_000_000

def _integer(value, name, lo=0, hi=MAX_N):
    if isinstance(value,bool) or not isinstance(value, Integral) or not lo <= value <= hi:
        raise ValueError(f"{name}: integer in [{lo}, {hi}] required")
    return int(value)

def _fraction(value, name, lo=0.0, hi=1.0, exclusive=False):
    if isinstance(value,bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name}: finite number required")
    if not ((lo < value < hi) if exclusive else (lo <= value <= hi)):
        raise ValueError(f"{name}: outside allowed range")
    return float(value)

@dataclass(frozen=True)
class Endpoint:
    name: str
    control_events: int
    treatment_events: int
    margin: float    # Absolute proportion difference: minimum benefit or max acceptable harm.

def exact_binomial_ci(k: int, n: int, alpha: float):
    """Two-sided exact Clopper–Pearson interval at confidence 1-alpha."""
    n=_integer(n,"n",1);k=_integer(k,"events",0,n)
    alpha=_fraction(alpha,"interval alpha",exclusive=True)
    lo=0.0 if k==0 else float(beta.ppf(alpha/2,k,n-k+1))
    hi=1.0 if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))
    if not (0<=lo<=k/n<=hi<=1):
        raise ArithmeticError("Could not compute valid binomial interval")
    return lo,hi

def _endpoint(ep,nc,nt,arm_alpha,kind):
    if not isinstance(ep,Endpoint) or not isinstance(ep.name,str) or not ep.name.strip() or len(ep.name)>120:
        raise ValueError("Endpoint name and counts required; names at most 120 characters")
    c=_integer(ep.control_events,f"{ep.name} control events",0,nc)
    t=_integer(ep.treatment_events,f"{ep.name} treatment events",0,nt)
    margin=_fraction(ep.margin,f"{ep.name} margin")
    cl,ch=exact_binomial_ci(c,nc,arm_alpha);tl,th=exact_binomial_ci(t,nt,arm_alpha)
    lo,hi=tl-ch,th-cl
    if kind=="benefit":
        verdict=("Meets benefit margin" if lo>margin else
                 "Benefit margin excluded" if hi<=margin else "Uncertain benefit")
    else:
        verdict=("Meets harm limit" if hi<=margin else
                 "Harm limit breached" if lo>margin else "Uncertain harm")
    return {"name":ep.name,"kind":kind,"control_events":c,"treatment_events":t,
            "control_rate":c/nc,"treatment_rate":t/nt,"difference":t/nt-c/nc,
            "lower":lo,"upper":hi,"margin":margin,"assessment":verdict}

def review_fixed_horizon(*, control_users: int, treatment_users: int,
                         min_control_users: int, min_treatment_users: int,
                         treatment_allocation: float, family_alpha: float,
                         srm_alpha: float, primary: Endpoint, guardrails,
                         final_read: bool):
    """Review one final synthetic aggregate read. Fractions, not percentages.

    Independent Bernoulli randomized users, identical denominators on endpoints;
    guardrail events are adverse. Fixed horizon and plan membership are asserted,
    not independently established from aggregate counts.
    """
    nc=_integer(control_users,"control users",1);nt=_integer(treatment_users,"treatment users",1)
    pc=_integer(min_control_users,"planned control users",1);pt=_integer(min_treatment_users,"planned treatment users",1)
    allocation=_fraction(treatment_allocation,"treatment allocation",.001,.999)
    alpha=_fraction(family_alpha,"family alpha",.001,.2)
    alpha_srm=_fraction(srm_alpha,"SRM alpha",.000001,.05)
    if not isinstance(final_read,bool):raise ValueError("final_read must be boolean")
    if not isinstance(guardrails,(list,tuple)) or not 1<=len(guardrails)<=5:
        raise ValueError("Predeclare one to five adverse binary guardrails")
    points=[primary,*guardrails]
    if any(not isinstance(x,Endpoint) or not isinstance(x.name,str) or not x.name.strip() or len(x.name)>120 for x in points):
        raise ValueError("Endpoint name and counts required")
    if len({x.name.casefold().strip() for x in points})!=len(points):
        raise ValueError("Endpoint names must be distinct")
    m=len(points);arm_alpha=alpha/(2*m)
    # Validate actual metrics before interpreting any p-value.
    results=[_endpoint(e,nc,nt,arm_alpha,"benefit" if i==0 else "adverse") for i,e in enumerate(points)]
    srm=float(binomtest(nt,nc+nt,p=allocation,alternative="two-sided").pvalue)
    # Exact SRM test assumes independent Bernoulli assignment, not quota-fixed randomization.
    if srm<alpha_srm:
        decision="INVALID_ALLOCATION"
        reason="Observed allocation fails the prespecified SRM threshold. Audit assignment and telemetry before interpreting outcome intervals."
    elif not final_read or nc<pc or nt<pt:
        decision="HOLD_INCOMPLETE"
        reason="Final-read assertion or minimum per-arm sample is missing. Never use these fixed-horizon bounds as a sequential stopping rule."
    elif any(r["assessment"]=="Harm limit breached" for r in results[1:]):
        decision="DO_NOT_ADVANCE"
        reason="At least one adverse endpoint has a simultaneous lower bound above its tolerated increase."
    elif results[0]["assessment"]=="Benefit margin excluded":
        decision="DO_NOT_ADVANCE"
        reason="Primary upper bound excludes the predeclared minimum worthwhile increase."
    elif results[0]["assessment"]=="Meets benefit margin" and all(r["assessment"]=="Meets harm limit" for r in results[1:]):
        decision="CANDIDATE_FOR_HUMAN_REVIEW"
        reason="Primary improvement is bounded above the worthwhile margin, and all adverse endpoint upper bounds meet their limits. Review causal, operational and cost assumptions; no launch is approved."
    else:
        decision="HOLD_UNCERTAIN"
        reason="The simultaneous bounds do not establish both worthwhile benefit and acceptable guardrail harm; lack of significance is not proof of safety."
    return {"decision":decision,"reason":reason,"scope":"Synthetic fixed-horizon aggregate review; no launch or live data",
      "controls":{"control_users":nc,"treatment_users":nt,"min_control_users":pc,"min_treatment_users":pt,
                  "treatment_allocation":allocation,"family_alpha":alpha,"srm_alpha":alpha_srm,"final_read":final_read},
      "allocation":{"srm_p_value":srm,"srm_flag":srm<alpha_srm,"method":"Exact two-sided binomial test"},
      "inference":{"endpoints":m,"arm_interval_alpha":arm_alpha,"family_confidence_at_least":1-alpha,
                   "method":"Bonferroni over 2m exact Clopper-Pearson arm intervals; subtract opposite endpoints"},
      "metrics":results if decision not in ("INVALID_ALLOCATION","HOLD_INCOMPLETE") else []}
