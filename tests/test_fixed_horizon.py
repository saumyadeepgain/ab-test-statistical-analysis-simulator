"""Synthetic-only tests; pytest discovers unittest classes too."""
import json
import math
import unittest
from scipy.stats import binom
from experiment_review.engine import Endpoint, exact_binomial_ci, review_fixed_horizon

def sample(**overrides):
    args=dict(control_users=12000,treatment_users=12000,min_control_users=10000,min_treatment_users=10000,
              treatment_allocation=.5,family_alpha=.05,srm_alpha=.001,final_read=True,
              primary=Endpoint("Checkout success",1200,1800,.01),
              guardrails=[Endpoint("Support complaints",240,250,.01),Endpoint("Refund requests",120,125,.01)])
    return review_fixed_horizon(**(args|overrides))

class ExactIntervals(unittest.TestCase):
    def test_boundaries_and_validation(self):
        for k in [0,1,9,10]:
            a,b=exact_binomial_ci(k,10,.05);self.assertTrue(0<=a<=k/10<=b<=1)
        self.assertEqual(exact_binomial_ci(0,10,.05)[0],0)
        self.assertEqual(exact_binomial_ci(10,10,.05)[1],1)
        for args in [(True,10,.05),(4,3,.05),(1,0,.05),(1,10,float("nan")),(.1,10,.05),(1,10,0)]:
            self.assertRaises(ValueError,exact_binomial_ci,*args)
    def test_enumerated_small_binomial_coverage(self):
        # Deterministic exact PMF, not a Monte Carlo result.
        for n in [1,4,10]:
            for p in [0,.01,.1,.25,.5,.73,.95,.99,1]:
                coverage=sum(binom.pmf(k,n,p) for k in range(n+1) if exact_binomial_ci(k,n,.05)[0]<=p<=exact_binomial_ci(k,n,.05)[1])
                self.assertGreaterEqual(coverage,.95-1e-12)
    def test_enumerated_difference_coverage(self):
        # m=2 endpoints => 4 simultaneous arm intervals.
        n=6
        arm_alpha=.05/4
        for p,q in [(0,.4),(.1,.2),(.75,.8),(.99,.98),(.5,.5)]:
            mass=0
            for k in range(n+1):
                cl,ch=exact_binomial_ci(k,n,arm_alpha)
                for l in range(n+1):
                    tl,th=exact_binomial_ci(l,n,arm_alpha)
                    if tl-ch<=q-p<=th-cl:mass+=binom.pmf(k,n,p)*binom.pmf(l,n,q)
            self.assertGreaterEqual(mass,1-2*arm_alpha-1e-12)

class Decisions(unittest.TestCase):
    def test_candidate(self):
        r=sample()
        self.assertEqual(r["decision"],"CANDIDATE_FOR_HUMAN_REVIEW")
        self.assertEqual(r["inference"]["arm_interval_alpha"],.05/6)
        self.assertTrue(r["metrics"][0]["lower"]>.01)
        self.assertTrue(all(x["upper"]<=.01 for x in r["metrics"][1:]))
        json.dumps(r,allow_nan=False)
    def test_incomplete_and_invalid(self):
        r=sample(final_read=False)
        self.assertEqual(r["decision"],"HOLD_INCOMPLETE")
        self.assertEqual(r["metrics"],[])
        self.assertEqual(sample(min_treatment_users=13000)["decision"],"HOLD_INCOMPLETE")
        r=sample(control_users=12000,treatment_users=15000)
        self.assertEqual(r["decision"],"INVALID_ALLOCATION")
        self.assertTrue(r["allocation"]["srm_flag"]);self.assertEqual(r["metrics"],[])
        self.assertEqual(sample(control_users=12000,treatment_users=18000,treatment_allocation=.60)["allocation"]["srm_flag"],False)
    def test_harm_margin_uncertainty(self):
        harm=sample(guardrails=[Endpoint("Complaint",240,900,.01)])
        self.assertEqual(harm["decision"],"DO_NOT_ADVANCE")
        uncertain=sample(guardrails=[Endpoint("Complaint",240,250,0)])
        self.assertEqual(uncertain["decision"],"HOLD_UNCERTAIN")
        self.assertEqual(sample(primary=Endpoint("Checkout",1200,1200,.10))["decision"],"DO_NOT_ADVANCE")
        self.assertEqual(sample(primary=Endpoint("Checkout",1200,1300,.01))["decision"],"HOLD_UNCERTAIN")
    def test_sparse_and_degenerate(self):
        r=sample(primary=Endpoint("Checkout",0,0,.0),guardrails=[Endpoint("Refund",0,0,.01)])
        self.assertEqual(r["decision"],"HOLD_UNCERTAIN")
        self.assertTrue(all(math.isfinite(x["lower"]) and math.isfinite(x["upper"]) for x in r["metrics"]))
        r=sample(primary=Endpoint("Checkout",12000,12000,.1),guardrails=[Endpoint("Refund",0,0,.01)])
        self.assertEqual(r["decision"],"DO_NOT_ADVANCE")
    def test_invalid_inputs(self):
        bad=[{"control_users":True},{"control_users":0},{"control_users":10000001},{"control_users":1.0},
             {"family_alpha":float("inf")},{"treatment_allocation":0},{"final_read":"yes"},
             {"primary":Endpoint("Checkout",12001,0,.01)},{"primary":Endpoint("Refund requests",1,2,.01)},
             {"primary":Endpoint("Checkout",1,2,-.1)},{"guardrails":[]},{"guardrails":[Endpoint("Refund",1,2,0)]*6},
             {"min_control_users":-1},{"srm_alpha":0}]
        for params in bad:
            with self.subTest(params=params),self.assertRaises(ValueError):sample(**params)
    def test_family_width_grows_with_additional_endpoint(self):
        a=sample(guardrails=[Endpoint("Complaints",240,250,.01)])
        b=sample()
        self.assertLessEqual(b["metrics"][0]["lower"],a["metrics"][0]["lower"])
        self.assertGreaterEqual(b["metrics"][0]["upper"],a["metrics"][0]["upper"])
if __name__=="__main__":unittest.main()
