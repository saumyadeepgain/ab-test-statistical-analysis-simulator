import unittest
from pathlib import Path
# The legacy package eagerly imports optional scientific modules. Load this
# now-standard-library-only report module directly for bounded text checks.
import importlib.util
spec=importlib.util.spec_from_file_location("reporting",Path(__file__).resolve().parents[1]/"src"/"reporting.py")
reporting=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporting)
generate_decision_verdict=reporting.generate_decision_verdict
generate_experiment_report_markdown=reporting.generate_experiment_report_markdown
calculate_financial_impact=reporting.calculate_financial_impact

class ReportingSafetyTests(unittest.TestCase):
    def test_no_automatic_ship_for_any_legacy_outcome(self):
        for significant,lift,low,high in [(True,.3,.1,.5),(True,.02,.01,.03),(True,-.1,-.15,-.05),(False,.3,-.1,.5)]:
            for srm in (True,False):
                for guardrail in (True,False):
                    result=generate_decision_verdict(significant,lift,.1,low,high,.001,has_srm=srm,guardrail_regressed=guardrail)
                    self.assertNotIn(result['action'], ('SHIP','DISCRETIONARY SHIP'))
                    self.assertNotIn('Approved for full production rollout', result['recommendation'])
    def test_export_missing_or_legacy_verdict_and_srm(self):
        for verdict in (None, {'verdict':'SHIP','recommendation':'Approved for full production rollout'}):
            md=generate_experiment_report_markdown('test','test',{'alpha':.01,'power':.9},{'p_value':.03},verdict_info=verdict)
            self.assertIn('REVIEW REQUIRED',md)
            self.assertIn('NOT CHECKED',md)
            self.assertIn('Not Significant',md)
            self.assertIn('99% CI',md)
            self.assertIn('Nominal α=1%',md)
            self.assertIn('90% power',md)
            self.assertNotIn('Approved for full production rollout',md)
    def test_financial_scenario_not_credible_or_real_sales(self):
        fin=calculate_financial_impact(100,.01,-.01,.03,1000,50)
        self.assertEqual(fin['point_incremental_revenue'],500)
        md=generate_experiment_report_markdown('test','test',{'alpha':.1},{'p_value':.07,'alpha':.1},financial_impact=fin)
        self.assertIn('90% conversion-effect confidence limits',md)
        self.assertIn('Statistically Significant',md)
        self.assertIn('not observed revenue, profit',md)
        self.assertNotIn('Credible Bounds',md)
    def test_ui_blocks_old_claims(self):
        source=(Path(__file__).resolve().parents[1]/'app.py').read_text()
        self.assertNotIn('Guaranteed Type I error control',source)
        self.assertNotIn('if verdict["action"] == "SHIP"',source)
        self.assertIn('Not an always-valid p-value',source)
        self.assertIn('no production approval',source)
if __name__=='__main__': unittest.main()
