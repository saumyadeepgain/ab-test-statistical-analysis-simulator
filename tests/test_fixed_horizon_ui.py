"""Optional isolated Streamlit widget integration test, synthetic only."""
import importlib.util
import unittest

@unittest.skipUnless(importlib.util.find_spec("streamlit"),"Streamlit optional for pure-engine tests")
class FixedHorizonView(unittest.TestCase):
    def test_form_and_session_persistence(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_string("import streamlit as st\nfrom experiment_review.ui import render_fixed_horizon\nrender_fixed_horizon(st)").run(timeout=20)
        self.assertEqual(len(app.exception),0)
        app.button[0].click().run(timeout=20)
        self.assertEqual(app.session_state["fh_result"]["decision"],"HOLD_INCOMPLETE")
        self.assertEqual(len(app.table),0)
        app.checkbox(key="fh_final").check()
        app.button[0].click().run(timeout=20)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.session_state["fh_result"]["decision"],"CANDIDATE_FOR_HUMAN_REVIEW")
        self.assertEqual(len(app.table),1)
        app.run(timeout=20)
        self.assertEqual(app.session_state["fh_result"]["decision"],"CANDIDATE_FOR_HUMAN_REVIEW")
        app.number_input(key="fh_pc").set_value(999999)
        app.button[0].click().run(timeout=20)
        self.assertEqual(len(app.exception),0);self.assertEqual(len(app.error),1)
        self.assertEqual(len(app.table),0)
if __name__=="__main__":unittest.main()
