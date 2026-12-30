"""Static UI regression checks: no Streamlit runtime or data needed."""
import ast
from pathlib import Path
import unittest

APP = Path(__file__).resolve().parents[1] / "app.py"


class SimulatorCopyContract(unittest.TestCase):
    def test_scope_is_explicitly_educational(self):
        source = APP.read_text(encoding="utf-8")
        self.assertNotIn("production-grade", source.lower())
        self.assertNotIn("Production Experimentation Engine", source)
        self.assertIn("educational product experimentation simulator", source)
        self.assertIn("does not authorize a production launch", source)

    def test_inference_labels_are_not_colored_delta_indicators(self):
        tree = ast.parse(APP.read_text(encoding="utf-8"))
        target_labels = {
            "Two-sided p-value",
            "Pre-Flight SRM Status",
            "Day 7 Retention Relative Change",
        }
        found = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if not isinstance(node.func.value, ast.Name) or node.func.value.id != "st":
                continue
            if node.func.attr != "metric" or not node.args:
                continue
            label = node.args[0]
            if isinstance(label, ast.Constant) and label.value in target_labels:
                self.assertEqual(len(node.args), 2, label.value)
                self.assertFalse(any(k.arg == "delta" for k in node.keywords), label.value)
                found.add(label.value)
        self.assertEqual(found, target_labels)
        self.assertIn("Significance does not imply an improvement.", APP.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
