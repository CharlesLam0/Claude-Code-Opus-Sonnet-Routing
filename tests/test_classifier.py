import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "router"))

from classifier import classify_with_haiku, classify_with_rules


class TestRuleClassifier(unittest.TestCase):
    def test_high_risk_keywords_force_complex(self) -> None:
        cases = [
            "Investigate production incident with unknown root cause.",
            "Refactor authentication security middleware across services.",
            "Design architecture for multi-file migration of user schema.",
            "Handle privacy and PII redaction in logs.",
            "Database schema migration for billing tables.",
            "Production outage in API gateway needs immediate fix.",
            "Unknown intermittent bug in payment authorization flow.",
            "Security vulnerability in credential rotation job.",
            "Architecture redesign for event-driven microservices.",
            "Root cause unknown for data loss incident.",
        ]
        for task in cases:
            with self.subTest(task=task):
                result = classify_with_rules(task)
                self.assertEqual(result.label, "complex")
                self.assertGreaterEqual(result.confidence, 0.8)

    def test_simple_tasks_detected(self) -> None:
        cases = [
            "Fix typo in README docs for installation.",
            "Small docs update and one file unit test adjustment.",
            "README typo and docs cleanup in one file.",
            "Small one file docs task with unit test update.",
            "Fix typo and update docs wording.",
            "README docs typo and unit test note.",
            "Small docs-only typo update in one file.",
            "One file docs typo plus unit test text update.",
        ]
        for task in cases:
            with self.subTest(task=task):
                result = classify_with_rules(task)
                self.assertEqual(result.label, "simple")

    def test_medium_and_uncertain_paths(self) -> None:
        medium = classify_with_rules("Implement CRUD API endpoint bug fix.")
        self.assertEqual(medium.label, "medium")
        self.assertGreaterEqual(medium.confidence, 0.6)

        uncertain = classify_with_rules("Need help")
        self.assertEqual(uncertain.label, "uncertain")
        self.assertLess(uncertain.confidence, 0.55)


class TestHaikuClassifier(unittest.TestCase):
    def test_haiku_json_success(self) -> None:
        raw = (
            '{"label":"complex","confidence":0.91,'
            '"risk_tags":["security"],"reasons":["Sensitive auth flow"]}'
        )
        result = classify_with_haiku("task", haiku_infer=lambda _: raw)
        self.assertEqual(result.label, "complex")
        self.assertIn("security", result.risk_tags)

    def test_haiku_parse_failure_falls_back(self) -> None:
        result = classify_with_haiku("Fix typo in README docs", haiku_infer=lambda _: "not-json")
        self.assertIn(result.label, {"simple", "medium", "complex", "uncertain"})
        self.assertTrue(any("fallback" in reason.lower() for reason in result.reasons))


if __name__ == "__main__":
    unittest.main()
