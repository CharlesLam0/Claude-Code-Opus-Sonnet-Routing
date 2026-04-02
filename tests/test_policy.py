import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "router"))

from policies import RouterPolicy, TaskClassification, decide_route


class TestRouterPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RouterPolicy()

    def test_force_opus_from_risk_tag(self) -> None:
        classification = TaskClassification(
            label="medium",
            confidence=0.9,
            risk_tags=["security"],
            reasons=["security indicators"],
        )
        decision = decide_route(classification, self.policy)
        self.assertEqual(decision.model, "opus")
        self.assertTrue(decision.should_escalate)

    def test_uncertain_goes_to_opus(self) -> None:
        classification = TaskClassification(
            label="uncertain",
            confidence=0.7,
            risk_tags=[],
            reasons=["ambiguous"],
        )
        decision = decide_route(classification, self.policy)
        self.assertEqual(decision.model, "opus")
        self.assertIn("uncertain", decision.reason.lower())

    def test_low_confidence_escalates(self) -> None:
        classification = TaskClassification(
            label="medium",
            confidence=0.3,
            risk_tags=[],
            reasons=["weak signal"],
        )
        decision = decide_route(classification, self.policy)
        self.assertEqual(decision.model, "opus")
        self.assertIn("confidence", decision.reason.lower())

    def test_simple_or_medium_prefers_sonnet(self) -> None:
        for label in ("simple", "medium"):
            with self.subTest(label=label):
                classification = TaskClassification(
                    label=label,
                    confidence=0.9,
                    risk_tags=[],
                    reasons=["clear"],
                )
                decision = decide_route(classification, self.policy)
                self.assertEqual(decision.model, "sonnet")
                self.assertFalse(decision.should_escalate)

    def test_complex_defaults_to_opus(self) -> None:
        classification = TaskClassification(
            label="complex",
            confidence=0.9,
            risk_tags=[],
            reasons=["complexity"],
        )
        decision = decide_route(classification, self.policy)
        self.assertEqual(decision.model, "opus")


if __name__ == "__main__":
    unittest.main()
