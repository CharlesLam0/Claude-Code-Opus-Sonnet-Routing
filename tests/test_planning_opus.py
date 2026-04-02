import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "router"))

from router_service import analyze_task, load_router_config


class TestPlanningForcesOpus(unittest.TestCase):
    def test_planning_prompt_forces_opus(self) -> None:
        config = load_router_config(
            config_path="router/config.example.yaml",
            overrides={
                # Avoid any Haiku classifier calls in unit tests
                "mode": "rule",
                "hook": {"force_opus_for_planning": True},
                "strategy": "sonnet-first",
            },
        )
        analysis = analyze_task(
            task="Design architecture and implementation plan for a multi-module refactor.",
            config=config,
        )
        self.assertEqual(analysis.decision.model, "opus")
        self.assertTrue(analysis.decision.should_escalate)

    def test_non_planning_simple_prompt_stays_sonnet_first(self) -> None:
        config = load_router_config(
            config_path="router/config.example.yaml",
            overrides={
                "mode": "rule",
                "hook": {"force_opus_for_planning": True},
                "strategy": "sonnet-first",
            },
        )
        analysis = analyze_task(
            task="Fix typo in README docs and update unit test wording in one file.",
            config=config,
        )
        self.assertEqual(analysis.decision.model, "sonnet")
        self.assertFalse(analysis.decision.should_escalate)


if __name__ == "__main__":
    unittest.main()

