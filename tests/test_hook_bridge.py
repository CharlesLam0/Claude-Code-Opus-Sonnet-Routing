import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "router"))

from hook_bridge import handle_user_prompt_submit


class TestHookBridge(unittest.TestCase):
    def test_recommendation_message_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Force rule mode so tests never call the external Haiku classifier.
            handle_user_prompt_submit(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "s1-mode",
                    "cwd": tmp,
                    "user_prompt": "/router mode rule",
                }
            )
            payload = {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s1",
                "cwd": tmp,
                "user_prompt": "Fix typo in README docs and update unit test wording",
            }
            result = handle_user_prompt_submit(payload)
            self.assertIn("systemMessage", result)
            self.assertIn("Model Router suggestion", result["systemMessage"])

            state_file = Path(tmp) / ".claude" / "router-state.json"
            self.assertTrue(state_file.exists())
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertIn("last_recommended_model", state)

    def test_confirmation_switch_sets_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s2",
                "cwd": tmp,
                "user_prompt": "/router use opus",
            }
            result = handle_user_prompt_submit(payload)
            self.assertFalse(result.get("continue", True))
            self.assertTrue(result.get("suppressOutput", False))
            self.assertIn("/model opus", result.get("systemMessage", ""))

            state = json.loads((Path(tmp) / ".claude" / "router-state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["active_model"], "opus")

    def test_keep_confirmation_does_not_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s3",
                "cwd": tmp,
                "user_prompt": "/router keep",
            }
            result = handle_user_prompt_submit(payload)
            self.assertIn("systemMessage", result)
            self.assertNotIn("continue", result)

    def test_router_status_and_mode_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status = handle_user_prompt_submit(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "s4",
                    "cwd": tmp,
                    "user_prompt": "/router status",
                }
            )
            self.assertIn("Model Router status", status.get("systemMessage", ""))

            mode = handle_user_prompt_submit(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "s4",
                    "cwd": tmp,
                    "user_prompt": "/router mode haiku",
                }
            )
            self.assertIn("mode override set to `haiku`", mode.get("systemMessage", ""))

    def test_router_toggle_off_disables_recommendation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            off = handle_user_prompt_submit(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "s5",
                    "cwd": tmp,
                    "user_prompt": "/router off",
                }
            )
            self.assertIn("disabled", off.get("systemMessage", ""))

            result = handle_user_prompt_submit(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "s5",
                    "cwd": tmp,
                    "user_prompt": "Refactor multi-file architecture and debug unknown issue",
                }
            )
            self.assertEqual(result, {})


if __name__ == "__main__":
    unittest.main()
