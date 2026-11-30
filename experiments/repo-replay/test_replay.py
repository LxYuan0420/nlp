"""Regression checks for the trust boundary between candidate patches and grading."""

import tempfile
import unittest
from pathlib import Path

from agent_runner import _validate_events
from replay import apply_saved, candidate_tree


class PatchTests(unittest.TestCase):
    def test_rejects_patch_to_unselected_source_before_applying_any_edit(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tree = Path(temp).resolve()
            for name in ("selected.py", "other.py"):
                (tree / name).write_text("before\n")
            candidate_tree(tree, ["selected.py"])
            patch = "".join(
                f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n"
                "@@ -1 +1 @@\n-before\n+after\n"
                for name in ("selected.py", "other.py")
            )
            with self.assertRaisesRegex(ValueError, "outside"):
                apply_saved(tree, patch, ["selected.py"])
            for name in ("selected.py", "other.py"):
                self.assertEqual((tree / name).read_text(), "before\n")


class TrialIntegrityTests(unittest.TestCase):
    def test_startup_policy_notice_cannot_hide_a_tool_action(self) -> None:
        notice = {
            "type": "item.completed",
            "item": {"type": "error", "message": "Config policy notice"},
        }
        start, end = {"type": "turn.started"}, {"type": "turn.completed"}
        message = {"type": "item.completed", "item": {"type": "agent_message"}}
        tool_action = {"type": "item.completed", "item": {"type": "command_execution"}}
        _validate_events([notice, start, message, end])
        with self.assertRaises(RuntimeError):
            _validate_events([notice, start, tool_action, message, end])
        with self.assertRaises(RuntimeError):
            _validate_events([start, notice, message, end])


if __name__ == "__main__":
    unittest.main()
