"""Exercise the installed hook contract without using the host interpreter lookup."""
from pathlib import Path
import subprocess
import tempfile
import unittest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "pre-commit"


class HookTests(unittest.TestCase):
    def invoke(self, path: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["/bin/bash", str(HOOK)], cwd=path, env={"PATH": str(path)},
            text=True, capture_output=True, check=False,
        )

    def test_missing_interpreter_blocks_commit(self):
        with tempfile.TemporaryDirectory() as path:
            result = self.invoke(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Python 3", result.stderr)

    def test_python3_only_propagates_check_and_baseline(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            baseline = root / ".i18n/i18n_ui_baseline.txt"
            baseline.parent.mkdir()
            baseline.touch()
            python = root / "python3"
            python.write_text('#!/bin/sh\necho "$@"\nexit 1\n')
            python.chmod(0o700)
            result = self.invoke(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("scripts/check_ui_i18n.py --baseline .i18n/i18n_ui_baseline.txt --enforce", result.stdout)
