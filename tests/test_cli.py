"""Offline checks for the server CLI (no model or torch import)."""

from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve_seb_9b  # noqa: E402
from seb_core import MODEL_ID, MODEL_REVISION  # noqa: E402


class CliTests(unittest.TestCase):
    def parse(self, argv, env=None):
        base = {"SEB_SMOKE": "0", "SEB_DEBUG": "0"}
        base.update(env or {})
        with mock.patch.dict(os.environ, base, clear=False):
            return serve_seb_9b.parse_cli(argv)

    def test_flags_and_env_defaults(self):
        self.assertEqual(self.parse([]), (False, False, False))
        self.assertEqual(self.parse(["--smoke"]), (True, False, False))
        self.assertEqual(self.parse(["--debug"]), (False, True, False))
        self.assertEqual(self.parse(["--download-model"]), (False, False, True))
        self.assertEqual(
            self.parse(["--smoke", "--download-model", "--debug"]), (True, True, True)
        )
        with mock.patch.dict(os.environ, {"SEB_SMOKE": "1", "SEB_DEBUG": "1"}, clear=False):
            self.assertEqual(serve_seb_9b.parse_cli([]), (True, True, False))

    def test_help_and_version_exit_zero_without_loading_torch(self):
        out = io.StringIO()
        with redirect_stdout(out):
            with self.assertRaises(SystemExit) as caught:
                self.parse(["--help"])
        self.assertEqual(caught.exception.code, 0)
        text = out.getvalue()
        self.assertIn("--download-model", text)
        self.assertIn("SEB_MODEL_DIR", text)
        self.assertIn("seb-9b-v2", text)

        out = io.StringIO()
        with redirect_stdout(out):
            with self.assertRaises(SystemExit) as caught:
                self.parse(["--version"])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn(MODEL_ID, out.getvalue())
        self.assertIn(MODEL_REVISION, out.getvalue())
        self.assertIsNone(serve_seb_9b.RUNTIME)

    def test_unknown_argument_exits_two(self):
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertRaises(SystemExit) as caught:
                self.parse(["--nope"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("unknown argument: --nope", err.getvalue())


if __name__ == "__main__":
    unittest.main()
