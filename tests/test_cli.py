"""Offline checks for the server CLI (no model or torch import)."""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from seb_9b_v2 import server
from seb_9b_v2.core import MODEL_ID, MODEL_REVISION


class CliTests(unittest.TestCase):
    def parse(self, argv, env=None):
        base = {"SEB_SMOKE": "0", "SEB_DEBUG": "0"}
        base.update(env or {})
        with mock.patch.dict(os.environ, base, clear=False):
            return server.parse_cli(argv)

    def test_flags_and_env_defaults(self):
        self.assertEqual(self.parse([]), (False, False, False))
        self.assertEqual(self.parse(["--smoke"]), (True, False, False))
        self.assertEqual(self.parse(["--debug"]), (False, True, False))
        self.assertEqual(self.parse(["--download-model"]), (False, False, True))
        self.assertEqual(
            self.parse(["--smoke", "--download-model", "--debug"]), (True, True, True)
        )
        with mock.patch.dict(os.environ, {"SEB_SMOKE": "1", "SEB_DEBUG": "1"}, clear=False):
            self.assertEqual(server.parse_cli([]), (True, True, False))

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
        self.assertIsNone(server.RUNTIME)

    def test_unknown_argument_exits_two(self):
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertRaises(SystemExit) as caught:
                self.parse(["--nope"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("unknown argument: --nope", err.getvalue())


class DtypeTests(unittest.TestCase):
    def fake_torch(self, hip=None, bf16=True):
        from types import SimpleNamespace

        return SimpleNamespace(
            version=SimpleNamespace(hip=hip),
            float32="float32",
            float16="float16",
            bfloat16="bfloat16",
            cuda=SimpleNamespace(is_bf16_supported=lambda: bf16),
        )

    def test_rocm_cuda_uses_float16(self):
        torch = self.fake_torch(hip="7.1.0", bf16=True)
        self.assertTrue(server.is_rocm(torch))
        self.assertEqual(server.pick_dtype(torch, "auto", "cuda"), "float16")

    def test_nvidia_cuda_uses_bfloat16_when_supported(self):
        torch = self.fake_torch(bf16=True)
        self.assertFalse(server.is_rocm(torch))
        self.assertEqual(server.pick_dtype(torch, "auto", "cuda"), "bfloat16")
        torch = self.fake_torch(bf16=False)
        self.assertEqual(server.pick_dtype(torch, "auto", "cuda"), "float16")

    def test_explicit_dtype_overrides_defaults(self):
        torch = self.fake_torch(hip="7.1.0")
        self.assertEqual(server.pick_dtype(torch, "bf16", "cuda"), "bfloat16")
        self.assertEqual(server.pick_dtype(torch, "auto", "cpu"), "bfloat16")
        self.assertEqual(server.pick_dtype(torch, "auto", "mps"), "float16")

    def test_kernels_requested(self):
        rocm = self.fake_torch(hip="10.1.0")
        cuda = self.fake_torch()
        self.assertFalse(server.kernels_requested("auto", rocm, "cuda"))
        self.assertFalse(server.kernels_requested("auto", cuda, "cuda"))
        self.assertFalse(server.kernels_requested("0", rocm, "cuda"))
        self.assertTrue(server.kernels_requested("1", rocm, "cuda"))
        self.assertTrue(server.kernels_requested("true", cuda, "cuda"))
        with self.assertRaises(ValueError):
            server.kernels_requested("maybe", rocm, "cuda")

    def test_fallback_warning_filter_only_drops_known_notices(self):
        import logging

        filt = server.FallbackWarningFilter()
        known = logging.LogRecord(
            "transformers.integrations.hub_kernels",
            logging.WARNING,
            __file__,
            0,
            "`causal_conv1d_fn` is falling back to its reference PyTorch implementation because x",
            (),
            None,
        )
        other = logging.LogRecord(
            "transformers.integrations.hub_kernels",
            logging.WARNING,
            __file__,
            0,
            "some other warning",
            (),
            None,
        )
        self.assertFalse(filt.filter(known))
        self.assertTrue(filt.filter(other))


if __name__ == "__main__":
    unittest.main()
