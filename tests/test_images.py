"""Offline checks for state.image handling (no Pillow, weights, or server)."""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seb_core import SYSTEM_PROMPT, build_user_content, prepare_question  # noqa: E402
from seb_images import (  # noqa: E402
    build_image_messages,
    build_image_prompt,
    decode_data_url,
    extract_meta_image_url,
    extract_state_image,
    load_image,
    validate_remote_url,
)


def data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


class StateImageTests(unittest.TestCase):
    def test_extracts_v2_image_reference_and_rewrites_prompt_state(self):
        url = data_url(b"abc")
        state = {"image": {"type": "image_url", "image_url": {"url": url}}, "other": 1}
        found, prompt_state = extract_state_image(state)
        self.assertEqual(found, url)
        self.assertEqual(prompt_state["image"], "attached")
        self.assertEqual(prompt_state["other"], 1)
        # The original request state is not mutated.
        self.assertIsInstance(state["image"], dict)

    def test_non_image_states_pass_through(self):
        self.assertEqual(extract_state_image("plain text"), (None, "plain text"))
        state = {"image": "just a filename", "message": "hi"}
        self.assertEqual(extract_state_image(state), (None, state))
        state = {"image": {"type": "attachment", "name": "x"}}
        self.assertEqual(extract_state_image(state), (None, state))

    def test_malformed_image_reference_is_rejected(self):
        base = {"type": "image_url"}
        with self.assertRaisesRegex(ValueError, "image_url must be an object"):
            extract_state_image({"image": base})
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            extract_state_image({"image": {**base, "image_url": {"url": ""}}})
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            extract_state_image({"image": {**base, "image_url": {"url": 1}}})

    def test_prompt_content_uses_attached_placeholder(self):
        _, prompt_state = extract_state_image(
            {"image": {"type": "image_url", "image_url": {"url": data_url(b"x")}}}
        )
        spec = prepare_question("q", {"type": "noul", "instructions": "See image?"})
        payload = json.loads(build_user_content(prompt_state, spec))
        self.assertEqual(payload["state"], {"image": "attached"})
        self.assertNotIn("base64", build_user_content(prompt_state, spec))


class DataUrlTests(unittest.TestCase):
    def test_decodes_supported_mime_and_normalizes_jpg(self):
        self.assertEqual(decode_data_url(data_url(b"hello")), (b"hello", "image/png"))
        self.assertEqual(
            decode_data_url(data_url(b"hello", "image/jpg")), (b"hello", "image/jpeg")
        )
        self.assertEqual(
            decode_data_url(data_url(b"hello", "image/webp")), (b"hello", "image/webp")
        )

    def test_invalid_mime_base64_empty_and_size(self):
        with self.assertRaisesRegex(ValueError, "base64 data URL"):
            decode_data_url("data:image/gif;base64,AAAA")
        with self.assertRaisesRegex(ValueError, "base64 data URL"):
            decode_data_url("https://example.com/a.png")
        with self.assertRaisesRegex(ValueError, "invalid base64"):
            decode_data_url("data:image/png;base64,@@@")
        with self.assertRaisesRegex(ValueError, "image data is empty"):
            decode_data_url("data:image/png;base64,")
        with self.assertRaisesRegex(ValueError, "image is 5 bytes; maximum is 3"):
            decode_data_url(data_url(b"hello"), max_bytes=3)


class LoadImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / "assets"
        self.images.mkdir()
        self.image_path = self.images / "old.png"
        self.image_path.write_bytes(b"PNGDATA")
        self.outside = self.root / "secret.png"
        self.outside.write_bytes(b"SECRET")

    def tearDown(self):
        self.tmp.cleanup()

    def fake_open(self, raw: bytes):
        return ("decoded", len(raw))

    def test_data_url_uses_injected_opener(self):
        self.assertEqual(
            load_image(data_url(b"abc"), opener=self.fake_open), ("decoded", 3)
        )

    def test_local_path_inside_root_is_allowed(self):
        self.assertEqual(
            load_image(str(self.image_path), image_root=self.images, opener=self.fake_open),
            ("decoded", 7),
        )

    def test_relative_path_is_resolved_from_cwd_within_root(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            self.assertEqual(
                load_image("assets/old.png", image_root=self.images, opener=self.fake_open),
                ("decoded", 7),
            )
        finally:
            os.chdir(previous)

    def test_local_path_requires_image_root(self):
        with self.assertRaisesRegex(ValueError, "SEB_IMAGE_ROOT"):
            load_image(str(self.image_path), opener=self.fake_open)

    def test_path_outside_root_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside SEB_IMAGE_ROOT"):
            load_image(str(self.outside), image_root=self.images, opener=self.fake_open)
        traversal = self.images / ".." / "secret.png"
        with self.assertRaisesRegex(ValueError, "outside SEB_IMAGE_ROOT"):
            load_image(str(traversal), image_root=self.images, opener=self.fake_open)

    def test_https_url_uses_injected_remote_fetcher(self):
        seen = {}

        def fetch(url, max_bytes):
            seen["args"] = (url, max_bytes)
            return b"REMOTEIMAGE"

        result = load_image(
            "https://example.com/a.png",
            max_bytes=1000,
            remote_fetcher=fetch,
            opener=self.fake_open,
        )
        self.assertEqual(result, ("decoded", 11))
        self.assertEqual(seen["args"], ("https://example.com/a.png", 1000))

    def test_http_and_other_remote_schemes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must use https"):
            load_image("http://example.com/a.png", opener=self.fake_open)
        with self.assertRaisesRegex(ValueError, "only base64 data URLs"):
            load_image("ftp://example.com/a.png", opener=self.fake_open)

    def test_local_size_limit_and_missing_file(self):
        with self.assertRaisesRegex(ValueError, "image is 7 bytes; maximum is 3"):
            load_image(str(self.image_path), image_root=self.images, max_bytes=3)
        with self.assertRaisesRegex(ValueError, "not found"):
            load_image(str(self.images / "missing.png"), image_root=self.images, opener=self.fake_open)


class RemoteUrlTests(unittest.TestCase):
    def test_requires_https_hostname_and_no_credentials(self):
        with self.assertRaisesRegex(ValueError, "must use https"):
            validate_remote_url("http://example.com/a.png")
        with self.assertRaisesRegex(ValueError, "no hostname"):
            validate_remote_url("https:///a.png")
        with self.assertRaisesRegex(ValueError, "credentials"):
            validate_remote_url("https://user:pass@example.com/a.png")

    def test_public_address_is_allowed_and_private_is_rejected(self):
        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        private = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]
        with mock.patch("seb_images.socket.getaddrinfo", return_value=public):
            self.assertEqual(validate_remote_url("https://example.com/a.png"), "example.com")
            self.assertEqual(
                validate_remote_url("https://example.com/irr/header_photo?x=1"),
                "example.com",
            )
        with mock.patch("seb_images.socket.getaddrinfo", return_value=private):
            with self.assertRaisesRegex(ValueError, "non-public address"):
                validate_remote_url("https://example.com/a.png")

    def test_loopback_host_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-public address"):
            validate_remote_url("https://localhost/a.png")

    def test_meta_image_prefers_twitter_image_over_og_image(self):
        page = """
        <html><head>
          <meta property="og:image" content="https://cdn.example/avatar.jpg">
          <meta name="twitter:image" content="https://cdn.example/banner.jpg">
        </head></html>
        """
        self.assertEqual(
            extract_meta_image_url(page, "https://x.com/irr"),
            "https://cdn.example/banner.jpg",
        )

    def test_meta_image_falls_back_to_og_image_and_resolves_relative_urls(self):
        page = '<meta property="og:image" content="/images/pic.jpg?size=large&amp;v=2">'
        self.assertEqual(
            extract_meta_image_url(page, "https://example.com/page/"),
            "https://example.com/images/pic.jpg?size=large&v=2",
        )
        page = '<meta name="twitter:image" content="//cdn.example/pic.jpg">'
        self.assertEqual(
            extract_meta_image_url(page, "https://example.com/page"), "https://cdn.example/pic.jpg"
        )
        page = '<link rel="image_src" href="hero.jpg">'
        self.assertEqual(
            extract_meta_image_url(page, "https://example.com/page/"),
            "https://example.com/page/hero.jpg",
        )

    def test_html_without_image_meta_returns_none(self):
        self.assertIsNone(
            extract_meta_image_url("<html><head><title>No image</title></head></html>", "https://x.com/a")
        )


class ImageMessageTests(unittest.TestCase):
    def test_image_is_prepended_to_user_turn(self):
        messages = build_image_messages(SYSTEM_PROMPT, '{"task":"general"}', "data:image/png;base64,AA==")
        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM_PROMPT})
        content = messages[1]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(content[0]["image_url"]["url"], "data:image/png;base64,AA==")
        self.assertEqual(content[1], {"type": "text", "text": '{"task":"general"}'})

    def test_prompt_uses_processor_chat_template_with_thinking_disabled(self):
        seen = {}

        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                seen["messages"] = messages
                seen["kwargs"] = kwargs
                return "<prompt>"

        prompt = build_image_prompt(
            FakeProcessor(), SYSTEM_PROMPT, '{"task":"general"}', "data:image/png;base64,AA=="
        )
        self.assertEqual(prompt, "<prompt>")
        self.assertEqual(
            seen["kwargs"],
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
        )
        self.assertEqual(len(seen["messages"]), 2)
        self.assertIsInstance(seen["messages"][1]["content"], list)


if __name__ == "__main__":
    unittest.main()
