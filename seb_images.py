"""Image input handling for Seb-9B-v2 decisions.

A request may carry one image in the v2 reference format:

    "state": {
      "image": {"type": "image_url", "image_url": {"url": "..."}}
    }

Supported URL forms:

* base64 data URLs (``data:image/png|jpeg|webp;base64,...``) — remote-safe;
* ``https://`` URLs. Image responses are read directly. HTML pages (for example
  ``https://x.com/irr/header_photo``) are inspected for a ``twitter:image`` /
  ``og:image`` meta tag, and that image is fetched with the same limits;
* local file paths, only inside an explicitly configured image root.

For the prompt JSON the image object is replaced by the string ``"attached"``
and the actual image is prepended to the user turn, matching the reference
System One vLLM backend.
"""

from __future__ import annotations

import base64
import binascii
import html as html_lib
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

MAX_IMAGE_BYTES = 20 * 1024 * 1024
REMOTE_IMAGE_TIMEOUT = 20.0
REMOTE_HTML_MAX_BYTES = 2 * 1024 * 1024
REMOTE_MAX_REDIRECTS = 5
REMOTE_USER_AGENT = "Twitterbot/1.0"
SUPPORTED_IMAGE_MIMES = ("image/png", "image/jpeg", "image/webp")

_DATA_URL_RE = re.compile(
    r"^data:(image/(?:png|jpeg|jpg|webp));base64,(.*)$", re.IGNORECASE | re.DOTALL
)
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_META_IMAGE_KEYS = (
    "twitter:image",
    "twitter:image:src",
    "og:image",
    "og:image:url",
    "og:image:secure_url",
)


def extract_state_image(state: Any) -> tuple[str | None, Any]:
    """Return ``(image_url, prompt_state)`` for a v2 state.image reference.

    Non-image states are returned unchanged. A value shaped like an image
    request (``type == "image_url"``) is validated strictly so a malformed
    image is an error rather than silently becoming a text-only decision.
    """
    if not isinstance(state, dict) or "image" not in state:
        return None, state
    raw = state["image"]
    if not isinstance(raw, dict) or raw.get("type") != "image_url":
        return None, state
    image_url = raw.get("image_url")
    if not isinstance(image_url, dict):
        raise ValueError("state.image.image_url must be an object with a 'url' string")
    url = image_url.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError("state.image.image_url.url must be a non-empty string")
    prompt_state = dict(state)
    prompt_state["image"] = "attached"
    return url, prompt_state


def decode_data_url(url: str, *, max_bytes: int = MAX_IMAGE_BYTES) -> tuple[bytes, str]:
    """Decode a base64 image data URL, enforcing MIME type and byte size."""
    if max_bytes <= 0:
        raise ValueError("maximum image size must be positive")
    match = _DATA_URL_RE.match(url)
    if not match:
        raise ValueError(
            "image URL must be a base64 data URL (data:image/png|jpeg|webp;base64,...) "
            "or a local path under SEB_IMAGE_ROOT"
        )
    mime = match.group(1).lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    payload = re.sub(r"\s+", "", match.group(2))
    if len(payload) > (max_bytes * 4) // 3 + 8:
        raise ValueError(f"image is larger than the {max_bytes}-byte limit")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"image data URL has invalid base64: {exc}") from exc
    if not raw:
        raise ValueError("image data is empty")
    if len(raw) > max_bytes:
        raise ValueError(f"image is {len(raw)} bytes; maximum is {max_bytes}")
    return raw, mime


def validate_remote_url(url: str) -> str:
    """Validate an https image URL and require every resolved address to be public."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError("remote image URL must use https://")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("remote image URL has no hostname")
    if parsed.username or parsed.password:
        raise ValueError("remote image URL must not include credentials")
    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise ValueError(f"invalid port in remote image URL: {exc}") from exc
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"could not resolve remote image host {hostname!r}: {exc}") from exc
    addresses: set[str] = set()
    for info in infos:
        address = str(info[4][0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if not ip.is_global:
            raise ValueError("remote image host resolves to a non-public address")
        addresses.add(str(ip))
    if not addresses:
        raise ValueError(f"could not resolve remote image host {hostname!r} to a public address")
    return hostname


class _ImageMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.image_src: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name.lower(): (value or "") for name, value in attrs}
        if tag.lower() == "meta":
            key = (values.get("property") or values.get("name") or "").strip().lower()
            content = values.get("content", "").strip()
            if key and content and key not in self.meta:
                self.meta[key] = content
        elif tag.lower() == "link" and self.image_src is None:
            rel = values.get("rel", "").lower().split()
            href = values.get("href", "").strip()
            if "image_src" in rel and href:
                self.image_src = href


def extract_meta_image_url(html_text: str, base_url: str) -> str | None:
    """Return the page's Twitter-card/OpenGraph image URL, resolved against the page URL."""
    parser = _ImageMetaParser()
    parser.feed(html_text)
    for key in _META_IMAGE_KEYS:
        value = parser.meta.get(key)
        if value:
            value = html_lib.unescape(value).strip()
            if value.startswith("//"):
                value = "https:" + value
            return urllib.parse.urljoin(base_url, value)
    if parser.image_src:
        value = html_lib.unescape(parser.image_src.strip())
        if value.startswith("//"):
            value = "https:" + value
        return urllib.parse.urljoin(base_url, value)
    return None


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = REMOTE_MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        validate_remote_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _fetch_remote_image(
    url: str,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    timeout: float = REMOTE_IMAGE_TIMEOUT,
    allow_html: bool = True,
) -> bytes:
    validate_remote_url(url)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": REMOTE_USER_AGENT,
            "Accept": "image/png,image/jpeg,image/webp,text/html;q=0.9,*/*;q=0.1",
        },
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            content_type = (response.headers.get_content_type() or "").lower()
            final_url = response.geturl()

            if content_type.startswith("image/"):
                if content_type not in SUPPORTED_IMAGE_MIMES:
                    raise ValueError(
                        f"remote URL returned unsupported image type {content_type!r}; "
                        "use PNG, JPEG, or WebP"
                    )
                declared = response.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise ValueError(f"remote image is {declared} bytes; maximum is {max_bytes}")
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError(f"remote image is larger than the {max_bytes}-byte limit")
                if not data:
                    raise ValueError("remote image is empty")
                return data

            if allow_html and content_type in ("text/html", "application/xhtml+xml", ""):
                limit = min(max_bytes, REMOTE_HTML_MAX_BYTES)
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError(
                        f"remote HTML page is larger than the {limit}-byte inspection limit"
                    )
                charset = response.headers.get_content_charset() or "utf-8"
                page = raw.decode(charset, errors="replace")
                image_url = extract_meta_image_url(page, final_url)
                if not image_url:
                    raise ValueError(
                        "remote URL returned HTML without a twitter:image or og:image meta tag"
                    )
                return _fetch_remote_image(
                    image_url, max_bytes=max_bytes, timeout=timeout, allow_html=False
                )

            raise ValueError(
                f"remote URL returned unsupported content type {content_type!r}; "
                "expected an image or an HTML page with an image meta tag"
            )
    except urllib.error.HTTPError as exc:
        raise ValueError(f"remote image request failed: HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise ValueError(f"remote image request failed for {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ValueError(f"remote image request timed out after {timeout:g}s: {url}") from exc
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"remote image request failed for {url}: {exc}") from exc


def _read_local_image(url: str, image_root: str | Path | None, max_bytes: int) -> bytes:
    if image_root is None or not str(image_root).strip():
        raise ValueError(
            "local image paths require SEB_IMAGE_ROOT to be set; send a base64 data URL instead"
        )
    root = Path(image_root).expanduser().resolve()
    path = Path(url).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError("local image path is outside SEB_IMAGE_ROOT") from None
    if not path.is_file():
        raise ValueError(f"image file not found: {url}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("image file is empty")
    if size > max_bytes:
        raise ValueError(f"image is {size} bytes; maximum is {max_bytes}")
    return path.read_bytes()


def _pil_open_rgb(raw: bytes) -> Any:
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(raw)) as image:
            image_format = image.format
            if image_format not in ("PNG", "JPEG", "WEBP"):
                raise ValueError(
                    f"unsupported image format {image_format!r}; use PNG, JPEG, or WebP"
                )
            image.load()
            return image.convert("RGB")
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises several decode error types
        raise ValueError(f"could not decode image: {exc}") from exc


def load_image(
    url: str,
    *,
    image_root: str | Path | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
    opener: Callable[[bytes], Any] | None = None,
    remote_fetcher: Callable[[str, int], bytes] | None = None,
) -> Any:
    """Resolve, validate, and decode an image URL into an RGB image object.

    ``opener`` and ``remote_fetcher`` are injectable so offline tests can
    exercise URL policy and decoding without Pillow, network, or real images.
    """
    if max_bytes <= 0:
        raise ValueError("maximum image size must be positive")
    lower = url.lower()
    if url.startswith("data:"):
        raw, _mime = decode_data_url(url, max_bytes=max_bytes)
    elif lower.startswith("https://"):
        if remote_fetcher is not None:
            raw = remote_fetcher(url, max_bytes)
        else:
            raw = _fetch_remote_image(url, max_bytes=max_bytes)
    elif lower.startswith("http://"):
        raise ValueError("remote image URL must use https://")
    elif _SCHEME_RE.match(url):
        raise ValueError(
            "only base64 data URLs, https:// image URLs, or local paths under SEB_IMAGE_ROOT "
            "are supported"
        )
    else:
        raw = _read_local_image(url, image_root, max_bytes)
    return (opener or _pil_open_rgb)(raw)


def build_image_messages(
    system_prompt: str, user_content: str, image_url: str
) -> list[dict[str, Any]]:
    """Messages with the image prepended to the user turn, as v2's reference does."""
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": user_content},
            ],
        },
    ]


def build_image_prompt(
    processor: Any, system_prompt: str, user_content: str, image_url: str
) -> str:
    """Render the multimodal chat prompt containing one image placeholder."""
    messages = build_image_messages(system_prompt, user_content, image_url)
    return str(
        processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
