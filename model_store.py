"""Locate or download the pinned Seb-9B-v2 snapshot.

Used by the server (and its ``--download-model`` mode) so a missing or
incomplete snapshot is fetched, validated, and marked with its pinned revision.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable, Mapping
from pathlib import Path

from seb_core import MODEL_DIR_NAME, MODEL_ID, MODEL_REVISION

REVISION_MARKER = ".seb-revision"
WEIGHT_INDEX = "model.safetensors.index.json"
REQUIRED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    WEIGHT_INDEX,
)


class RevisionMismatchError(RuntimeError):
    """A local snapshot is marked with a different revision than requested."""


def snapshot_revision(path: Path) -> str | None:
    marker = path / REVISION_MARKER
    try:
        value = marker.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def _safetensors_payload_size(path: Path) -> int | None:
    """Validate one safetensors shard and return its tensor payload size.

    A shard is ``8-byte little-endian header length | JSON header | data``.
    File size must equal the header overhead plus the largest data offset, so a
    truncated file is rejected. The index's ``metadata.total_size`` counts only
    tensor payload bytes, not the per-shard headers.
    """
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            header_length = struct.unpack("<Q", prefix)[0]
            if header_length <= 0 or header_length > 100_000_000:
                return None
            raw_header = handle.read(header_length)
            if len(raw_header) != header_length:
                return None
        header = json.loads(raw_header)
        if not isinstance(header, dict):
            return None
        max_end = 0
        found_tensor = False
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                return None
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(value, int) for value in offsets)
            ):
                return None
            start, end = offsets
            if start < 0 or end < start:
                return None
            max_end = max(max_end, end)
            found_tensor = True
        if not found_tensor or file_size != 8 + header_length + max_end:
            return None
        return max_end
    except (OSError, ValueError, struct.error):
        return None


def _weight_shards_complete(path: Path) -> bool:
    """Check that every indexed safetensors shard is complete and adds up."""
    try:
        index = json.loads((path / WEIGHT_INDEX).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    shards = sorted({str(name) for name in weight_map.values()})
    total_payload = 0
    for shard in shards:
        shard_path = path / shard
        if not shard_path.is_file():
            return False
        payload = _safetensors_payload_size(shard_path)
        if payload is None:
            return False
        total_payload += payload
    expected = index.get("metadata", {}).get("total_size")
    if isinstance(expected, int) and expected > 0 and total_payload != expected:
        return False
    return True


def has_snapshot_files(path: Path) -> bool:
    """Complete means config/tokenizer files plus every indexed weight shard."""
    if not path.is_dir():
        return False
    if not all((path / name).is_file() for name in REQUIRED_FILES):
        return False
    return _weight_shards_complete(path)


def is_valid_snapshot(path: Path, revision: str) -> bool:
    """True when the snapshot is complete and not marked with another revision."""
    if not has_snapshot_files(path):
        return False
    marker = snapshot_revision(path)
    return marker is None or marker == revision


def _write_marker(path: Path, revision: str) -> None:
    (path / REVISION_MARKER).write_text(f"{revision}\n", encoding="utf-8")


def _adopt_marker(path: Path, revision: str) -> None:
    if snapshot_revision(path) is None:
        try:
            _write_marker(path, revision)
        except OSError:
            pass


def _default_download(repo_id: str, revision: str, local_dir: str) -> object:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_id, revision=revision, local_dir=local_dir)


def _ensure_snapshot(
    target: Path,
    *,
    model_id: str,
    revision: str,
    download: Callable[..., object],
) -> Path:
    marker = snapshot_revision(target)
    if marker is not None and marker != revision:
        raise RevisionMismatchError(
            f"{target} is pinned to {marker}, but revision {revision} was requested; "
            "use a different SEB_MODEL_DIR or remove the stale snapshot"
        )
    if has_snapshot_files(target):
        _adopt_marker(target, revision)
        print(f"using existing snapshot {target}", flush=True)
        return target

    print(f"downloading {model_id}@{revision} -> {target}", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    download(repo_id=model_id, revision=revision, local_dir=str(target))
    if not has_snapshot_files(target):
        raise RuntimeError(
            f"download finished but the snapshot in {target} is incomplete "
            "(missing metadata, tokenizer files, or weight shards)"
        )
    _write_marker(target, revision)
    print(f"snapshot ready in {target}", flush=True)
    return target


def resolve_model_dir(
    *,
    repo_root: Path | str,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    download: Callable[..., object] | None = None,
    model_id: str | None = None,
    revision: str | None = None,
) -> Path:
    """Return the snapshot directory, downloading it when necessary.

    Resolution order:
      1. ``SEB_MODEL_DIR`` (download there if incomplete; refuse a wrong marker)
      2. an existing snapshot under ``<repo>/models/<name>`` or ``<cwd>/models/<name>``
      3. ``<repo>/models/<name>``, downloading the pinned revision there
    """
    env = os.environ if env is None else env
    model_id = model_id or env.get("SEB_MODEL_ID") or MODEL_ID
    revision = revision or env.get("SEB_MODEL_REVISION") or MODEL_REVISION
    download = download or _default_download
    cwd_path = Path(cwd or os.getcwd())
    root_path = Path(repo_root)

    explicit = env.get("SEB_MODEL_DIR")
    if explicit:
        target = Path(explicit).expanduser().resolve()
        return _ensure_snapshot(target, model_id=model_id, revision=revision, download=download)

    candidates = [root_path / "models" / MODEL_DIR_NAME, cwd_path / "models" / MODEL_DIR_NAME]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        marker = snapshot_revision(resolved) if resolved.is_dir() else None
        if marker is not None and marker != revision:
            continue
        if is_valid_snapshot(resolved, revision):
            _adopt_marker(resolved, revision)
            print(f"using existing snapshot {resolved}", flush=True)
            return resolved

    target = root_path / "models" / MODEL_DIR_NAME
    return _ensure_snapshot(target, model_id=model_id, revision=revision, download=download)
