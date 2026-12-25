"""Offline checks for Seb-9B-v2 snapshot resolution and download policy."""

from __future__ import annotations

import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_store import (  # noqa: E402
    REVISION_MARKER,
    RevisionMismatchError,
    resolve_model_dir,
    snapshot_revision,
)
from seb_core import MODEL_DIR_NAME, MODEL_ID, MODEL_REVISION  # noqa: E402

PAYLOAD = b"weights"


def safetensors_bytes(payload: bytes = PAYLOAD) -> bytes:
    header = json.dumps(
        {"w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + payload


SHARD_BYTES = safetensors_bytes()
SHARD_NAME = "model.safetensors-00001-of-00001.safetensors"


def make_snapshot(
    path: Path,
    revision: str | None = None,
    *,
    with_shards: bool = True,
    total_size: int = len(PAYLOAD),
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (path / name).write_text("{}", encoding="utf-8")
    if with_shards:
        (path / SHARD_NAME).write_bytes(SHARD_BYTES)
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_size},
                "weight_map": {"w": SHARD_NAME},
            }
        ),
        encoding="utf-8",
    )
    if revision is not None:
        (path / REVISION_MARKER).write_text(revision + "\n", encoding="utf-8")
    return path


class FakeDownload:
    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        make_snapshot(Path(kwargs["local_dir"]), kwargs["revision"])
        return kwargs["local_dir"]


class ModelStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.cwd = self.root / "work"
        self.repo.mkdir()
        self.cwd.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def quiet(self, func, *args, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return func(*args, **kwargs)

    def test_reuses_repo_snapshot_and_adopts_marker(self):
        snapshot = make_snapshot(self.repo / "models" / MODEL_DIR_NAME)
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(found, snapshot.resolve())
        self.assertEqual(download.calls, [])
        self.assertEqual(snapshot_revision(snapshot), MODEL_REVISION)

    def test_reuses_cwd_snapshot_when_repo_has_none(self):
        snapshot = make_snapshot(
            self.cwd / "models" / MODEL_DIR_NAME, revision=MODEL_REVISION
        )
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(found, snapshot.resolve())
        self.assertEqual(download.calls, [])

    def test_downloads_into_repo_models_when_missing(self):
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        expected = self.repo / "models" / MODEL_DIR_NAME
        self.assertEqual(found, expected)
        self.assertEqual(
            download.calls,
            [{"repo_id": MODEL_ID, "revision": MODEL_REVISION, "local_dir": str(expected)}],
        )
        self.assertEqual(snapshot_revision(found), MODEL_REVISION)

    def test_explicit_model_dir_is_used_and_downloaded_if_incomplete(self):
        target = self.root / "custom-models"
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={"SEB_MODEL_DIR": str(target)},
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(found, target.resolve())
        self.assertEqual(len(download.calls), 1)

    def test_explicit_wrong_revision_is_refused(self):
        target = make_snapshot(self.repo / "pinned-other", revision="deadbeef" * 5)
        download = FakeDownload()
        with self.assertRaises(RevisionMismatchError):
            self.quiet(
                resolve_model_dir,
                repo_root=self.repo,
                env={"SEB_MODEL_DIR": str(target)},
                cwd=self.cwd,
                download=download,
            )
        self.assertEqual(download.calls, [])

    def test_cwd_snapshot_with_wrong_marker_is_ignored(self):
        bad = make_snapshot(
            self.cwd / "models" / MODEL_DIR_NAME, revision="0" * 40
        )
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        self.assertNotEqual(found, bad.resolve())
        self.assertEqual(found, self.repo / "models" / MODEL_DIR_NAME)
        self.assertEqual(len(download.calls), 1)

    def test_incomplete_snapshot_is_not_reused(self):
        # Metadata and index exist, but weight shards were never downloaded.
        incomplete = self.repo / "models" / MODEL_DIR_NAME
        make_snapshot(incomplete, with_shards=False)
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(found, incomplete.resolve())
        self.assertEqual(len(download.calls), 1)
        self.assertTrue((found / SHARD_NAME).is_file())
        self.assertEqual(snapshot_revision(found), MODEL_REVISION)

    def test_truncated_shard_is_not_reused(self):
        snapshot = make_snapshot(self.repo / "models" / MODEL_DIR_NAME)
        shard = snapshot / SHARD_NAME
        shard.write_bytes(b"x")
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(found, snapshot.resolve())
        self.assertEqual(len(download.calls), 1)
        self.assertEqual(shard.read_bytes(), SHARD_BYTES)

    def test_index_total_size_mismatch_is_not_reused(self):
        snapshot = make_snapshot(
            self.repo / "models" / MODEL_DIR_NAME, total_size=len(PAYLOAD) + 1
        )
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={},
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(found, snapshot.resolve())
        self.assertEqual(len(download.calls), 1)

    def test_env_overrides_repo_and_revision(self):
        download = FakeDownload()
        found = self.quiet(
            resolve_model_dir,
            repo_root=self.repo,
            env={
                "SEB_MODEL_ID": "someone/other-model",
                "SEB_MODEL_REVISION": "1" * 40,
            },
            cwd=self.cwd,
            download=download,
        )
        self.assertEqual(
            download.calls,
            [{"repo_id": "someone/other-model", "revision": "1" * 40, "local_dir": str(found)}],
        )
        self.assertEqual(snapshot_revision(found), "1" * 40)


if __name__ == "__main__":
    unittest.main()
