"""Tests for safe destinations and manifest updates without network access."""

import json

import pytest

from scripts.fetch_gap_data import destination, record_file, verify_existing


def test_destination_rejects_paths_outside_folder(tmp_path):
    """A remote filename may not escape its download folder."""
    with pytest.raises(ValueError):
        destination(tmp_path, "../outside")


def test_manifest_records_and_verifies_file_without_overwriting(tmp_path):
    """A completed file is reusable only if its recorded hash still agrees."""
    f = destination(tmp_path, "file.txt")
    f.write_bytes(b"hello")
    record_file(f, "https://example.test/file")
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert manifest["files"][0]["size"] == 5
    assert verify_existing(f, "https://example.test/file")
    f.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        verify_existing(f, "https://example.test/file")


def test_untracked_file_is_never_overwritten(tmp_path):
    """An unrelated existing destination must stop the downloader."""
    f = destination(tmp_path, "file.txt")
    f.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        verify_existing(f, "https://example.test/file")
