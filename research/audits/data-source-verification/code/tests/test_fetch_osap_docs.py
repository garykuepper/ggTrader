"""Verify tagged OSAP documentation acquisition with in-memory HTTP responses."""

import json
from datetime import date
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request
from urllib.response import addinfourl

import fetch_osap_docs
import pytest
from download import download_file

pytestmark = pytest.mark.study


def test_fetch_signal_documentation_uses_tag_listing_and_pins_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """List a requested tag and download only its small pinned CSV."""
    tag = "Data-Release-2026.10"
    revision = "a" * 40
    body = b"Acronym,Detailed Definition\nExample,Test rule\n"

    def open_listing(request: Request, timeout: float) -> BytesIO:
        assert request.full_url.endswith(f"/revision/{tag}?blobs=true")
        return BytesIO(
            json.dumps(
                {
                    "sha": revision,
                    "siblings": [
                        {"rfilename": "SignalDoc.csv", "size": len(body)},
                        {"rfilename": "Predictors.parquet", "size": 1_000_000_000},
                    ],
                }
            ).encode()
        )

    def open_csv(request: Request, timeout: float) -> addinfourl:
        assert request.full_url.endswith(f"/resolve/{revision}/SignalDoc.csv")
        return addinfourl(BytesIO(body), {}, request.full_url, 200)

    monkeypatch.setattr(fetch_osap_docs, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(fetch_osap_docs, "urlopen", open_listing)
    monkeypatch.setattr(fetch_osap_docs, "download_file", partial(download_file, opener=open_csv))

    result = fetch_osap_docs.fetch_signal_documentation(date(2026, 12, 10), "test-doc", ref=tag)

    assert result["revision"] == revision
    assert result["documentation"]["sha256"] == sha256(body).hexdigest()
    assert result["documentation_csv"]["rows"] == 1
    assert {path.name for path in Path(result["manifest"]).parent.iterdir()} == {
        "MANIFEST.json",
        "SignalDoc.csv",
    }
