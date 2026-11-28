"""Resume the authorized overnight data-gap downloads without database writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path("/media/thesix/ggTrader-data")
CONTACT = Path.home() / ".config/ggtrader/sec_contact"
SPREAD_URL = "https://dataverse.harvard.edu/api/access/datafile/10372527"
PREDICTORS_URL = (
    "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/"
    "Firm%20Level%20Characteristics/Predictors.parquet"
)


def destination(folder: Path, name: str) -> Path:
    """Reject filenames that could escape the specified folder."""
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Unsafe download filename")
    return folder / name


def digest(path: Path) -> str:
    """Hash a file without loading it into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record_file(path: Path, url: str) -> None:
    """Atomically record the downloaded file and replace its manifest entry."""
    manifest = path.parent / "MANIFEST.json"
    payload = json.loads(manifest.read_text()) if manifest.exists() else {"files": []}
    entry = {
        "name": path.name,
        "url": url,
        "size": path.stat().st_size,
        "sha256": digest(path),
        "date_read": datetime.now(timezone.utc).isoformat(),
    }
    payload["files"] = [item for item in payload["files"] if item["name"] != path.name] + [entry]
    tmp = manifest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, manifest)


def verify_existing(path: Path, url: str) -> bool:
    """Reuse a verified completed file; refuse all other existing files."""
    if not path.exists():
        return False
    manifest = path.parent / "MANIFEST.json"
    if manifest.exists():
        entries = json.loads(manifest.read_text()).get("files", [])
        for item in entries:
            if (
                item["name"] == path.name
                and item["url"] == url
                and item["size"] == path.stat().st_size
                and item["sha256"] == digest(path)
            ):
                return True
    raise FileExistsError(f"Refusing to overwrite {path}")


def download(
    path: Path, url: str, headers: dict[str, str], expected_size: int | None = None
) -> None:
    """Download or resume a partial file using a validated HTTP range response."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    meta = path.with_name(path.name + ".part.json")
    if path.exists() and part.exists() and meta.exists() and os.path.samefile(path, part):
        saved = json.loads(meta.read_text())
        if saved.get("url") != url:
            raise RuntimeError(f"Wrong resume metadata for {part}")
        record_file(path, url)
        part.unlink()
        meta.unlink()
        return
    if verify_existing(path, url):
        return
    if part.exists() and not part.stat().st_size:
        if not meta.exists() or json.loads(meta.read_text()).get("url") != url:
            raise RuntimeError(f"Cannot safely restart {part}")
        part.unlink()
    offset = part.stat().st_size if part.exists() else 0
    request_headers = dict(headers)
    if offset:
        if not meta.exists():
            raise RuntimeError(f"Missing resume metadata for {part}")
        saved = json.loads(meta.read_text())
        if saved["url"] != url or not saved.get("validator"):
            raise RuntimeError(f"Cannot safely resume {part}")
        if saved.get("total") == offset and (expected_size is None or offset == expected_size):
            os.link(part, path)
            record_file(path, url)
            part.unlink()
            meta.unlink()
            return
        request_headers.update({"Range": f"bytes={offset}-", "If-Range": saved["validator"]})
    with requests.get(url, headers=request_headers, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        if offset:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if response.status_code != 206 or not match or int(match.group(1)) != offset:
                raise RuntimeError(f"Server did not safely resume {part}")
            total = int(match.group(3))
        else:
            if response.status_code != 200:
                raise RuntimeError(f"Unexpected download status for {path.name}")
            total = (
                int(response.headers["Content-Length"])
                if "Content-Length" in response.headers
                else None
            )
            validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
            meta.write_text(json.dumps({"url": url, "validator": validator, "total": total}) + "\n")
        with part.open("ab" if offset else "xb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    size = part.stat().st_size
    if (total is not None and size != total) or (
        expected_size is not None and size != expected_size
    ):
        raise RuntimeError(f"Incomplete or unexpected size for {part}: {size}")
    # Link is atomic and refuses a destination that appeared during the download.
    os.link(part, path)
    record_file(path, url)
    part.unlink()
    meta.unlink()


def main() -> None:
    """Download the two academic files and the 18 SEC quarterly indexes serially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    contact = CONTACT.read_text().strip()
    if not contact or "\n" in contact or "\r" in contact:
        raise ValueError("SEC contact file must contain one nonempty line")
    download(destination(ROOT / "spread", "data.csv"), SPREAD_URL, {}, 575232124)
    download(
        destination(ROOT / "open-source-asset-pricing", "Predictors.parquet"),
        PREDICTORS_URL,
        {},
        1934347395,
    )
    for year in range(1994, 1999):
        for quarter in range(1, 5):
            if year == 1994 and quarter < 3:
                continue
            url = f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.zip"
            download(
                destination(ROOT / "sec-index", f"{year}-Q{quarter}-master.zip"),
                url,
                {"User-Agent": contact},
            )
            time.sleep(0.25)


if __name__ == "__main__":
    main()
