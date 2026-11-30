"""Resume the authorized overnight data-gap downloads without database writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import zipfile
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path, PureWindowsPath

import requests

ROOT = Path("/media/thesix/ggTrader-data")
SPREAD_URL = "https://dataverse.harvard.edu/api/access/datafile/10372527"
PREDICTORS_URL = (
    "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/"
    "ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40/"
    "Firm%20Level%20Characteristics/Predictors.parquet"
)


CONTACT = Path("~/.config/ggtrader/sec_contact")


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


CHECKSUMS = {
    SPREAD_URL: ("md5", "f80b7f8be234f79b9b21d0d9b44f17e0"),
    PREDICTORS_URL: ("sha256", "8ed1aae86e820bfe0233dcc49d8bee057e087c64afabd3a15dbe016d96171edd"),
}


def record_file(path: Path, url: str, sha256: str | None = None) -> None:
    """Atomically record the downloaded file and replace its manifest entry."""
    manifest = path.parent / "MANIFEST.json"
    payload = json.loads(manifest.read_text()) if manifest.exists() else {"files": []}
    entry = {
        "name": path.name,
        "url": url,
        "size": path.stat().st_size,
        "sha256": sha256 or digest(path),
        "date_read": datetime.now(timezone.utc).isoformat(),
    }
    if url in CHECKSUMS:
        algorithm, expected = CHECKSUMS[url]
        entry["expected_checksum"] = {"algorithm": algorithm, "value": expected, "verified": True}
    payload["files"] = [item for item in payload["files"] if item["name"] != path.name] + [entry]
    tmp = manifest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, manifest)


def verify_existing(path: Path, url: str, expected_size: int | None = None) -> bool:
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
                and (expected_size is None or item["size"] == expected_size)
                and item["sha256"] == digest(path)
                and (url not in CHECKSUMS or checksum(path, CHECKSUMS[url][0]) == CHECKSUMS[url][1])
            ):
                return True
    raise FileExistsError(f"Refusing to overwrite {path}")


def checksum(path: Path, algorithm: str) -> str:
    """Compute a publisher checksum without loading the file into memory."""
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(path: Path, url: str, hashes: dict[str, str] | None = None) -> None:
    """Validate publisher checksums and SEC archive structure before promotion."""
    if url in CHECKSUMS:
        algorithm, expected = CHECKSUMS[url]
        if (hashes[algorithm] if hashes is not None else checksum(path, algorithm)) != expected:
            raise ValueError(f"Publisher checksum mismatch for {path}")
    if url.startswith("https://www.sec.gov/"):
        try:
            if not zipfile.is_zipfile(path):
                raise ValueError(f"Invalid SEC zip: {path}")
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                if (
                    not names
                    or any(
                        name.startswith(("/", "\\"))
                        or bool(PureWindowsPath(name).drive)
                        or ".." in name.replace("\\", "/").split("/")
                        for name in names
                    )
                    or archive.testzip() is not None
                ):
                    raise ValueError(f"Unsafe or corrupt SEC zip: {path}")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Corrupt SEC zip: {path}") from exc


def get_with_retry(url: str, headers: dict[str, str]) -> requests.Response:
    """Retry temporary HTTP errors at most three times."""
    for attempt in range(3):
        try:
            response = requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(30, 180),
                allow_redirects=not url.startswith("https://www.sec.gov/"),
            )
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            print(f"Connection failed; retrying {url}", flush=True)
            time.sleep(2**attempt)
            continue
        if response.status_code != 429 and response.status_code < 500:
            return response
        if attempt == 2:
            return response
        retry_after = response.headers.get("Retry-After")
        delay = float(2**attempt)
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                try:
                    delay = (
                        parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)
                    ).total_seconds()
                except (ValueError, TypeError, OverflowError):
                    pass
        response.close()
        print(f"Temporary HTTP error; retrying {url}", flush=True)
        if not math.isfinite(delay):
            delay = 2**attempt
        time.sleep(min(60, max(2**attempt, delay)))
    raise RuntimeError("Retry loop exhausted")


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
        if expected_size is not None and path.stat().st_size != expected_size:
            raise RuntimeError(f"Unexpected size for {path}")
        validate(path, url)
        record_file(path, url)
        part.unlink()
        meta.unlink()
        return
    if verify_existing(path, url, expected_size):
        return
    if part.exists() and not part.stat().st_size:
        print(f"Clearing empty partial download: {part}", flush=True)
        part.unlink()
        meta.unlink(missing_ok=True)
    offset = part.stat().st_size if part.exists() else 0
    request_headers = dict(headers)
    if offset:
        try:
            saved = json.loads(meta.read_text())
        except (OSError, ValueError):
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        if "validator" in saved and not isinstance(saved["validator"], str):
            saved = {}
        if (
            saved.get("url") == url
            and saved.get("total") == offset
            and (expected_size is None or offset == expected_size)
        ):
            try:
                validate(part, url)
            except ValueError:
                part.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                raise
            os.link(part, path)
            record_file(path, url)
            part.unlink()
            meta.unlink()
            return
        if (
            saved.get("url") != url
            or not isinstance(saved.get("validator"), str)
            or not saved["validator"]
            or saved["validator"].startswith("W/")
            or not saved.get("total")
            or not isinstance(saved.get("total"), int)
            or offset >= saved["total"]
        ):
            print(f"Clearing unusable partial download: {part}", flush=True)
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            offset = 0
        if offset:
            request_headers.update({"Range": f"bytes={offset}-", "If-Range": saved["validator"]})
    request_headers["Accept-Encoding"] = "identity"
    print(f"Downloading {path.name} from byte {offset}", flush=True)
    with get_with_retry(url, request_headers) as response:
        if response.status_code == 416:
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            raise RuntimeError(f"Range rejected; cleared stale partial download {part}")
        response.raise_for_status()
        if 300 <= response.status_code < 400:
            raise RuntimeError(f"Unexpected redirect for {path.name}")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise RuntimeError(f"Unexpected content encoding for {path.name}")
        if offset and response.status_code == 200:
            length = response.headers.get("Content-Length")
            if length is not None and expected_size is not None and int(length) != expected_size:
                raise RuntimeError(f"Unexpected Content-Length for {path.name}: {length}")
            print(f"Server restarted download: {path.name}", flush=True)
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            offset = 0
        if offset:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if response.status_code != 206 or not match or int(match.group(1)) != offset:
                raise RuntimeError(f"Server did not safely resume {part}")
            total = int(match.group(3))
            if total != saved["total"]:
                raise RuntimeError(f"Content-Range total changed for {part}")
        else:
            if response.status_code != 200:
                raise RuntimeError(f"Unexpected download status for {path.name}")
            total = (
                int(response.headers["Content-Length"])
                if "Content-Length" in response.headers
                else None
            )
            validator = response.headers.get("ETag")
            if not validator or validator.startswith("W/"):
                validator = response.headers.get("Last-Modified")
            meta.write_text(json.dumps({"url": url, "validator": validator, "total": total}) + "\n")
        if total is not None and expected_size is not None and total != expected_size:
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            raise RuntimeError(f"Unexpected Content-Length for {path.name}: {total}")
        hashes = {"md5": hashlib.md5(), "sha256": hashlib.sha256()}
        if offset:
            with part.open("rb") as existing:
                for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                    for hasher in hashes.values():
                        hasher.update(chunk)
        with part.open("ab" if offset else "xb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
                    for hasher in hashes.values():
                        hasher.update(chunk)
    size = part.stat().st_size
    if (total is not None and size != total) or (
        expected_size is not None and size != expected_size
    ):
        raise RuntimeError(f"Incomplete or unexpected size for {part}: {size}")
    try:
        results = {name: hasher.hexdigest() for name, hasher in hashes.items()}
        validate(part, url, results)
    except ValueError:
        part.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
        raise
    # Link is atomic and refuses a destination that appeared during the download.
    os.link(part, path)
    record_file(path, url, results["sha256"])
    part.unlink()
    meta.unlink()


def main() -> None:
    """Download the two academic files and the 18 SEC quarterly indexes serially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not os.path.ismount("/media/thesix"):
        raise RuntimeError("/media/thesix is not mounted")
    contact = CONTACT.expanduser().read_text().strip()
    if not contact or "\n" in contact or "\r" in contact:
        raise ValueError("SEC contact file must contain one nonempty line")
    failures = []
    for folder, name, url, size in (
        ("spread", "data.csv", SPREAD_URL, 575232124),
        ("open-source-asset-pricing", "Predictors.parquet", PREDICTORS_URL, 1934347395),
    ):
        try:
            download(destination(ROOT / folder, name), url, {}, size)
        except Exception as exc:
            failures.append(
                f"{url}: {type(exc).__name__}: {str(exc).replace(contact, '[redacted]')}"
            )
    for year in range(1994, 1999):
        for quarter in range(1, 5):
            if year == 1994 and quarter < 3:
                continue
            url = f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.zip"
            try:
                download(
                    destination(ROOT / "sec-index", f"{year}-Q{quarter}-master.zip"),
                    url,
                    {"User-Agent": contact},
                )
            except Exception as exc:
                failures.append(
                    f"{url}: {type(exc).__name__}: {str(exc).replace(contact, '[redacted]')}"
                )
            time.sleep(0.25)
    if failures:
        raise SystemExit("Failed downloads:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
