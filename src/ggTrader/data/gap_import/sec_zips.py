"""Verify downloaded SEC quarterly index archives for the existing loader."""

import hashlib
import io
import json
import re
import stat
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ggTrader.data.kaggle_import.loadlog import LoadFailed
from ggTrader.data.sec_import.cache import CacheEntry

QUARTERS = [
    f"{year}Q{quarter}"
    for year in range(1994, 1999)
    for quarter in range(1, 5)
    if year != 1994 or quarter >= 3
]


def entries_from_zips(folder: Path) -> list[CacheEntry]:
    """Validate the manifest and return exactly the requested quarterly archives."""
    try:
        manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
        records = manifest["files"]
        named = {}
        for record in records:
            name = record["name"]
            if name in named:
                raise ValueError(f"Duplicate manifest entry: {name}")
            named[name] = record
        wanted = {f"{q[:4]}-Q{q[-1]}-master.zip" for q in QUARTERS}
        actual = {p.name for p in folder.iterdir() if p.suffix.lower() == ".zip"}
        if actual != wanted or set(named) != wanted:
            raise ValueError(
                f"Archive or manifest mismatch: missing {sorted(wanted - actual)}; "
                f"unlisted {sorted(actual - set(named))}; extra {sorted(actual - wanted)}; "
                f"manifest missing {sorted(wanted - set(named))}; "
                f"manifest extra {sorted(set(named) - wanted)}"
            )
        entries = []
        for quarter in QUARTERS:
            name = f"{quarter[:4]}-Q{quarter[-1]}-master.zip"
            path = folder / name
            record = named[name]
            body = path.read_bytes()
            digest = hashlib.sha256(body).hexdigest()
            if not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) or digest != record["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {name}")
            with ZipFile(io.BytesIO(body)) as archive:
                members = archive.infolist()
                if (
                    len(members) != 1
                    or members[0].filename != "master.idx"
                    or members[0].is_dir()
                    or stat.S_IFMT(members[0].external_attr >> 16) not in (0, stat.S_IFREG)
                ):
                    raise ValueError(f"Unsafe or unexpected ZIP member: {name}")
            fetched = datetime.fromisoformat(record["date_read"])
            if fetched.utcoffset() is None:
                raise ValueError(f"Missing timestamp timezone: {name}")
            url = f"https://www.sec.gov/Archives/edgar/full-index/{quarter[:4]}/QTR{quarter[-1]}/master.zip"
            entries.append(
                CacheEntry(
                    hashlib.sha256(url.encode()).hexdigest(),
                    url,
                    digest,
                    fetched,
                    200,
                    path.stat().st_size,
                    path.resolve(),
                    "quarterly_index",
                )
            )
        return entries
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        raise LoadFailed(f"Invalid SEC gap source: {exc}") from exc
