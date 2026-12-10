"""Copy the prospective B5 capture ledger to dated, verified backup folders."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ggTrader.lab.etf_capture import CaptureError, verify_ledger
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from b5_capture_lock import capture_lock  # noqa: E402
from b5_option_a_pilot import _read_pin_payload  # noqa: E402

SUMS_NAME = "SHA256SUMS.txt"
STAMP_FORMAT = "%Y%m%dT%H%M%SZ"


class LedgerBackup:
    """Copies one ledger directory and its sidecar files into dated backup folders."""

    def __init__(self, ledger_root: Path, pin_file: Path) -> None:
        self.ledger_root = ledger_root
        self.pin_file = pin_file
        # Sidecars share the ledger's name (init, capture, latest, frozen prefix, acknowledged).
        self.sidecars = sorted(
            path for path in ledger_root.parent.glob(f"{ledger_root.name}-*") if path.is_file()
        )

    @staticmethod
    def _sums(root: Path) -> dict[str, str]:
        """Return the SHA-256 of every file under a folder, keyed by relative path."""
        return {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != SUMS_NAME
        }

    def _stage(self, staging: Path) -> dict[str, str]:
        """Copy the ledger and sidecars into a staging folder, returning source hashes."""
        shutil.copytree(self.ledger_root, staging / self.ledger_root.name)
        for sidecar in self.sidecars:
            shutil.copy2(sidecar, staging / sidecar.name)
        return self._sums(staging)

    def _latest_sums(self, destination: Path) -> dict[str, str] | None:
        """Return the hashes recorded by the newest finished copy, if any."""
        copies = sorted(
            path
            for path in destination.glob("2*T*Z")
            if path.is_dir() and (path / SUMS_NAME).is_file()
        )
        if not copies:
            return None
        lines = (copies[-1] / SUMS_NAME).read_text().splitlines()
        return {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines if line}

    def run(self, destinations: list[Path], *, now: datetime | None = None) -> list[str]:
        """Back up under both collector locks; return one message per destination."""
        messages: list[str] = []
        with capture_lock(self.ledger_root):
            # Verify the live ledger first so a damaged ledger is never copied as a good backup.
            verify_ledger(self.ledger_root, expected_pin=_read_pin_payload(self.pin_file))
            stamp = (now or datetime.now(timezone.utc)).strftime(STAMP_FORMAT)
            for destination in destinations:
                messages.append(self._copy_to(destination, stamp))
        return messages

    def _copy_to(self, destination: Path, stamp: str) -> str:
        """Write one verified copy, or report that nothing changed since the last one."""
        destination.mkdir(parents=True, exist_ok=True)
        final = destination / stamp
        if final.exists():
            raise FileExistsError(f"backup folder already exists: {final}")
        staging = destination / f".tmp-{stamp}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        try:
            sums = self._stage(staging)
            if sums == self._latest_sums(destination):
                return f"unchanged since the last copy in {destination}"
            copied = staging / self.ledger_root.name
            pin = staging / self.pin_file.name
            verify_ledger(copied, expected_pin=_read_pin_payload(pin))
            lines = [f"{digest}  {name}\n" for name, digest in sorted(sums.items())]
            (staging / SUMS_NAME).write_text("".join(lines))
            staging.rename(final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return f"copied {len(sums)} files to {final}"


def main(argv: list[str] | None = None) -> int:
    """Back up the ledger and return 1 if any destination failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--ledger-pin", type=Path, required=True)
    parser.add_argument("--destination", type=Path, action="append", required=True)
    args = parser.parse_args(argv)
    backup = LedgerBackup(args.ledger_root, args.ledger_pin)
    failures = 0
    for destination in args.destination:
        try:
            print(backup.run([destination])[0])
        except (CaptureError, OSError, ValueError, KeyError, TimeoutError) as exc:
            print(f"backup to {destination} failed: {exc}")
            failures += 1
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
