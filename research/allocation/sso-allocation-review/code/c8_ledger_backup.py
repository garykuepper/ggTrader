"""Copy the prospective C8 capture ledger to dated, verified backup folders."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ggTrader.lab.etf_capture import verify_ledger
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from c8_capture_lock import LOCK_TIMEOUT, capture_lock  # noqa: E402
from c8_ledger_check import _read_pin_payload  # noqa: E402

SUMS_NAME = "SHA256SUMS.txt"
STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
STAMP_PATTERN = re.compile(r"\d{8}T\d{6}Z")
STAGING_PATTERN = re.compile(r"\.tmp-\d{8}T\d{6}Z")
SUMS_LINE = re.compile(r"(?P<digest>[0-9a-f]{64})  (?P<name>[^\n]+)")
DEFAULT_MEDIA_MOUNT = Path("/media/thesix")
DEFAULT_MEDIA_DESTINATION = DEFAULT_MEDIA_MOUNT / "ggTrader-data" / "c8-ledger-backups"
# Sidecar files that sit beside the ledger folder, named by suffix so a stray file is never copied.
SIDECAR_SUFFIXES = (
    "-verify.json",
    "-dry-run.json",
    "-init.json",
    "-capture.json",
    "-latest.json",
    "-frozen-prefix.json",
    "-acknowledged.json",
)


def _default_destinations() -> list[Path]:
    """Return the default backup destinations for the C8 prospective ledger."""
    return [Path.home() / "c8-ledger-backups", DEFAULT_MEDIA_DESTINATION]


@dataclass
class BackupReport:
    """What one backup run did for each destination."""

    copies: list[Path] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


class BackupError(RuntimeError):
    """One or more backup destinations failed; carries the full run report."""

    def __init__(self, report: BackupReport) -> None:
        super().__init__("; ".join(report.failures))
        self.report = report
        self.copies = list(report.copies)
        self.failures = list(report.failures)


class LedgerBackup:
    """Copies one C8 ledger directory and its sidecar files into dated backup folders."""

    def __init__(self, ledger_root: Path, pin_file: Path) -> None:
        self.ledger_root = ledger_root
        self.pin_file = pin_file

    def _sidecars(self) -> list[Path]:
        """Return the sidecar files that exist now; call only while holding the locks."""
        names = {f"{self.ledger_root.name}{suffix}" for suffix in SIDECAR_SUFFIXES}
        found = {self.ledger_root.parent / name for name in names}
        found.add(self.pin_file)
        return sorted(path for path in found if path.is_file())

    @staticmethod
    def _sums(root: Path) -> dict[str, str]:
        """Return the SHA-256 of every file under a folder, keyed by relative path."""
        return {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != SUMS_NAME
        }

    def _stage(self, staging: Path) -> dict[str, str]:
        """Copy the ledger and sidecars into a staging folder, returning the copy's hashes."""
        shutil.copytree(self.ledger_root, staging / self.ledger_root.name)
        for sidecar in self._sidecars():
            shutil.copy2(sidecar, staging / sidecar.name)
        return self._sums(staging)

    def _intact_latest_copy(self, destination: Path) -> tuple[Path, dict[str, str]] | None:
        """Return the newest copy and its hashes only if its files still match and verify."""
        try:
            root = destination.resolve()
            copies = sorted(
                path
                for path in destination.glob("2*T*Z")
                if STAMP_PATTERN.fullmatch(path.name)
                and not path.is_symlink()
                and path.is_dir()
                and path.resolve().parent == root
                and (path / SUMS_NAME).is_file()
            )
            if not copies:
                return None
            newest = copies[-1]
            # A symlink inside a copy could point at a file that later disappears.
            if any(path.is_symlink() for path in newest.rglob("*")):
                return None
            recorded: dict[str, str] = {}
            for line in (newest / SUMS_NAME).read_text().splitlines():
                match = SUMS_LINE.fullmatch(line)
                if match is None or match["name"] in recorded:
                    return None
                recorded[match["name"]] = match["digest"]
            if not recorded or self.pin_file.name not in recorded:
                return None
            if recorded != self._sums(newest):
                return None
            pin = newest / self.pin_file.name
            verify_ledger(newest / self.ledger_root.name, expected_pin=_read_pin_payload(pin))
        except Exception:  # noqa: BLE001 - any failure means the old copy is not trusted
            return None
        return newest, recorded

    @staticmethod
    def _require_mounted(destination: Path, resolved: Path, mounts: list[Path]) -> None:
        """Fail unless every required volume the destination uses is mounted and holds it."""
        absolute = Path(os.path.abspath(destination))
        for mount in mounts:
            volume = mount.resolve()
            named = Path(os.path.abspath(mount)) in (absolute, *absolute.parents)
            inside = volume in (resolved, *resolved.parents)
            if named and not inside:
                raise OSError(f"destination resolves outside the required volume: {destination}")
            if inside and not os.path.ismount(volume):
                raise OSError(f"required volume is not mounted: {mount}")

    def _check_destination(self, destination: Path, required_mounts: list[Path]) -> Path:
        """Return the resolved destination; refuse the ledger folder or an unmounted volume."""
        resolved = destination.resolve()
        protected = self.ledger_root.parent.resolve()
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"destination is inside the live ledger folder: {destination}")
        self._require_mounted(destination, resolved, required_mounts)
        return resolved

    def run(
        self,
        destinations: list[Path],
        *,
        now: datetime | None = None,
        required_mounts: list[Path] | None = None,
        lock_timeout: float = LOCK_TIMEOUT,
    ) -> BackupReport:
        """Back up one snapshot to every destination under both collector locks.

        A bad destination is reported without stopping the others. A damaged live
        ledger or a busy lock raises, because nothing may be copied then.
        """
        report = BackupReport()
        # An explicit empty list opts out; None means the safe default, so a caller that names a
        # /media/thesix path can never write into an unmounted mountpoint by omission.
        mounts = [DEFAULT_MEDIA_MOUNT] if required_mounts is None else required_mounts
        # Write only to the paths that were checked, never to a path re-resolved later.
        checked: list[tuple[Path, Path | None, str]] = []
        for destination in destinations:
            try:
                checked.append((destination, self._check_destination(destination, mounts), ""))
            except Exception as exc:  # noqa: BLE001 - a bad path must not stop the others
                checked.append((destination, None, str(exc)))
        with capture_lock(self.ledger_root, timeout=lock_timeout):
            # Verify the live ledger first so a damaged ledger is never copied as a good backup.
            verify_ledger(self.ledger_root, expected_pin=_read_pin_payload(self.pin_file))
            moment = now or datetime.now(timezone.utc)
            if moment.tzinfo is None:
                raise ValueError("now must be timezone-aware")
            stamp = moment.astimezone(timezone.utc).strftime(STAMP_FORMAT)
            # Read the live files once so every destination gets the same snapshot.
            with tempfile.TemporaryDirectory(prefix="c8-backup-") as scratch:
                snapshot = Path(scratch) / "snapshot"
                snapshot.mkdir()
                sums = self._stage(snapshot)
                verify_ledger(
                    snapshot / self.ledger_root.name,
                    expected_pin=_read_pin_payload(snapshot / self.pin_file.name),
                )
                for original, resolved, problem in checked:
                    try:
                        if resolved is None:
                            raise ValueError(problem)
                        # Recheck after the lock wait: the volume may have unmounted meanwhile.
                        self._require_mounted(original, resolved, mounts)
                        copy_dir, message = self._copy_to(resolved, stamp, snapshot, sums)
                        report.copies.append(copy_dir)
                        report.messages.append(message)
                    except Exception as exc:  # noqa: BLE001 - keep going to the next destination
                        report.failures.append(f"backup to {original} failed: {exc}")
        return report

    def _copy_to(
        self, destination: Path, stamp: str, snapshot: Path, sums: dict[str, str]
    ) -> tuple[Path, str]:
        """Publish the one staged snapshot here, or reuse an intact identical latest copy."""
        if not destination.exists():
            destination.mkdir(parents=True, mode=0o700)
        final = destination / stamp
        if final.exists() or final.is_symlink():
            raise FileExistsError(f"backup folder already exists: {final}")
        for leftover in destination.glob(".tmp-*"):
            if STAGING_PATTERN.fullmatch(leftover.name) and not leftover.is_symlink():
                shutil.rmtree(leftover, ignore_errors=True)
        latest = self._intact_latest_copy(destination)
        if latest is not None and latest[1] == sums:
            return latest[0], f"unchanged since the last copy in {destination}"
        staging = destination / f".tmp-{stamp}"
        try:
            shutil.copytree(snapshot, staging)
            staging.chmod(0o700)
            if self._sums(staging) != sums:
                raise OSError(f"copy in {destination} does not match the snapshot")
            pin = staging / self.pin_file.name
            verify_ledger(staging / self.ledger_root.name, expected_pin=_read_pin_payload(pin))
            lines = [f"{digest}  {name}\n" for name, digest in sorted(sums.items())]
            (staging / SUMS_NAME).write_text("".join(lines))
            staging.rename(final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return final, f"copied {len(sums)} files to {final}"


def backup_ledger(
    ledger_root: Path,
    pin_file: Path,
    destinations: list[Path],
    *,
    now: datetime | None = None,
    required_mounts: list[Path] | None = None,
    lock_timeout: float = LOCK_TIMEOUT,
) -> list[Path]:
    """Copy the verified C8 ledger to each destination and return each verified folder."""
    report = LedgerBackup(ledger_root, pin_file).run(
        destinations,
        now=now,
        required_mounts=required_mounts,
        lock_timeout=lock_timeout,
    )
    if report.failures:
        raise BackupError(report)
    return list(report.copies)


def main(argv: list[str] | None = None) -> int:
    """Back up the C8 ledger and return 1 if any destination failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--ledger-pin", type=Path, required=True)
    parser.add_argument(
        "--destination",
        type=Path,
        action="append",
        default=None,
        help=(
            "Backup destination directory (repeatable; defaults to "
            "~/c8-ledger-backups and /media/thesix/ggTrader-data/c8-ledger-backups)."
        ),
    )
    parser.add_argument(
        "--require-mounted",
        type=Path,
        action="append",
        default=None,
        help="Volume that must be a mount point before writing beneath it.",
    )
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=LOCK_TIMEOUT,
        help="Maximum seconds to wait for the C8 capture locks.",
    )
    args = parser.parse_args(argv)
    if args.destination is None:
        destinations = _default_destinations()
        required_mounts = (
            args.require_mounted if args.require_mounted is not None else [DEFAULT_MEDIA_MOUNT]
        )
    else:
        destinations = args.destination
        required_mounts = args.require_mounted

    backup = LedgerBackup(args.ledger_root, args.ledger_pin)
    try:
        report = backup.run(
            destinations,
            required_mounts=required_mounts,
            lock_timeout=args.lock_timeout,
        )
    except Exception as exc:  # noqa: BLE001 - report any refusal and exit non-zero for the alert
        print(f"backup failed: {exc}", file=sys.stderr)
        return 1
    for message in report.messages:
        print(message)
    for failure in report.failures:
        print(failure, file=sys.stderr)
    return int(bool(report.failures))


if __name__ == "__main__":
    raise SystemExit(main())
