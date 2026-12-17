"""Exercise the C8 ledger backup against a synthetic SPY/SSO capture ledger."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab.etf_capture import CaptureError, capture_raw, ledger_pin, verify_ledger
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import c8_ledger_backup as backup_module  # noqa: E402
from c8_ledger_check import _read_pin_payload  # noqa: E402

pytestmark = pytest.mark.study


def _add(
    ledger: dict[str, Any],
    symbol: str,
    kind: str,
    ident: str,
    row: dict[str, Any],
    at: str,
    source: str = "massive",
) -> None:
    """Append an observation and refresh its synthetic sidecar pin."""
    record = capture_raw(
        ledger["ledger_root"],
        instrument=symbol,
        record_kind=kind,
        source=source,
        source_id=ident,
        observed_at=datetime.fromisoformat(at),
        raw=json.dumps(row).encode(),
    )
    ledger["records"].append(record)
    ledger["pin_file"].write_text(json.dumps(ledger_pin(ledger["records"])))


def _add_session(ledger: dict[str, Any], day: str, stamp: str) -> None:
    """Append a complete SPY/SSO session capture at stamp."""
    for symbol in ("SPY", "SSO"):
        _add(
            ledger,
            symbol,
            "price",
            day,
            {"session_date": day, "adjusted": False, "o": 100.0, "c": 100.5},
            stamp,
        )
        for stream in ("split", "distribution"):
            _add(
                ledger,
                symbol,
                "action_coverage",
                f"{stream}:{day}",
                {
                    "stream": stream,
                    "start_date": day,
                    "end_date": day,
                    "complete": True,
                    "events": [],
                },
                stamp,
            )


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    """Return SHA-256 digests of every file under root keyed by relative path."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _run_cli(
    ledger: dict[str, Any],
    destinations: list[Path],
    extra: list[str] | None = None,
) -> int:
    """Run the c8_ledger_backup CLI entry point."""
    args = [
        "--ledger-root",
        str(ledger["ledger_root"]),
        "--ledger-pin",
        str(ledger["pin_file"]),
    ]
    for dest in destinations:
        args += ["--destination", str(dest)]
    if extra:
        args += extra
    return backup_module.main(args)


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Create an isolated synthetic C8 ledger with sidecar files."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    data = tmp_path / "data"
    root = data / "prospective-c8-2026-12-10"
    root.mkdir(parents=True)
    pin = data / "prospective-c8-2026-12-10-latest.json"
    (data / "prospective-c8-2026-12-10-acknowledged.json").write_text("[]")
    state: dict[str, Any] = {
        "data_dir": data,
        "ledger_root": root,
        "pin_file": pin,
        "records": [],
    }
    _add_session(state, "2026-12-09", "2026-12-09T21:28:25-05:00")
    _add_session(state, "2026-12-10", "2026-12-10T20:32:00-05:00")
    return state


def test_backup_copies_and_verifies_chain(ledger: dict[str, Any], tmp_path: Path) -> None:
    """Backup copies ledger and allowlisted sidecars, verifies hashes and chain, leaves live."""
    (ledger["data_dir"] / "prospective-c8-2026-12-10-stray.json").write_text("{}")
    live_before = _snapshot_tree_hashes(ledger["data_dir"])
    dest_a, dest_b = tmp_path / "bk_a", tmp_path / "bk_b"

    copies = backup_module.backup_ledger(
        ledger["ledger_root"],
        ledger["pin_file"],
        [dest_a, dest_b],
    )

    assert len(copies) == 2
    assert copies[0].parent == dest_a.resolve()
    assert copies[1].parent == dest_b.resolve()
    assert copies[0].name == copies[1].name

    sums_texts = []
    for dest, copy_dir in zip((dest_a, dest_b), copies, strict=True):
        assert copy_dir.is_dir()
        assert dest.stat().st_mode & 0o077 == 0
        assert copy_dir.stat().st_mode & 0o077 == 0
        assert (copy_dir / ledger["ledger_root"].name).is_dir()
        assert (copy_dir / ledger["pin_file"].name).is_file()
        assert (copy_dir / "prospective-c8-2026-12-10-acknowledged.json").is_file()
        assert not (copy_dir / "prospective-c8-2026-12-10-stray.json").exists()

        sums_file = copy_dir / backup_module.SUMS_NAME
        assert sums_file.is_file()
        sums_text = sums_file.read_text()
        sums_texts.append(sums_text)
        recorded = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in sums_text.splitlines()
            if line.strip()
        }
        actual = {
            name: digest
            for name, digest in _snapshot_tree_hashes(copy_dir).items()
            if name != backup_module.SUMS_NAME
        }
        assert recorded == actual
        assert ledger["pin_file"].name in recorded

        copied_pin = _read_pin_payload(copy_dir / ledger["pin_file"].name)
        verified = verify_ledger(
            copy_dir / ledger["ledger_root"].name,
            expected_pin=copied_pin,
        )
        assert len(verified) == len(ledger["records"])

    assert sums_texts[0] == sums_texts[1]
    assert _snapshot_tree_hashes(ledger["data_dir"]) == live_before


def test_backup_waits_for_capture_lock(
    ledger: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Backup waits for a held capture lock so it never copies a half-written append."""
    runtime_lock = tmp_path / "ggtrader-c8-capture.lock"
    dest = tmp_path / "bk"
    released = threading.Event()
    holder_ready = threading.Event()
    release_time: list[float] = []
    copy_finished: list[float] = []
    expected_after_append = len(ledger["records"]) + 6

    def hold_and_append() -> None:
        with runtime_lock.open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            holder_ready.set()
            try:
                time.sleep(0.15)
                _add_session(ledger, "2026-12-11", "2026-12-11T20:32:00-05:00")
            finally:
                release_time.append(time.monotonic())
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                released.set()

    worker = threading.Thread(target=hold_and_append)
    worker.start()
    assert holder_ready.wait(timeout=2.0)

    copies = backup_module.backup_ledger(
        ledger["ledger_root"],
        ledger["pin_file"],
        [dest],
        lock_timeout=5.0,
    )
    copy_finished.append(time.monotonic())
    worker.join(timeout=2.0)

    assert released.is_set()
    assert copy_finished[0] >= release_time[0]
    assert len(copies) == 1
    copied_pin = _read_pin_payload(copies[0] / ledger["pin_file"].name)
    verified = verify_ledger(copies[0] / ledger["ledger_root"].name, expected_pin=copied_pin)
    assert len(verified) == expected_after_append

    # Holding the ledger directory lock causes a bounded timeout with nothing written.
    dest_timeout = tmp_path / "bk_dir_timeout"
    dir_fd = os.open(ledger["ledger_root"], os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError):
            backup_module.backup_ledger(
                ledger["ledger_root"],
                ledger["pin_file"],
                [dest_timeout],
                lock_timeout=0.05,
            )
    finally:
        fcntl.flock(dir_fd, fcntl.LOCK_UN)
        os.close(dir_fd)
    assert not dest_timeout.exists()

    # Holding the runtime lock through the CLI exits 1 clearly and writes nothing.
    dest_cli = tmp_path / "bk_cli_timeout"
    with runtime_lock.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            exit_code = _run_cli(ledger, [dest_cli], extra=["--lock-timeout", "0.05"])
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    assert exit_code == 1
    assert "lock" in capsys.readouterr().err.lower()
    assert not dest_cli.exists()


def test_corrupt_copy_is_rejected_and_removed(
    ledger: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A corrupt copy is rejected, reported, and removed with no staging leftover."""
    live_before = _snapshot_tree_hashes(ledger["data_dir"])
    dest_hash = tmp_path / "bk_bad_hash"
    real_copytree = shutil.copytree

    def corrupting_copytree(src: Path, dst: Path, *args: Any, **kwargs: Any) -> Any:
        result = real_copytree(src, dst, *args, **kwargs)
        if Path(dst).name.startswith(".tmp-"):
            obs = Path(dst) / ledger["ledger_root"].name / "observations.jsonl"
            obs.write_bytes(obs.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(backup_module.shutil, "copytree", corrupting_copytree)
    with pytest.raises(backup_module.BackupError, match="does not match the snapshot"):
        backup_module.backup_ledger(ledger["ledger_root"], ledger["pin_file"], [dest_hash])
    assert list(dest_hash.iterdir()) == []
    assert _snapshot_tree_hashes(ledger["data_dir"]) == live_before

    # Chain verification failure on the destination staging copy is also rejected and removed.
    monkeypatch.setattr(backup_module.shutil, "copytree", real_copytree)
    dest_chain = tmp_path / "bk_bad_chain"
    real_verify = backup_module.verify_ledger

    def fail_on_staging(root: Path, *args: Any, **kwargs: Any) -> Any:
        if root.parent.name.startswith(".tmp-"):
            raise CaptureError("corrupt chain in copy")
        return real_verify(root, *args, **kwargs)

    monkeypatch.setattr(backup_module, "verify_ledger", fail_on_staging)
    assert _run_cli(ledger, [dest_chain]) == 1
    assert "corrupt chain in copy" in capsys.readouterr().err
    assert list(dest_chain.iterdir()) == []

    # A damaged live ledger is refused before writing to any destination.
    monkeypatch.setattr(backup_module, "verify_ledger", real_verify)
    ledger["pin_file"].write_text(json.dumps({"record_count": 0, "final_record_sha256": "0" * 64}))
    dest_live = tmp_path / "bk_bad_live"
    assert _run_cli(ledger, [dest_live]) == 1
    assert "failed" in capsys.readouterr().err.lower()
    assert not dest_live.exists()


def test_existing_backup_is_never_overwritten(ledger: dict[str, Any], tmp_path: Path) -> None:
    """Existing backup folders are never overwritten on collision, growth, or damage."""
    dest = tmp_path / "bk"
    t1 = datetime(2026, 12, 10, 20, 50, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 11, 20, 50, tzinfo=timezone.utc)
    t3 = datetime(2026, 12, 12, 20, 50, tzinfo=timezone.utc)

    (copy1,) = backup_module.backup_ledger(
        ledger["ledger_root"], ledger["pin_file"], [dest], now=t1
    )
    copy1_hashes = _snapshot_tree_hashes(copy1)

    # Same timestamp collision refuses and leaves copy1 byte-for-byte intact.
    with pytest.raises(backup_module.BackupError, match="already exists"):
        backup_module.backup_ledger(ledger["ledger_root"], ledger["pin_file"], [dest], now=t1)
    assert _snapshot_tree_hashes(copy1) == copy1_hashes

    # Ledger growth writes a brand new folder beside copy1 without touching copy1.
    _add_session(ledger, "2026-12-11", "2026-12-11T20:32:00-05:00")
    (copy2,) = backup_module.backup_ledger(
        ledger["ledger_root"], ledger["pin_file"], [dest], now=t2
    )
    assert copy2 != copy1
    assert _snapshot_tree_hashes(copy1) == copy1_hashes
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 2

    # Damaging copy2 causes a new folder copy3 to be created; copy2 is never edited.
    (copy2 / ledger["ledger_root"].name / "observations.jsonl").write_text("damaged\n")
    damaged_copy2_hashes = _snapshot_tree_hashes(copy2)
    (copy3,) = backup_module.backup_ledger(
        ledger["ledger_root"], ledger["pin_file"], [dest], now=t3
    )
    assert copy3 not in (copy1, copy2)
    assert _snapshot_tree_hashes(copy1) == copy1_hashes
    assert _snapshot_tree_hashes(copy2) == damaged_copy2_hashes
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 3


def test_unchanged_ledger_reuses_intact_latest_copy(ledger: dict[str, Any], tmp_path: Path) -> None:
    """An unchanged ledger skips making a duplicate copy when the latest copy is intact."""
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["ledger_root"], ledger["pin_file"])
    first = backup.run([dest], now=datetime(2026, 12, 10, 20, 50, tzinfo=timezone.utc))
    second = backup.run([dest], now=datetime(2026, 12, 11, 20, 50, tzinfo=timezone.utc))
    assert first.messages[0].startswith("copied")
    assert "unchanged since the last copy" in second.messages[0]
    assert first.copies == second.copies
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 1
    assert not [p for p in dest.iterdir() if p.name.startswith(".tmp-")]


def test_one_bad_destination_does_not_stop_the_other(
    ledger: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failure at one destination still completes the backup at the other destination."""
    blocker = tmp_path / "file"
    blocker.write_text("x")
    good = tmp_path / "good"

    assert _run_cli(ledger, [blocker / "sub", good]) == 1
    captured = capsys.readouterr()
    assert "failed" in captured.err
    assert "copied" in captured.out
    assert len([p for p in good.iterdir() if not p.name.startswith(".")]) == 1

    good_direct = tmp_path / "good_direct"
    with pytest.raises(backup_module.BackupError) as exc_info:
        backup_module.backup_ledger(
            ledger["ledger_root"],
            ledger["pin_file"],
            [blocker / "sub", good_direct],
        )
    assert len(exc_info.value.copies) == 1
    assert exc_info.value.copies[0].parent == good_direct.resolve()
    assert len(exc_info.value.failures) == 1


def test_destination_inside_live_ledger_folder_is_refused(
    ledger: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Destinations inside or beside the live ledger directory are refused."""
    inside = ledger["ledger_root"] / "backups"
    assert _run_cli(ledger, [inside]) == 1
    assert "inside the live ledger folder" in capsys.readouterr().err
    assert not inside.exists()

    beside = ledger["ledger_root"].parent / "bk"
    assert _run_cli(ledger, [beside]) == 1
    assert "inside the live ledger folder" in capsys.readouterr().err
    assert not beside.exists()


def test_unmounted_required_volume_and_symlink_escape_are_refused(
    ledger: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unmounted required volume or symlink resolving off the volume is refused."""
    volume = tmp_path / "vol"
    volume.mkdir()
    assert _run_cli(ledger, [volume / "bk"], extra=["--require-mounted", str(volume)]) == 1
    assert "not mounted" in capsys.readouterr().err
    assert not (volume / "bk").exists()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (volume / "link").symlink_to(elsewhere)
    backup = backup_module.LedgerBackup(ledger["ledger_root"], ledger["pin_file"])
    report = backup.run([volume / "link"], required_mounts=[volume])
    assert "outside the required volume" in report.failures[0]
    assert not list(elsewhere.iterdir())


def test_untrusted_previous_copies_are_not_reused(ledger: dict[str, Any], tmp_path: Path) -> None:
    """Malformed sums, missing/duplicate pin entries, or symlinks invalidate prior copies."""
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["ledger_root"], ledger["pin_file"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 50, tzinfo=timezone.utc))
    (first,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    sums = first / backup_module.SUMS_NAME
    good_text = sums.read_text()

    for bad in ("not a checksum line\n", "", good_text + good_text.splitlines()[0] + "\n"):
        sums.write_text(bad)
        assert backup._intact_latest_copy(dest) is None

    sums.write_text(good_text)
    (first / "extra-link").symlink_to(sums)
    assert backup._intact_latest_copy(dest) is None
    (first / "extra-link").unlink()

    second = tmp_path / "bk_link"
    second.mkdir()
    (second / "20261210T205000Z").symlink_to(first)
    assert backup._intact_latest_copy(second) is None


def test_only_own_staging_folders_are_removed(ledger: dict[str, Any], tmp_path: Path) -> None:
    """Only stale timestamped staging folders matching our pattern are removed."""
    dest = tmp_path / "bk"
    (dest / ".tmp-other-job").mkdir(parents=True)
    (dest / ".tmp-20260101T000000Z").mkdir()
    assert _run_cli(ledger, [dest]) == 0
    assert (dest / ".tmp-other-job").exists()
    assert not (dest / ".tmp-20260101T000000Z").exists()


def test_sidecar_change_between_destinations_does_not_split_snapshot(
    ledger: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All destinations receive the exact same snapshot read once under the lock."""
    sidecar = ledger["data_dir"] / "prospective-c8-2026-12-10-capture.json"
    sidecar.write_text("first")
    first, second = tmp_path / "a", tmp_path / "b"
    original = backup_module.LedgerBackup._copy_to

    def copy_then_mutate(
        self: backup_module.LedgerBackup, *args: Any, **kwargs: Any
    ) -> tuple[Path, str]:
        result = original(self, *args, **kwargs)
        sidecar.write_text("changed after the first copy")
        return result

    monkeypatch.setattr(backup_module.LedgerBackup, "_copy_to", copy_then_mutate)
    assert _run_cli(ledger, [first, second]) == 0
    sums = [next(d.glob(f"*/{backup_module.SUMS_NAME}")).read_text() for d in (first, second)]
    assert sums[0] == sums[1]
    copied = next(second.glob("*/prospective-c8-2026-12-10-capture.json")).read_text()
    assert copied == "first"


def test_cli_defaults_to_c8_destinations_and_media_mount(
    ledger: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting --destination defaults to ~/c8-ledger-backups and /media/thesix."""
    seen: dict[str, Any] = {}

    def fake_run(
        self: backup_module.LedgerBackup,
        destinations: list[Path],
        *,
        required_mounts: list[Path] | None = None,
        lock_timeout: float = 0.0,
    ) -> backup_module.BackupReport:
        seen["destinations"] = destinations
        seen["required_mounts"] = required_mounts
        seen["lock_timeout"] = lock_timeout
        return backup_module.BackupReport(messages=["ok"])

    monkeypatch.setattr(backup_module.LedgerBackup, "run", fake_run)
    code = backup_module.main(
        ["--ledger-root", str(ledger["ledger_root"]), "--ledger-pin", str(ledger["pin_file"])]
    )
    assert code == 0
    assert seen["destinations"] == [
        Path.home() / "c8-ledger-backups",
        Path("/media/thesix/ggTrader-data/c8-ledger-backups"),
    ]
    assert seen["required_mounts"] == [Path("/media/thesix")]


def test_cli_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """Running main(['--help']) exits cleanly with status 0."""
    with pytest.raises(SystemExit) as exc:
        backup_module.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "c8-ledger-backups" in out


def test_backup_stamp_is_utc_and_naive_time_is_rejected(
    ledger: dict[str, Any], tmp_path: Path
) -> None:
    """A non-UTC aware time is converted to UTC for the folder name; a naive time is refused."""
    eastern = timezone(timedelta(hours=-5))
    moment = datetime(2026, 12, 10, 20, 50, tzinfo=eastern)
    copies = backup_module.backup_ledger(
        ledger["ledger_root"], ledger["pin_file"], [tmp_path / "bk"], now=moment
    )
    assert copies[0].name == "20261211T015000Z"
    with pytest.raises(ValueError, match="timezone-aware"):
        backup_module.backup_ledger(
            ledger["ledger_root"],
            ledger["pin_file"],
            [tmp_path / "bk2"],
            now=datetime(2026, 12, 10, 20, 50),
        )
