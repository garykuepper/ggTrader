"""Exercise the B5 ledger backup against a synthetic ledger."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ggTrader.lab.etf_capture import capture_raw, ledger_pin
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import b5_ledger_backup as backup_module  # noqa: E402

pytestmark = pytest.mark.study


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Create an isolated one-record ledger with its sidecar pin."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    data = tmp_path / "data"
    root = data / "ledger-x"
    root.mkdir(parents=True)
    state = {"root": root, "pin": data / "ledger-x-latest.json", "records": []}
    append(state, "2026-12-10T20:20:00-05:00")
    (data / "ledger-x-acknowledged.json").write_text("[]")
    return state


def append(state: dict, at: str) -> None:
    """Append a price observation and refresh the sidecar pin."""
    record = capture_raw(
        state["root"],
        instrument="SPY",
        record_kind="price",
        source="massive",
        source_id=at[:10],
        observed_at=datetime.fromisoformat(at),
        raw=json.dumps({"c": 1}).encode(),
    )
    state["records"].append(record)
    state["pin"].write_text(json.dumps(ledger_pin(state["records"])))


def run(state: dict, dests: list[Path]) -> int:
    """Run the command-line entry point."""
    args = ["--ledger-root", str(state["root"]), "--ledger-pin", str(state["pin"])]
    for dest in dests:
        args += ["--destination", str(dest)]
    return backup_module.main(args)


def test_copy_has_ledger_sidecars_and_sums(ledger: dict, tmp_path: Path, capsys) -> None:
    dest = tmp_path / "bk"
    assert run(ledger, [dest]) == 0
    (folder,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    assert (folder / "ledger-x").is_dir()
    assert (folder / "ledger-x-latest.json").is_file()
    assert (folder / "ledger-x-acknowledged.json").is_file()
    assert "ledger-x-latest.json" in (folder / backup_module.SUMS_NAME).read_text()
    assert "copied" in capsys.readouterr().out


def test_two_destinations_get_identical_sums(ledger: dict, tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    assert run(ledger, [first, second]) == 0
    sums = [next(d.glob(f"*/{backup_module.SUMS_NAME}")).read_text() for d in (first, second)]
    assert sums[0] == sums[1]


def test_unchanged_ledger_is_not_copied_again(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    first = backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    second = backup.run([dest], now=datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc))
    assert first.messages[0].startswith("copied")
    assert "unchanged since the last copy" in second.messages[0]
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 1
    assert not [p for p in dest.iterdir() if p.name.startswith(".tmp-")]


def test_changed_ledger_makes_a_new_copy(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    append(ledger, "2026-12-11T20:20:00-05:00")
    backup.run([dest], now=datetime(2026, 12, 11, 20, 0, tzinfo=timezone.utc))
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 2


def test_damaged_ledger_is_not_copied(ledger: dict, tmp_path: Path, capsys) -> None:
    ledger["pin"].write_text(json.dumps({"head": "wrong"}))
    dest = tmp_path / "bk"
    assert run(ledger, [dest]) == 1
    assert "failed" in capsys.readouterr().err
    assert not dest.exists() or not list(dest.iterdir())


def test_one_bad_destination_does_not_stop_the_other(ledger: dict, tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    good = tmp_path / "good"
    assert run(ledger, [blocker / "sub", good]) == 1
    assert len([p for p in good.iterdir() if not p.name.startswith(".")]) == 1


def test_busy_lock_fails_clearly(ledger: dict, tmp_path: Path, monkeypatch, capsys) -> None:
    from contextlib import contextmanager

    @contextmanager
    def busy(root: Path):
        raise TimeoutError("busy")
        yield

    monkeypatch.setattr(backup_module, "capture_lock", busy)
    assert run(ledger, [tmp_path / "bk"]) == 1
    assert "busy" in capsys.readouterr().err


def test_destination_inside_the_ledger_folder_is_refused(ledger: dict, capsys) -> None:
    inside = ledger["root"] / "backups"
    assert run(ledger, [inside]) == 1
    assert "inside the live ledger folder" in capsys.readouterr().err
    assert not inside.exists()
    beside = ledger["root"].parent / "bk"
    assert run(ledger, [beside]) == 1
    assert not beside.exists()


def test_damaged_previous_copy_does_not_suppress_a_new_one(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    (first,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    (first / "ledger-x" / "observations.jsonl").write_text("damaged")
    backup.run([dest], now=datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc))
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 2


def test_malformed_sums_file_does_not_block_the_next_copy(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    (first,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    (first / backup_module.SUMS_NAME).write_text("not a checksum line\n")
    backup.run([dest], now=datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc))
    assert len([p for p in dest.iterdir() if not p.name.startswith(".")]) == 2


def test_only_named_sidecars_are_copied(ledger: dict, tmp_path: Path) -> None:
    (ledger["root"].parent / "ledger-x-stray.json").write_text("{}")
    (ledger["root"].parent / "ledger-x-capture.json").write_text("{}")
    dest = tmp_path / "bk"
    assert run(ledger, [dest]) == 0
    (folder,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    assert (folder / "ledger-x-capture.json").is_file()
    assert not (folder / "ledger-x-stray.json").exists()


def test_unmounted_required_volume_fails_without_writing(
    ledger: dict, tmp_path: Path, capsys
) -> None:
    volume = tmp_path / "vol"
    volume.mkdir()
    args = [
        "--ledger-root",
        str(ledger["root"]),
        "--ledger-pin",
        str(ledger["pin"]),
        "--destination",
        str(volume / "bk"),
        "--require-mounted",
        str(volume),
    ]
    assert backup_module.main(args) == 1
    assert "not mounted" in capsys.readouterr().err
    assert not (volume / "bk").exists()


def test_new_destination_and_copy_are_private(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    assert run(ledger, [dest]) == 0
    (folder,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    assert dest.stat().st_mode & 0o077 == 0
    assert folder.stat().st_mode & 0o077 == 0


def test_sums_without_the_pin_or_with_duplicates_are_not_trusted(
    ledger: dict, tmp_path: Path
) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    (first,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    sums = first / backup_module.SUMS_NAME
    good = sums.read_text()
    for bad in ("", good + good.splitlines()[0] + "\n"):
        sums.write_text(bad)
        assert backup._intact_latest_sums(dest) is None


def test_symlinked_previous_copy_is_not_trusted(ledger: dict, tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([first], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    (copy,) = [p for p in first.iterdir() if not p.name.startswith(".")]
    second.mkdir()
    (second / "20261210T200000Z").symlink_to(copy)
    assert backup._intact_latest_sums(second) is None


def test_only_own_staging_folders_are_removed(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    (dest / ".tmp-other-job").mkdir(parents=True)
    (dest / ".tmp-20260101T000000Z").mkdir()
    assert run(ledger, [dest]) == 0
    assert (dest / ".tmp-other-job").exists()
    assert not (dest / ".tmp-20260101T000000Z").exists()


def test_null_ledger_record_in_previous_copy_does_not_crash(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    (first,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    (first / "ledger-x" / "observations.jsonl").write_text("null\n")
    assert backup._intact_latest_sums(dest) is None


def test_symlink_inside_previous_copy_is_not_trusted(ledger: dict, tmp_path: Path) -> None:
    dest = tmp_path / "bk"
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    backup.run([dest], now=datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc))
    (first,) = [p for p in dest.iterdir() if not p.name.startswith(".")]
    (first / "extra-link").symlink_to(first / backup_module.SUMS_NAME)
    assert backup._intact_latest_sums(dest) is None


def test_destination_that_resolves_off_the_required_volume_is_refused(
    ledger: dict, tmp_path: Path
) -> None:
    volume = tmp_path / "vol"
    volume.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (volume / "bk").symlink_to(elsewhere)
    backup = backup_module.LedgerBackup(ledger["root"], ledger["pin"])
    report = backup.run([volume / "bk"], required_mounts=[volume])
    assert "outside the required volume" in report.failures[0]
    assert not list(elsewhere.iterdir())


def test_both_destinations_share_one_snapshot_and_stamp(ledger: dict, tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    assert run(ledger, [first, second]) == 0
    names = [p.name for d in (first, second) for p in d.iterdir() if not p.name.startswith(".")]
    assert names[0] == names[1]


def test_failure_goes_to_stderr_and_other_destination_still_copies(
    ledger: dict, tmp_path: Path, capsys
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    good = tmp_path / "good"
    assert run(ledger, [blocker / "sub", good]) == 1
    captured = capsys.readouterr()
    assert "failed" in captured.err
    assert "copied" in captured.out


def test_sidecar_change_between_destinations_does_not_split_the_snapshot(
    ledger: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = ledger["root"].parent / "ledger-x-capture.json"
    sidecar.write_text("first")
    first, second = tmp_path / "a", tmp_path / "b"
    original = backup_module.LedgerBackup._copy_to

    def copy_then_change(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        sidecar.write_text("changed after the first copy")
        return result

    monkeypatch.setattr(backup_module.LedgerBackup, "_copy_to", copy_then_change)
    assert run(ledger, [first, second]) == 0
    sums = [next(d.glob(f"*/{backup_module.SUMS_NAME}")).read_text() for d in (first, second)]
    assert sums[0] == sums[1]
    copied = next(second.glob("*/ledger-x-capture.json")).read_text()
    assert copied == "first"
