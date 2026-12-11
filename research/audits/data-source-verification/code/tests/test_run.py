"""Check that asking for driver help stays independent of audit inputs."""

import subprocess
import sys
from pathlib import Path

import pytest

from ggTrader.utils.study import study_dir

pytestmark = pytest.mark.study


def test_help_has_no_side_effects(tmp_path: Path) -> None:
    driver = study_dir(__file__) / "code/run.py"
    script = """
import sys

path = sys.argv[1]
with open(path, "rb") as stream:
    code = compile(stream.read(), path, "exec")

def check(event, args):
    if event == 'import' and args[0].split('.')[0] in {'pyarrow', 'psycopg2', 'inventory'}:
        raise AssertionError(f'help imported {args[0]}')
    if event == 'socket.connect' or (
        event == 'open' and isinstance(args[0], str)
        and args[0].endswith(('.csv', '.json', '.parquet', '.env'))
    ):
        raise AssertionError(f'help accessed audit inputs: {event}')

sys.argv = [sys.argv[1], '--help']
sys.addaudithook(check)
exec(code, {'__name__': '__main__', '__file__': path})
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(driver)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--phase {1,2,3,4,5,6}" in result.stdout
    assert "--only {crsp,osap,eps,other}" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_phase_three_dispatches_without_a_live_download(monkeypatch: pytest.MonkeyPatch) -> None:
    import leads

    from ggTrader.utils.study import load_driver

    destination = study_dir(__file__)
    driver = load_driver(destination / "code/run.py")
    calls = []
    monkeypatch.setattr(leads, "run_phase_three", calls.append)

    assert driver.main(["--phase", "3"]) == 0
    assert calls == [destination]
