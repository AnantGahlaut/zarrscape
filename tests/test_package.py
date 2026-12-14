import importlib.metadata
import re
import runpy
import subprocess
import sys

import pytest

import zarrscape


def test_version_is_a_pep440_development_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", zarrscape.__version__)


def test_installed_metadata_matches_the_package_version():
    assert importlib.metadata.version("zarrscape") == zarrscape.__version__


def test_python_dash_m_runs_the_command_line():
    result = subprocess.run(
        [sys.executable, "-m", "zarrscape", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == f"zarrscape {zarrscape.__version__}"


def test_python_dash_m_exits_with_the_command_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["zarrscape"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("zarrscape", run_name="__main__")
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("usage: zarrscape")
