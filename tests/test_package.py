import importlib.metadata
import runpy
import subprocess
import sys

import pytest
from packaging.version import Version

import zarrscape


def test_version_is_a_development_release_of_0_1_0():
    version = Version(zarrscape.__version__)
    assert version.is_devrelease
    assert version.base_version == "0.1.0"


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


def test_python_dash_m_exits_with_the_exit_code_of_main(monkeypatch):
    monkeypatch.setattr("zarrscape.cli.main", lambda: 3)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("zarrscape", run_name="__main__")
    assert exit_info.value.code == 3
