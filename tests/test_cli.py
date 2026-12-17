import argparse
import json
import urllib.parse

import numpy as np
import pytest

import zarrscape
import zarrscape.examples
import zarrscape.viewing
from zarrscape.cli import build_parser, main, run
from zarrscape.grid import Grid
from zarrscape.publishing import PAGE_FILE
from zarrscape.store import Store


@pytest.fixture
def store(tmp_path):
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
    site = Store.create(tmp_path / "site.zarr", base=(np.full((100, 90), 2000.0), grid))
    site.add_layer("snow", np.linspace(0.0, 2.0, 9000).reshape(100, 90), units="m")
    site.add_layer("model", np.linspace(0.0, 1.0, 9000).reshape(100, 90), units="m")
    return site


@pytest.fixture
def shown(monkeypatch):
    """Record what zarrscape.view is asked to show, instead of opening a window."""
    calls = []
    monkeypatch.setattr(zarrscape.viewing, "view", lambda store, **options: calls.append((store, options)))
    return calls


def test_version_flag_prints_the_version_and_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"zarrscape {zarrscape.__version__}"


def test_no_command_prints_the_usage_and_returns_zero(capsys):
    exit_code = main([])
    assert exit_code == 0
    assert capsys.readouterr().out.startswith("usage: zarrscape")


def test_an_unknown_argument_is_an_error_with_exit_code_2(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["no-such-command"])
    assert exit_info.value.code == 2
    assert "invalid choice: 'no-such-command'" in capsys.readouterr().err


def test_parser_is_named_zarrscape():
    assert build_parser().prog == "zarrscape"


def test_run_calls_the_chosen_command_and_returns_its_exit_code():
    parser = argparse.ArgumentParser(prog="zarrscape")
    commands = parser.add_subparsers(dest="command")
    echo = commands.add_parser("echo")
    echo.add_argument("word")
    echo.set_defaults(run=lambda arguments: 3 if arguments.word == "three" else 0)
    assert run(parser, ["echo", "three"]) == 3
    assert run(parser, ["echo", "other"]) == 0


def test_describe_prints_the_grid_and_layers(store, capsys):
    assert main(["describe", str(store.path)]) == 0
    printed = capsys.readouterr().out
    assert "base grid: EPSG:32611, 10 m cells" in printed and "snow" in printed and "model" in printed


def test_validate_says_how_many_problems_and_fails_when_there_are_some(store, capsys, monkeypatch):
    assert main(["validate", str(store.path)]) == 0
    assert capsys.readouterr().out.strip().endswith("0 problems")
    monkeypatch.setattr(Store, "validate", lambda self: ["a shard is missing"])
    assert main(["validate", str(store.path)]) == 1
    printed = capsys.readouterr().out
    assert "problem: a shard is missing" in printed and printed.strip().endswith("1 problem")


def test_a_folder_that_is_not_a_store_is_one_line_and_exit_code_1(tmp_path, capsys):
    assert main(["describe", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("zarrscape: ") and "is not a zarrscape store" in error and "Traceback" not in error


def test_view_passes_every_option_on(store, shown):
    assert main(["view", str(store.path), "--layer", "snow", "--shading", "strong", "--no-legend", "--menu"]) == 0
    assert (
        main(["view", str(store.path), "--layer", "snow", "--layer", "model", "--sun", "225,30", "--window", "tab"])
        == 0
    )
    (first_store, first), (_, second) = shown
    assert first_store == str(store.path)
    assert first["layer"] == "snow" and first["layers"] is None and first["shading"] == "strong"
    assert first["legend"] is False and first["menu"] is True and first["info"] is True and first["block"] is True
    assert second["layer"] is None and second["layers"] == ["snow", "model"]
    assert second["sun"] == (225.0, 30.0) and second["window"] == "tab" and second["menu"] is None


def test_a_badly_written_sun_is_refused_before_anything_runs(store, shown, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["view", str(store.path), "--sun", "south"])
    assert exit_info.value.code == 2 and "DIRECTION,HEIGHT" in capsys.readouterr().err
    assert shown == []


def test_ctrl_c_while_viewing_ends_quietly_with_exit_code_130(store, monkeypatch):
    def interrupted(store, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr(zarrscape.viewing, "view", interrupted)
    assert main(["view", str(store.path)]) == 130


def test_publish_writes_the_folder_with_the_options(store, tmp_path, capsys):
    folder = tmp_path / "page"
    assert main(["publish", str(store.path), str(folder), "--layer", "model", "--no-north"]) == 0
    assert str(folder) in capsys.readouterr().out
    address = urllib.parse.parse_qs(json.loads((folder / PAGE_FILE).read_text())["address"])
    assert address == {"store": ["site.zarr"], "layer": ["model"], "north": ["0"]}
    assert main(["publish", str(store.path), str(folder)]) == 1  # an earlier publish: not without --overwrite
    assert "overwrite" in capsys.readouterr().err
    assert main(["publish", str(store.path), str(folder), "--overwrite"]) == 0


def test_demo_builds_checks_and_shows_the_synthetic_site_then_cleans_up(store, tmp_path, shown, monkeypatch):
    built = []

    def small_synthetic(path, *, overwrite=False, workers=None):
        built.append(path)
        return store

    temporary = tmp_path / "demo-temporary"
    temporary.mkdir()
    monkeypatch.setattr(zarrscape.examples, "synthetic", small_synthetic)
    monkeypatch.setattr("tempfile.mkdtemp", lambda prefix: str(temporary))
    assert main(["demo", "--window", "tab"]) == 0
    assert built == [temporary / "synthetic.zarr"] and shown == [
        (store, {"window": "tab", "port": None, "block": True})
    ]
    assert not temporary.exists()  # the temporary folder is removed afterwards
    kept = tmp_path / "kept"
    assert main(["demo", "--folder", str(kept), "--no-open"]) == 0
    assert built[-1] == kept / "synthetic.zarr" and len(shown) == 1  # built, not shown
    monkeypatch.setattr(Store, "validate", lambda self: ["a shard is missing"])
    assert main(["demo", "--folder", str(kept), "--no-open"]) == 1


def test_python_dash_m_zarrscape_runs_the_command_line():
    import subprocess
    import sys

    finished = subprocess.run([sys.executable, "-m", "zarrscape", "--version"], capture_output=True, text=True)
    assert finished.returncode == 0 and finished.stdout.strip() == f"zarrscape {zarrscape.__version__}"
