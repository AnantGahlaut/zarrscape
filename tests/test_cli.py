import argparse

import pytest

import zarrscape
from zarrscape.cli import build_parser, main, run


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
    assert "unrecognized arguments: no-such-command" in capsys.readouterr().err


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
