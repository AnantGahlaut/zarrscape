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


def test_unknown_command_is_an_error_with_exit_code_2(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["no-such-command"])
    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_parser_is_named_zarrscape():
    assert build_parser().prog == "zarrscape"


def test_a_command_runs_its_function_and_returns_its_exit_code():
    parser = build_parser()
    commands = next(action for action in parser._actions if action.dest == "command")
    echo = commands.add_parser("echo")
    echo.add_argument("word")
    echo.set_defaults(run=lambda arguments: 3 if arguments.word == "three" else 0)
    assert run(parser, ["echo", "three"]) == 3
    assert run(parser, ["echo", "other"]) == 0
