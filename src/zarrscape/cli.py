"""The ``zarrscape`` command line.

Each command calls the same Python function as the library, so the command line holds no logic of its own.
Commands are added as their parts are built (view, publish, demo, describe, validate).
"""

import argparse

from zarrscape import __version__


def build_parser() -> argparse.ArgumentParser:
    """Make the argument parser for the ``zarrscape`` command.

    Returns
    -------
    argparse.ArgumentParser
        The parser, with ``--version`` and one sub-command per built part.

    Examples
    --------
    >>> parser = build_parser()
    >>> parser.prog
    'zarrscape'
    """
    parser = argparse.ArgumentParser(
        prog="zarrscape",
        description="Stream gridded data onto 3D terrain from a tiled Zarr store.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"zarrscape {__version__}",
    )
    parser.add_subparsers(dest="command", title="commands")
    return parser


def run(parser: argparse.ArgumentParser, argv: list[str] | None) -> int:
    """Parse the arguments and run the chosen command.

    Every sub-command stores the function that runs it as ``run`` (``subparser.set_defaults(run=...)``); that
    function gets the parsed arguments and returns the exit code.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser from :func:`build_parser`.
    argv : list of str or None
        The arguments after ``zarrscape``. ``None`` reads them from the command line.

    Returns
    -------
    int
        The exit code: 0 when the command succeeded.

    Examples
    --------
    >>> run(build_parser(), [])  # doctest: +ELLIPSIS
    usage: zarrscape ...
    0
    """
    arguments = parser.parse_args(argv)
    command = getattr(arguments, "run", None)
    if command is None:
        # no command given: show what the commands are
        parser.print_help()
        return 0
    return int(command(arguments))


def main(argv: list[str] | None = None) -> int:
    """Run the ``zarrscape`` command.

    Parameters
    ----------
    argv : list of str, optional
        The arguments after ``zarrscape``. ``None`` reads them from the command line.

    Returns
    -------
    int
        The exit code: 0 when the command succeeded.

    Examples
    --------
    >>> main([])  # doctest: +ELLIPSIS
    usage: zarrscape ...
    0
    """
    return run(build_parser(), argv)
