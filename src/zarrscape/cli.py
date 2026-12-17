"""The ``zarrscape`` command line.

Each command calls the same Python function as the library, so the command line holds no logic of its own:

- ``zarrscape view STORE``: show a store (:func:`zarrscape.view`);
- ``zarrscape publish STORE FOLDER``: a folder any static web host serves (:func:`zarrscape.publish`);
- ``zarrscape demo``: build the synthetic example site and show it (:func:`zarrscape.examples.synthetic`);
- ``zarrscape describe STORE``: its grid and layers (:meth:`zarrscape.Store.describe`);
- ``zarrscape validate STORE``: check it (:meth:`zarrscape.Store.validate`).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from zarrscape import __version__

SHADINGS = ("soft", "strong", "flat", "sun")


def build_parser() -> argparse.ArgumentParser:
    """Make the argument parser for the ``zarrscape`` command.

    Returns
    -------
    argparse.ArgumentParser
        The parser, with ``--version`` and the commands view, publish, demo, describe and validate.

    Examples
    --------
    >>> parser = build_parser()
    >>> parser.prog
    'zarrscape'
    >>> parser.parse_args(["describe", "site.zarr"]).store
    'site.zarr'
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
    commands = parser.add_subparsers(title="commands", metavar="COMMAND")

    view = commands.add_parser("view", help="show a store in the viewer", description="Show a store in the viewer.")
    view.add_argument("store", help="a store's folder or URL")
    _add_view_options(view)
    _add_window_options(view)
    view.set_defaults(run=_view)

    publish = commands.add_parser(
        "publish",
        help="write a folder any static web host serves",
        description="Write a folder that shows a store when any static web host serves it (GitHub Pages, S3).",
    )
    publish.add_argument("store", help="a store's folder or URL")
    publish.add_argument("folder", help="where to write (made if missing)")
    publish.add_argument("--store-url", help="link to the store hosted at this address instead of copying it")
    publish.add_argument("--overwrite", action="store_true", help="replace an earlier publish in the folder")
    _add_view_options(publish)
    publish.set_defaults(run=_publish)

    demo = commands.add_parser(
        "demo",
        help="build the synthetic example site and show it",
        description="Build the synthetic example site (a made-up 4 km mountain with snow) and show it.",
    )
    demo.add_argument(
        "--folder",
        help="where to build it (kept; a synthetic.zarr there is replaced); default: a temporary folder, removed "
        "afterwards",
    )
    demo.add_argument("--no-open", action="store_true", help="build and check it only, without showing it")
    _add_window_options(demo)
    demo.set_defaults(run=_demo)

    describe = commands.add_parser("describe", help="print a store's grid and layers")
    describe.add_argument("store", help="a store's folder")
    describe.set_defaults(run=_describe)

    validate = commands.add_parser("validate", help="check a store (exit code 1 when it has problems)")
    validate.add_argument("store", help="a store's folder")
    validate.set_defaults(run=_validate)
    return parser


def run(parser: argparse.ArgumentParser, argv: list[str] | None) -> int:
    """Parse the arguments and run the chosen command.

    Every command stores the function that runs it as ``run`` (``subparser.set_defaults(run=...)``); that function
    gets the parsed arguments and returns the exit code. A problem with the input (a missing store, an unknown
    layer) is printed as one line, with exit code 1.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser from :func:`build_parser`.
    argv : list of str or None
        The arguments after ``zarrscape``. ``None`` reads them from the command line.

    Returns
    -------
    int
        The exit code: 0 when the command succeeded, 1 when it couldn't, 130 after Ctrl+C.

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
    try:
        return int(command(arguments))
    except (ValueError, OSError) as error:  # input problems, missing or unwritable files: one line, no traceback
        print(f"zarrscape: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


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


def _add_view_options(parser: argparse.ArgumentParser) -> None:
    """Add the options of :func:`zarrscape.view` that choose what is shown."""
    shown = parser.add_argument_group("what is shown")
    shown.add_argument(
        "--layer",
        action="append",
        metavar="LAYER",
        help='the layer draped on the terrain ("name", "name@YYYY-MM-DD" or "name:view"); give it up to 4 times '
        "for linked maps",
    )
    shown.add_argument("--shading", choices=SHADINGS, help="how the terrain is lit (default: soft)")
    shown.add_argument("--sun", type=_sun, metavar="DIRECTION,HEIGHT", help="the sun, in degrees (shading sun)")
    shown.add_argument("--light", type=float, help="the sun's strength, 0 to 1")
    shown.add_argument("--exaggeration", type=float, help="how much heights are stretched")
    shown.add_argument("--resolution", type=float, metavar="METRES", help="a forced cell size")
    shown.add_argument("--detail", type=float, help="cells per pixel: 1 (default), 2 finer, 0.5 coarser")
    shown.add_argument("--tiles", type=int, help="how many tiles the graphics card holds (default 512)")
    shown.add_argument(
        "--menu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="each map's layer name and drop-down (default: shown when there is more than one layer)",
    )
    for name, what in (
        ("legend", "colour bar"),
        ("info", "resolution line"),
        ("scale", "scale bar"),
        ("north", "north arrow"),
    ):
        shown.add_argument(f"--no-{name}", dest=name, action="store_false", help=f"hide the {what}")


def _add_window_options(parser: argparse.ArgumentParser) -> None:
    """Add the options for where the viewer opens."""
    parser.add_argument(
        "--window",
        choices=("app", "tab"),
        default="app",
        help="an app window (default) or a browser tab",
    )
    parser.add_argument("--port", type=int, help="the local server's port (default: any free one)")


def _sun(text: str) -> tuple[float, float]:
    """Read "DIRECTION,HEIGHT" (degrees)."""
    try:
        direction, height = (float(part) for part in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"give the sun as DIRECTION,HEIGHT in degrees, e.g. 225,30; got {text!r}"
        ) from error
    return direction, height


def _view_keywords(arguments: argparse.Namespace) -> dict[str, Any]:
    """Turn the parsed options into :func:`zarrscape.view`'s keywords (one --layer: ``layer``; more: ``layers``)."""
    chosen = arguments.layer or []
    return {
        "layer": chosen[0] if len(chosen) == 1 else None,
        "layers": chosen if len(chosen) > 1 else None,
        "shading": arguments.shading,
        "sun": arguments.sun,
        "light": arguments.light,
        "exaggeration": arguments.exaggeration,
        "resolution": arguments.resolution,
        "detail": arguments.detail,
        "tiles": arguments.tiles,
        "menu": arguments.menu,
        "legend": arguments.legend,
        "info": arguments.info,
        "scale": arguments.scale,
        "north": arguments.north,
    }


def _view(arguments: argparse.Namespace) -> int:
    """``zarrscape view``: show the store until its window is closed (or Ctrl+C)."""
    from zarrscape.viewing import view

    view(arguments.store, **_view_keywords(arguments), window=arguments.window, port=arguments.port, block=True)
    return 0


def _publish(arguments: argparse.Namespace) -> int:
    """``zarrscape publish``: write the folder and say how to look at it."""
    from zarrscape.publishing import publish

    folder = publish(
        arguments.store,
        arguments.folder,
        store_url=arguments.store_url,
        overwrite=arguments.overwrite,
        **_view_keywords(arguments),
    )
    print(f"published to {folder}; to look at it here: python -m http.server --directory {folder}")
    return 0


def _demo(arguments: argparse.Namespace) -> int:
    """``zarrscape demo``: build the synthetic site, check it, and show it."""
    from zarrscape.examples import synthetic
    from zarrscape.viewing import view

    temporary = None if arguments.folder else tempfile.mkdtemp(prefix="zarrscape-demo-")
    path = Path(arguments.folder if temporary is None else temporary) / "synthetic.zarr"
    try:
        print(f"building the synthetic site in {path} ...", flush=True)
        site = synthetic(path, overwrite=True)
        problems = site.validate()
        for problem in problems:
            print(f"problem: {problem}")
        if problems:
            return 1
        print(site.describe())
        if not arguments.no_open:
            view(site, window=arguments.window, port=arguments.port, block=True)
        return 0
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


def _describe(arguments: argparse.Namespace) -> int:
    """``zarrscape describe``: print the store's grid and layers."""
    from zarrscape.store import Store

    print(Store.open(arguments.store).describe())
    return 0


def _validate(arguments: argparse.Namespace) -> int:
    """``zarrscape validate``: print each problem; exit code 1 when there is one."""
    from zarrscape.store import Store

    store = Store.open(arguments.store)
    problems = store.validate()
    for problem in problems:
        print(f"problem: {problem}")
    print(f"{store.path}: {len(problems)} problem{'s' if len(problems) != 1 else ''}")
    return 1 if problems else 0
