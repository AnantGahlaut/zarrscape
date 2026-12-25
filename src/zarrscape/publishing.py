"""Publish a store as a folder that any static web host serves (GitHub Pages, S3, a plain web server).

The folder holds the viewer's files, the store (or only a link to a store hosted elsewhere) and
``zarrscape-page.json``, which tells the page which store to show and how. Opening the folder's address shows the
store as :func:`zarrscape.view` would; options added to the address (``?layer=...``) still override. Hosts needn't
answer byte ranges: the viewer then reads each shard file whole (slower, the same values).
"""

import json
import shutil
import urllib.parse
import warnings
from pathlib import Path
from typing import Any

from zarrscape.server import VIEWER_FOLDER
from zarrscape.store import BUILD_FOLDER, DESCRIPTION_FILE, REBUILD_FOLDER, Store
from zarrscape.viewing import view_options

PAGE_FILE = "zarrscape-page.json"  # which store the published page shows, and how
NO_JEKYLL = ".nojekyll"  # GitHub Pages then serves files as they are (Jekyll would hide names starting with _)
VIEWER_SUFFIXES = (".html", ".js", ".css")  # the viewer's own files (its README stays in the package)
PAGES_SITE_LIMIT = 1_000_000_000  # GitHub Pages: a site of at most 1 GB
PAGES_FILE_LIMIT = 100_000_000  # and no file over 100 MB


def publish(
    store: Any,
    folder: str | Path,
    *,
    store_url: str | None = None,
    overwrite: bool = False,
    layer: str | None = None,
    layers: list[str] | None = None,
    shading: str | None = None,
    sun: tuple[float, float] | None = None,
    light: float | None = None,
    exaggeration: float | None = None,
    resolution: float | None = None,
    detail: float | None = None,
    tiles: int | None = None,
    menu: bool | None = None,
    legend: bool = True,
    info: bool = True,
    scale: bool = True,
    north: bool = True,
) -> Path:
    """Write a folder that shows a store when any static web host serves it.

    Experimental: the options and the folder's layout may change in 0.2.

    The folder gets the viewer, a copy of the store (unless ``store_url`` links to one hosted elsewhere) and
    ``zarrscape-page.json``. Other files already in the folder (a ``.git`` folder, a README, ``CNAME``) are left as
    they are, so a GitHub Pages checkout can be published into.

    Parameters
    ----------
    store : str, Path, Store
        A store's folder (or :class:`~zarrscape.Store`), or a store's URL (``http://`` or ``https://``: linked,
        not copied).
    folder : str or Path
        Where to write. Made if missing.
    store_url : str, optional
        For a local store: the address it will be hosted at (e.g. an S3 bucket); the page links to it and the store
        isn't copied. The options are still checked against the local store.
    overwrite : bool, default False
        Replace the files of an earlier publish in ``folder``. Only files that publish wrote are ever replaced.
    layer, layers, shading, sun, light, exaggeration, resolution, detail, tiles, menu, legend, info, scale, north
        What the page shows first, as for :func:`zarrscape.view`.

    Returns
    -------
    Path
        The folder. Serve it (``python -m http.server`` in it, or upload it) and open its address.

    Raises
    ------
    ValueError
        For a store with problems (:meth:`Store.validate`), an option the store doesn't have, or ``store_url`` with a
        store given by URL. Nothing is written then.
    FileExistsError
        When ``folder`` holds a file publish would write: one from an earlier publish (pass ``overwrite=True``), or
        one publish didn't write (never replaced).

    Warns
    -----
    UserWarning
        When the copied store is over GitHub Pages' limits (1 GB a site, 100 MB a file).

    Examples
    --------
    >>> zs.publish("site.zarr", "site_page", layer="snow_depth")  # doctest: +SKIP
    >>> zs.publish("site.zarr", "site_page", store_url="https://bucket.s3.amazonaws.com/site.zarr")  # doctest: +SKIP
    """
    remote = isinstance(store, str) and "://" in store
    if remote and store_url is not None:
        raise ValueError("a store given by its URL is linked already; store_url is for a local store")
    local = None if remote else (store if isinstance(store, Store) else Store.open(store))
    if local is not None:
        problems = local.validate()
        if problems:
            raise ValueError(f"{local.path} has problems, so it isn't published: " + "; ".join(problems[:3]))
    options = view_options(
        store if local is None else local,
        layer=layer,
        layers=layers,
        shading=shading,
        sun=sun,
        light=light,
        exaggeration=exaggeration,
        resolution=resolution,
        detail=detail,
        tiles=tiles,
        menu=menu,
        legend=legend,
        info=info,
        scale=scale,
        north=north,
    )
    copied = local if store_url is None else None  # the store copied into the folder, if it is
    viewer_files = sorted(path for path in VIEWER_FOLDER.iterdir() if path.suffix in VIEWER_SUFFIXES)
    names = [path.name for path in viewer_files] + [PAGE_FILE, NO_JEKYLL]
    folder = Path(folder)
    keep = None if local is None else local.path.resolve()  # the store being published: never touched
    if keep is not None and folder.resolve().is_relative_to(keep):
        raise ValueError(f"{folder} is inside the store {keep}; publish to a folder outside it")
    if copied is not None:
        store_name = copied.path.resolve().name  # the folder's own name, also for "." or a path ending in ".."
        if store_name.casefold() in {name.casefold() for name in names}:
            raise ValueError(f"a store named {store_name!r} would replace one of the viewer's files; rename it")
        names.append(store_name)
    _make_room(folder, names, overwrite, keep)

    folder.mkdir(parents=True, exist_ok=True)
    # the page file first: it lists what this publish writes, so a publish that fails part-way can be replaced
    if copied is not None:
        address_store = urllib.parse.quote(store_name)  # a folder name, as a URL path ("#" and "%" escaped)
    else:
        address_store = store_url if store_url is not None else str(store)
    address = urllib.parse.urlencode(
        {"store": address_store, **options}, doseq=True, quote_via=urllib.parse.quote, safe=":/"
    )
    page = {"address": address, "files": names}
    (folder / PAGE_FILE).write_text(json.dumps(page, indent=1) + "\n", encoding="utf-8")
    (folder / NO_JEKYLL).write_text("", encoding="utf-8")
    for path in viewer_files:
        shutil.copyfile(path, folder / path.name)
    if copied is not None:
        ignored = shutil.ignore_patterns(BUILD_FOLDER, REBUILD_FOLDER)  # unfinished builds stay behind
        shutil.copytree(copied.path, folder / store_name, ignore=ignored)
        _warn_if_too_big_for_pages(folder / store_name)
    return folder


def _make_room(folder: Path, names: list[str], overwrite: bool, keep: Path | None) -> None:
    """Check that ``names`` can be written in ``folder`` and remove those an earlier publish wrote (``overwrite``).

    Nothing is removed unless every name can be: a file publish didn't write is never replaced, nor a link (or
    junction), nor anything holding ``keep`` (the store being published). An earlier publish's list is trusted only
    for what publish writes: the viewer's files, its own two files, and stores (folders holding a store
    description), so an edited list can't make it remove anything else.
    """
    if not folder.exists():
        return
    if not folder.is_dir():
        raise FileExistsError(f"{folder} is a file, not a folder")
    earlier: set[str] = set()
    page_file = folder / PAGE_FILE
    if page_file.is_file():
        try:
            listed = json.loads(page_file.read_text(encoding="utf-8")).get("files", [])
        except (ValueError, AttributeError):
            listed = []
        earlier = (
            {name for name in listed if isinstance(name, str) and _entry_name(name)}
            if isinstance(listed, list)
            else set()
        )
        earlier.add(PAGE_FILE)
    present = [name for name in names if (folder / name).exists() or _is_link(folder / name)]
    foreign = [name for name in present if name not in earlier or _is_link(folder / name)]
    if foreign:
        raise FileExistsError(
            f"{folder} already holds {', '.join(foreign[:5])}, which publish didn't write; "
            "publish into an empty folder, or move them"
        )
    if present and not overwrite:
        raise FileExistsError(f"{folder} holds an earlier publish; pass overwrite=True to replace it")
    removals = []
    for name in sorted(earlier):
        path = folder / name
        if _is_link(path) or not path.exists():
            continue
        written_file = path.is_file() and (name in (PAGE_FILE, NO_JEKYLL) or path.suffix in VIEWER_SUFFIXES)
        written_store = path.is_dir() and (path / DESCRIPTION_FILE).is_file()
        if written_file or written_store:
            removals.append(path)
    for path in removals:
        if keep is not None and keep.is_relative_to(path.resolve()):
            raise ValueError(
                f"the store being published, {keep}, is the earlier publish's copy in {folder}; publish from the "
                "original store, or copy this one somewhere else first"
            )
    for path in removals:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _entry_name(name: str) -> bool:
    """Whether ``name`` names an entry directly in a folder (not a path, a drive, "." or "..")."""
    pure = Path(name)
    return name not in (".", "..") and not pure.anchor and pure.parts == (name,)


def _is_link(path: Path) -> bool:
    """Whether ``path`` is a symbolic link or (Windows) a junction: never followed or replaced."""
    return path.is_symlink() or path.is_junction()


def _warn_if_too_big_for_pages(store_folder: Path) -> None:
    """Warn when a copied store is over GitHub Pages' limits (other hosts have none)."""
    sizes = [path.stat().st_size for path in store_folder.rglob("*") if path.is_file()]
    total = sum(sizes)
    largest = max(sizes, default=0)
    if total > PAGES_SITE_LIMIT:
        warnings.warn(
            f"the store is {total / 1e9:.1f} GB; GitHub Pages serves sites of up to 1 GB. Host it elsewhere (e.g. "
            "S3) and publish with store_url=",
            UserWarning,
            stacklevel=3,
        )
    if largest > PAGES_FILE_LIMIT:
        warnings.warn(
            f"the store has a file of {largest / 1e6:.0f} MB; GitHub Pages refuses files over 100 MB",
            UserWarning,
            stacklevel=3,
        )
