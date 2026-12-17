"""zarrscape: stream gridded data onto 3D terrain from a tiled Zarr store.

A store holds a *base* map (usually terrain) and any number of layers on top of it, each as a pyramid of
resolutions. The viewer streams only the tiles the camera needs, in an app window or on any static web host.
The public names: :class:`Grid`, :class:`Store`, :func:`view`, :func:`publish`, :func:`serve` and :class:`Server`;
examples in :mod:`zarrscape.examples`.
"""

__version__ = "0.1.0.dev0"

from zarrscape.grid import Grid  # noqa: E402  (after the version, which the grid doesn't need)
from zarrscape.publishing import publish  # noqa: E402
from zarrscape.server import Server, serve  # noqa: E402
from zarrscape.store import Store  # noqa: E402
from zarrscape.viewing import view  # noqa: E402

__all__ = ["Grid", "Server", "Store", "__version__", "publish", "serve", "view"]
