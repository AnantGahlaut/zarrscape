"""zarrscape: stream gridded data onto 3D terrain from a tiled Zarr store.

A store holds a *base* map (usually terrain) and any number of layers on top of it, each as a pyramid of
resolutions. The viewer streams only the tiles the camera needs, in an app window or on any static web host.
The public names (``Grid``, ``Store``, ``view``, ``publish``) are added as their parts are built; see PLAN.md.
"""

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
