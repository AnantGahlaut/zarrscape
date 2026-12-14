import json
import subprocess
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from zarrscape.store import Store

UTM_11N = 32611

# run in its own process, so its peak memory is the build's alone
BUILD_AND_MEASURE = """
import json
import sys
import time

from zarrscape.store import Store


def peak_memory_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not get_memory_info(get_process(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # macOS gives bytes, Linux kilobytes


store_path, source, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
start = time.perf_counter()
Store.create(store_path, source, base_kind="continuous", precise=False, workers=workers)
print(json.dumps({"seconds": time.perf_counter() - start, "peak_bytes": peak_memory_bytes()}))
"""


def make_mosaic(folder, tiles_across, tile_size):
    """Write one smooth tile and a VRT that repeats it ``tiles_across`` x ``tiles_across`` times, each copy raised
    by 10 m more than the last, so a huge raster needs almost no disk."""
    y, x = np.mgrid[0:tile_size, 0:tile_size]
    tile = (1000.0 + 50.0 * np.sin(x / 300.0) * np.cos(y / 250.0)).astype("float32")
    tile_path = folder / "tile.tif"
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=tile_size,
        width=tile_size,
        count=1,
        dtype="float32",
        crs=f"EPSG:{UTM_11N}",
        transform=from_origin(600000, 5000000, 1, 1),
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dataset:
        dataset.write(tile, 1)
    size = tiles_across * tile_size
    sources = []
    for row in range(tiles_across):
        for col in range(tiles_across):
            sources.append(
                "<ComplexSource>"
                '<SourceFilename relativeToVRT="1">tile.tif</SourceFilename><SourceBand>1</SourceBand>'
                f'<SrcRect xOff="0" yOff="0" xSize="{tile_size}" ySize="{tile_size}"/>'
                f'<DstRect xOff="{col * tile_size}" yOff="{row * tile_size}" xSize="{tile_size}" ySize="{tile_size}"/>'
                f"<ScaleOffset>{10.0 * (row * tiles_across + col)}</ScaleOffset><ScaleRatio>1</ScaleRatio>"
                "</ComplexSource>"
            )
    vrt_path = folder / "mosaic.vrt"
    vrt_path.write_text(
        f'<VRTDataset rasterXSize="{size}" rasterYSize="{size}">'
        f"<SRS>EPSG:{UTM_11N}</SRS><GeoTransform>600000, 1, 0, 5000000, 0, -1</GeoTransform>"
        f'<VRTRasterBand dataType="Float32" band="1">{"".join(sources)}</VRTRasterBand></VRTDataset>'
    )
    return vrt_path, tile


def build_and_measure(folder, source, workers):
    script = folder / "build_and_measure.py"
    script.write_text(BUILD_AND_MEASURE)
    finished = subprocess.run(
        [sys.executable, str(script), str(folder / "big.zarr"), str(source), str(workers)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(finished.stdout.strip().splitlines()[-1])


def check_tiles(store, tile, tiles_across, tile_size):
    step = store.layers[0]["scale_factor"]
    for row, col in ((0, 0), (tiles_across - 1, tiles_across - 1), (tiles_across // 2, 1)):
        window = (slice(row * tile_size, row * tile_size + 300), slice(col * tile_size, col * tile_size + 300))
        expected = tile[:300, :300] + 10.0 * (row * tiles_across + col)
        assert np.max(np.abs(store.read("base", window=window) - expected)) <= step / 2 + 1e-6


def test_a_mosaic_builds_in_its_own_process_and_reports_its_memory(tmp_path):
    vrt_path, tile = make_mosaic(tmp_path, tiles_across=3, tile_size=512)
    measured = build_and_measure(tmp_path, vrt_path, workers=2)
    assert measured["seconds"] > 0 and measured["peak_bytes"] > 10_000_000
    store = Store.open(tmp_path / "big.zarr")
    assert store.grid.shape == (1536, 1536)
    check_tiles(store, tile, tiles_across=3, tile_size=512)
    assert store.validate() == []


@pytest.mark.slow
def test_a_20_gb_raster_builds_in_under_2_gb_of_memory(tmp_path):
    # 18 x 18 copies of a 4096 x 4096 tile: 73,728 x 73,728 cells, 20.3 GB as float32
    vrt_path, tile = make_mosaic(tmp_path, tiles_across=18, tile_size=4096)
    measured = build_and_measure(tmp_path, vrt_path, workers=2)
    # the slow run's report, for PROGRESS.md (shown with pytest -s)
    minutes = measured["seconds"] / 60
    gigabytes = measured["peak_bytes"] / 1e9
    print(f"20.3 GB raster: {minutes:.1f} min, peak memory {gigabytes:.2f} GB")  # noqa: T201
    assert measured["peak_bytes"] < 2e9
    store = Store.open(tmp_path / "big.zarr")
    assert store.grid.shape == (73728, 73728)
    check_tiles(store, tile, tiles_across=18, tile_size=4096)
    assert store.validate() == []
