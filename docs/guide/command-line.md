# Command line

Installing zarrscape adds a `zarrscape` command (also `python -m zarrscape`). Each command calls the Python function
of the same name, with the same options.

| Command | Does | Python |
| --- | --- | --- |
| `zarrscape view STORE` | show a store (a folder or a URL) | `zs.view` |
| `zarrscape publish STORE FOLDER` | write a folder any static host serves | `zs.publish` |
| `zarrscape demo` | build the synthetic example site and show it | `zarrscape.examples.synthetic` |
| `zarrscape describe STORE` | print its grid and layers | `Store.describe` |
| `zarrscape validate STORE` | check it; exit code 1 when it has problems | `Store.validate` |

## Options of view and publish

```
zarrscape view site.zarr --layer snow --shading sun --sun 225,30
zarrscape view site.zarr --layer snow@2021-03-15 --layer model      # two linked maps
zarrscape publish site.zarr site_web --layer snow --no-north
zarrscape publish site.zarr site_link --store-url https://my-bucket.s3.amazonaws.com/site.zarr
```

| Option | Meaning |
| --- | --- |
| `--layer LAYER` | the layer to show; give it up to 4 times for linked maps |
| `--shading {soft,strong,flat,sun}`, `--sun DIRECTION,HEIGHT`, `--light` | the lighting |
| `--exaggeration`, `--detail`, `--resolution METRES`, `--tiles` | as in `zs.view` |
| `--menu` / `--no-menu`, `--no-legend`, `--no-info`, `--no-scale`, `--no-north` | show or hide parts of the screen |
| `--window {app,tab}`, `--port` | (view, demo) where it opens |
| `--store-url URL`, `--overwrite` | (publish) link to a hosted store; replace an earlier publish |
| `--folder PATH`, `--no-open` | (demo) where to build it (kept); build and check it only |

`zarrscape COMMAND --help` lists every option. A problem with the input (a missing store, an unknown layer) is
printed as one line, with exit code 1.
