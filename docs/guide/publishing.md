# Publishing

**Experimental:** the options and the folder's layout may change in 0.2. A folder you have published keeps working: it
holds its own copy of the viewer.

```python
zs.publish(store, "site_web", layer="snow@2021-03-15")
```

`zs.publish` writes a folder that any static web host can serve: the viewer's files, a copy of the store, and
`zarrscape-page.json`, which tells the page which store to show and how (it takes the same options as `zs.view`).
There is no server code: GitHub Pages, an S3 bucket, or any web server works. Opening the folder's address shows the
store; options in the address (`?layer=landcover`) still override the published ones.

To look at it on your computer first:

```
python -m http.server --directory site_web
```

and open <http://localhost:8000>.

## GitHub Pages

Commit the folder's contents to a repository's Pages branch (or a `docs/` folder Pages serves) and push. The folder
holds a `.nojekyll` file, so GitHub serves every file as it is. GitHub Pages serves sites of up to 1 GB, with no file
over 100 MB; `zs.publish` warns when a store is bigger. You can publish into an existing checkout: only files that an
earlier `zs.publish` wrote are ever replaced (with `overwrite=True`), and everything else (`.git`, a README, a
`CNAME`) is left alone.

## A store hosted elsewhere

For a store too big for Pages, host the store itself somewhere else (an S3 bucket, a lab server) and publish only the
viewer, linked to it:

```python
zs.publish(store, "site_link", store_url="https://my-bucket.s3.amazonaws.com/site.zarr")
```

The host must answer the page's requests from another address: allow `GET` from the page's origin in its CORS
settings. Hosts that answer byte ranges (S3, GitHub Pages and most web servers) are fastest; others work too, as
the viewer then reads each shard file whole.

## Overwriting

Publishing again into the same folder needs `overwrite=True`, and it replaces only what the earlier publish wrote. A
folder that holds files of the same names that `zs.publish` didn't write is refused, and so is publishing a store
into a folder inside itself, or replacing the very copy being published.
