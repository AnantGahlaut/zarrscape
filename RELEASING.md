# Releasing zarrscape

Releases go to PyPI from GitHub Actions with trusted publishing (`.github/workflows/release.yml`): pushing a version
tag builds the package, publishes it to TestPyPI, then to PyPI. No token is stored anywhere.

## Once: set up publishing

1. Make accounts on [PyPI](https://pypi.org) and [TestPyPI](https://test.pypi.org), both with two-factor
   authentication.
2. On each, add a *pending trusted publisher* (Account settings, Publishing): project `zarrscape`, owner
   `AnantGahlaut`, repository `zarrscape`, workflow `release.yml`, environment `pypi` (on PyPI) or `testpypi` (on
   TestPyPI).
3. In the GitHub repository's Settings, Environments: create `testpypi` and `pypi`. Give `pypi` a required reviewer,
   so every PyPI release waits for an approval.
4. Rehearse: Actions, release, *Run workflow* on `main` publishes the current development version to TestPyPI only.

## Each release

1. Check that CI is green on `main` for the commit to release.
2. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` and start a new empty `## [Unreleased]`.
3. Set `__version__ = "X.Y.Z"` in `src/zarrscape/__init__.py`. Commit both ("Release X.Y.Z"), push, and wait for CI.
4. Tag and push the tag:

   ```
   git tag -a vX.Y.Z -m "zarrscape X.Y.Z"
   git push origin vX.Y.Z
   ```

   The release workflow checks that the tag matches `__version__`, publishes to TestPyPI, then (after the `pypi`
   environment's approval) to PyPI.
5. Check the published package in a new environment:

   ```
   python -m venv check && check/bin/pip install zarrscape==X.Y.Z    # Windows: check\Scripts\pip
   check/bin/zarrscape demo --no-open
   ```

6. Make the GitHub release from the tag, with the changelog's section as its notes:

   ```
   gh release create vX.Y.Z --title "zarrscape X.Y.Z" --notes-file <the changelog section>
   ```

7. Set `__version__` to the next development version (e.g. `"X.Y+1.0.dev0"`), commit and push.

## The Banner Summit example data

`zarrscape.examples.banner_summit()` downloads five public files (LiDAR elevation and snow depth, Landsat 8 and
NAIP) from the GitHub release `banner-summit-data-v1`; `zarrscape.examples.BANNER_FILES` lists them with their
SHA-256 checksums. Once, before the first release that ships the example:

1. Check each file's checksum against `BANNER_FILES`.
2. Make the release with the five files attached:

   ```
   gh release create banner-summit-data-v1 <the five files> --title "Banner Summit example data (v1)" \
     --notes "Public data for zarrscape.examples.banner_summit(): 3 m LiDAR elevation and 2021-03-15 snow depth, Landsat 8 and NAIP, cropped to Banner Summit, Idaho."
   ```

3. Run the slow tests, which download and build it: Actions, ci, *Run workflow* with "Also run the slow tests".
