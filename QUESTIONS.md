# Questions for Anant

Agents add a question here when a work package needs a decision the plan doesn't make, or an OK for something
outward-facing. Then they continue with other work. Anant answers inline (`**Answer:** ...`) at a check-in.

Format:

```
## Q<n> (YYYY-MM-DD, WP<n>): short title
Context: why it came up.
Options: A ... / B ...
Recommendation: ...
Blocking: what waits on it.
**Answer:**
```

---

## Q1 (2026-12-13, planning): where does the GitHub repo live? (PLAN N1)
Context: needed at WP12 / release.
Options: A: AnantGahlaut/zarrscape · B: a CryoGARS organisation repo (ask the lab).
Recommendation: ask the lab; A if there's no answer by Dec 22.
Blocking: the release only.
**Answer (2026-12-13):** A, `AnantGahlaut/zarrscape`, private until release.

## Q2 (2026-12-13, planning): PyPI account and publishing method (PLAN N3)
Context: only Anant can create the PyPI and TestPyPI accounts, both with 2FA.
Options: A: trusted publishing from GitHub Actions (no token on the laptop) · B: an API token.
Recommendation: A (it needs the GitHub repo from Q1 first).
Blocking: the release only.
**Answer (2026-12-14):** A, trusted publishing from GitHub Actions (Anant creates the PyPI and TestPyPI accounts and registers the repo).

## Q3 (2026-12-13, planning): push to a private GitHub repo early, so CI runs on all three systems?
Context: a local check can only test Windows (this laptop). The GitHub workflow tests Windows, Linux and macOS with
Python 3.12 and 3.13, but only once the code is on GitHub. Waiting until release means Linux and macOS problems show
up at the last minute.
Options: A: create a **private** repo at M1 (Dec ~18) and push after each WP, so CI runs on every push · B: wait
until release (Linux and macOS are untested until then).
Recommendation: A (private, so nothing is public until you decide). It needs Q1's answer (where the repo lives).
Blocking: cross-platform testing only; everything else continues.
**Answer (2026-12-13):** use GitHub's workflow as the gate (no local CI script). The repo is created in WP0, and
agents have standing permission to push to it (private only; public, releases and PyPI still need an OK).

## Q4 (2026-12-13, WP1): the kinds table's shape (interface A4)
Context: WP1 implemented A4 as a frozen dataclass `KindInfo` with `resampling_finer` / `resampling_coarser` / `step` /
`value_range`, and the phase kind maps with nearest (finer) and the circular mean (coarser). The first draft of A4
said a dict with `resampling_up` / `resampling_down` / `scale`, and bilinear for phase.
Options: A: keep the dataclass and Anant's approved table (the defaults he reviewed on 2026-12-13) · B: revert to the
draft.
Recommendation: A.
Blocking: nothing.
**Answer (2026-12-13):** A. Anant approved the table ("okay as is") in the session; TASKS.md A4 now matches the code.

## Q5 (2026-12-13, WP2): does `factor_to` / `aligned` compare shapes?
Context: A1 first said "other == self.scaled(factor)", which would also require the same shape. A layer can cover only
part of the base (e.g. a LiDAR flight inside a larger DEM), so the grid compares only whether the cells line up; the
store checks extents separately.
Options: A: cells only (shapes may differ) · B: cells and shape.
Recommendation: A. A1's comment now says so.
Blocking: nothing (WP3 builds on A; easy to tighten if Anant prefers B).
**Answer (2026-12-14):** A, cells only; shapes may differ.

## Q6 (2026-12-13, WP3): four small corrections to the WP3 spec, found by the review
Context: the WP3 review found these places where the code and TASKS.md differ. The code's choice is applied and
TASKS.md / PLAN.md now say so; each is easy to change back.
1. `dimension_names` are `["y<n>", "x<n>"]` for level n, not `["y", "x"]`: xarray opens a layer's group as one
   dataset, and levels of different sizes can't share a dimension name.
2. The build number is `YYYYMMDD-HHMMSS.ffffff` (to the microsecond), so two changes in the same second still get
   different numbers and the viewer never shows a stale copy.
3. `xarray.open_zarr(path, group="base/0")` can't work (base/0 is an array, not a group); the test opens
   `group="base"`, which gives every level of the base as a variable.
4. The explicit `levels` list (e.g. [3, 6, 15, 30, 60, 99]) needs coarsening by factors other than 2, so it moves to
   WP4 with the readers.
Recommendation: keep all four.
Blocking: nothing.
**Answer (2026-12-14):** keep all four.

## Q7 (2026-12-14, WP5): where does the Banner Summit data bundle live?
Context: `zs.examples.banner_summit()` needs about 105 MB of public data (3 m LiDAR DEM and March 2021 snow depth,
cropped Landsat 8 and NAIP) somewhere anyone can download it; it can't go in the pip package. The bundle is prepared
(not uploaded). The zarrscape repo is private until release, so its releases can't be downloaded publicly yet.
Options: A: attach it to zarrscape's own GitHub release when the repo goes public for v0.1 (the upload becomes a
step of WP12) · B: a separate small public repo now (e.g. `zarrscape-data`) · C: the public snow-depth-agu2026 repo
(not recommended: it exists for the poster's QR code) · later, Zenodo for a citable DOI.
Recommendation: A. Until then the example and its tests run from a local copy; only the slow internet test waits.
Blocking: the slow internet test only.
**Answer (2026-12-14):** A, zarrscape's own GitHub release (tag `banner-summit-data-v1`), uploaded when the repo goes public for v0.1 (a step of WP12).

## Q8 (2026-12-14, WP6): no CORS on a local store's server
Context: the approved WP6 design said the local server sends CORS headers ("pages from other addresses may read").
The review showed that with `Access-Control-Allow-Origin: *`, any web page open in the same browser could read a
served store once it guesses the port. The viewer and a local store come from the same address, so CORS isn't
needed there; only the giant test scene (a viewer on another port reads it) keeps it. The server also answers only
requests addressed to 127.0.0.1 or localhost (blocking DNS rebinding).
Options: A: no CORS for local stores, CORS only for the giant scene (built) · B: CORS everywhere, as first planned.
Recommendation: A.
Blocking: nothing.
**Answer (2026-12-15):** A, no CORS for local stores (Anant).
