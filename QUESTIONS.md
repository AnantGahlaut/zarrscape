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
**Answer:**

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
**Answer:**
