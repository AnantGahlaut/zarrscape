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
**Answer:**

## Q2 (2026-12-13, planning): PyPI account and publishing method (PLAN N3)
Context: only Anant can create the PyPI and TestPyPI accounts, both with 2FA.
Options: A: trusted publishing from GitHub Actions (no token on the laptop) · B: an API token.
Recommendation: A (it needs the GitHub repo from Q1 first).
Blocking: the release only.
**Answer:**
