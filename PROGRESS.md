# zarrscape progress log

Agents append one entry per work package (or per day of work), newest at the bottom; see CLAUDE.md "Reporting".
Anant reads this at check-ins.

Template:

```
## YYYY-MM-DD · WP<n> <name> · ✅ / 🟨 / ⛔
Built: files and what they do (one line each).
Tests: N passed, M failed (names of failures); slow tests and their timings.
Not done / problems: ...
Try it: one or two commands Anant can run.
```

---

## 2026-12-13 · planning · ✅
Built: PLAN.md draft 4 (v0 scope, the base and its choices, no maximum size, Zarr v3 + sharding, schedule), CLAUDE.md
(rules for agents), TASKS.md (interfaces + 12 work packages), this log, QUESTIONS.md.
Decisions made today by Anant: name zarrscape; app window with tab fallback; rasterio + pyproj required; the base;
no maximum size; Zarr v3 + sharding written by zarr-python (Python >= 3.12); all map types (RGB + time-series player
in 0.2); release around Jan 3; agents build, Anant checks in at M1-M5.
Try it: read TASKS.md section A (the interfaces) and B (the order). WP0 is next.
