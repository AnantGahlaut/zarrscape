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

## 2026-12-13 · WP0 Project setup + the quality gate · ✅
Built:
- `pyproject.toml`: dependencies, dev extras, and the ruff / mypy / pytest / coverage settings (90 % gate, doctests on).
- `src/zarrscape/__init__.py`: the version, `0.1.0.dev0`.
- `src/zarrscape/cli.py`: `zarrscape --version` and help, plus `run()` dispatch for future commands.
- `src/zarrscape/__main__.py`: `python -m zarrscape`.
- `src/zarrscape/viewer/README.md`.
- `tests/`.
- `.github/workflows/ci.yml`:
  - lint and types;
  - tests on Windows / Linux / macOS x Python 3.12 / 3.13;
  - viewer checks;
  - package: the wheel built and installed into a fresh venv on all three systems;
  - slow tests, on manual trigger.
- `.pre-commit-config.yaml`.
- The private repo https://github.com/AnantGahlaut/zarrscape.

Tests: 12 passed, coverage 100 %.
- 9 tests: test_version_is_a_development_release_of_0_1_0, test_installed_metadata_matches_the_package_version,
  test_python_dash_m_runs_the_command_line, test_python_dash_m_exits_with_the_exit_code_of_main,
  test_version_flag_prints_the_version_and_exits_cleanly, test_no_command_prints_the_usage_and_returns_zero,
  test_an_unknown_argument_is_an_error_with_exit_code_2, test_parser_is_named_zarrscape,
  test_run_calls_the_chosen_command_and_returns_its_exit_code.
- 3 doctests.

"Done when":
- First CI run green on every job (slow skipped as intended):
  https://github.com/AnantGahlaut/zarrscape/actions/runs/49182458785, then after the review fixes
  https://github.com/AnantGahlaut/zarrscape/actions/runs/49183909005.
- A deliberately broken commit (unused import) on a throwaway branch failed the lint job with F401:
  https://github.com/AnantGahlaut/zarrscape/actions/runs/49182660801. The branch was deleted.
- pre-commit blocks a local commit with a ruff error: tested in a temporary clone (exit 1, nothing committed).

Review: a fresh reviewer found 10 items, and all were fixed except the last one in this list.
- Separate CI concurrency per event, so a push can't cancel a slow run.
- The slow job passes while there are no slow tests (exit code 5).
- No empty command list in the CLI.
- PLAN.md restored: the ruff hook had reformatted its example code. ruff now formats Python only, with `force-exclude`.
- Stronger version and `python -m` tests.
- The wheel check is an allowlist.
- Doctests run locally too.
- checkout v5, setup-python v6, setup-node v5 with Node 22, setup-chrome v2.
- The README / viewer wording matches what exists.
- Not changed: the first WP0 commit's subject is 78 characters (it's on GitHub already, and pushed history isn't
  rewritten).

History: before the first push, older local commit messages were reworded to drop "Co-Authored-By" lines. A backup
bundle of the old history is kept outside the repo.

Try it: `.venv\Scripts\zarrscape --version` · `.venv\Scripts\python -m pytest` · the Actions tab on GitHub.
