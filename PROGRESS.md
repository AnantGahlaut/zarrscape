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

## 2026-12-13 · WP1 kinds.py + pyramid.py · ✅
Built:
- `src/zarrscape/kinds.py`:
  - the approved kinds table (`KindInfo`: zoom-level math, mapping finer / coarser, colours, units, int16 step, fixed
    colour range);
  - `kind_info` (an unknown kind is an error);
  - `nice_step`;
  - `pick_scale`: auto-fit with a warning when a default can't fit; a step the user chose that can't fit is an error;
    offsets on the step; never finer than float64 resolves.
- `src/zarrscape/pyramid.py`:
  - `coarsen` with mean / median / min / max / mode / nearest / phase-mean, worked in strips of rows;
  - `coarser_shape`, `level_shapes`, `blocks`;
  - `pack` / `unpack` (int16, never clips, refuses bad scales);
  - `stats`.

Tests: 115 passed (106 tests + 9 doctests), coverage 100 %. Among them:
- test_the_kinds_table_matches_the_approved_defaults;
- test_an_unknown_kind_is_an_error_naming_the_valid_kinds;
- test_a_default_step_that_cannot_fit_auto_fits_with_a_warning;
- test_a_step_the_user_chose_that_cannot_fit_is_an_error;
- test_values_on_the_step_come_back_exactly;
- test_a_range_that_exactly_fills_the_codes_is_accepted;
- test_each_method_ignores_no_data_in_a_group;
- test_a_group_with_no_data_at_all_stays_no_data;
- test_odd_rows_and_columns_make_half_groups_at_the_edges;
- test_mode_tie_goes_to_the_smaller_class;
- test_nearest_skips_no_data_in_reading_order;
- test_phase_mean_averages_across_the_wrap;
- test_block_by_block_equals_the_whole_level_at_once (3000 x 2500 and 1001 x 777, every method);
- test_pack_refuses_values_that_do_not_fit_instead_of_clipping;
- test_pack_refuses_infinity_and_a_bad_scale_or_offset.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49208949250, green on every job.

Review: a fresh reviewer found 4 bugs and 6 smaller items, all fixed:
- step rounding broke for tiny steps;
- offsets weren't on the step (0 came back as -0.00005);
- a range that exactly fills the codes was refused;
- NaN or infinite scales and offsets got through;
- huge values overflowed;
- infinity inside coarsening;
- memory: a 16,384-cell block would peak at 6-13 GB. Strips bring it to about 1.3-1.9 GB (upper bound), and the
  median dropped from ~70 s to ~22 s per block;
- tests that checked less than their names;
- TASKS.md A4 didn't match the code. It now does (QUESTIONS.md Q4);
- `coarsen_blockwise` (test-only) moved into the tests;
- `level_shapes`' unused parameter (a 0 looped forever) removed.

Try it:
`.venv\Scripts\python -c "from zarrscape.pyramid import coarsen; print(coarsen([[41, 41], [11, 52]], 'mode'))"`
