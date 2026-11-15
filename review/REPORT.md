# Review report: ECM Tracker, November 2026

Branch: `review-fixes` (from `main` at `3584945`). Companion files:

- `REVIEW/ARCHITECTURE.md`: what the program does, data flow, and the invariants its results
  depend on.
- `REVIEW/PLAN.md`: the Critical fixes, in fix order.
- `review/e2e_invariants.py`: an end-to-end invariant check on synthetic data.
- `review/repro/`: the reproduction scripts behind every finding below.

On Windows and default macOS file systems `REVIEW/` and the existing `review/` folder are the same
directory, so git stores these files under `review/`.

## 1. Summary

The codebase is in good shape for its size (about 26k lines of product code plus 12k of tests):

- The layering is clean: Qt-free core, scripting kernel and plugin engines.
- State changes go through one `Session` kernel, and results are immutable.
- File writes are atomic, and inputs are fingerprinted.
- Several earlier reviews (in `review/` and `AUDIT.md`) were largely acted on.

The core numerics are sound:

- The strain fit matched every analytic field (stretch, shear, rotation, R·U) to about 1e-12.
- All three tracking algorithms keep the result invariants.
- Results are bit-identical with 1 or 3 worker processes.

The baseline suite passed before any change.

Every Critical problem was at the edges, where user work meets persistence and the GUI:

- unsaved-work bookkeeping that ignored plugin state;
- two analyses able to share one project file;
- a double-click that applied a tool twice;
- a pressure re-alignment that silently changed on reopen;
- five MTS-plugin paths that silently lost work or produced a wrong reference.

All nine Critical findings are fixed, each with a regression test that failed first and its own
commit. One High finding (non-ASCII image paths on Windows) is also fixed because the fix was
small and contained. The other findings, 1 High and many Medium/Low, are listed in section 4 with
evidence and a suggested fix.

Final verification on the branch:

- `uv run python scripts/check.py` passes: every test module (including the 22 new tests in
  `tests/test_review_critical.py`), `--check-plugin` on every plugin, and the source parse.
- `uv run python review/e2e_invariants.py` passes all 3,500 invariant checks. It covers all
  three algorithms with a non-zero reference frame:
  - result invariants and FB summaries;
  - identical results with 1 or 3 workers;
  - accuracy against the known motion (median error below 0.05 px);
  - cleanup and undo;
  - `.npy`, bundle, CSV and strain exports against the tracked arrays;
  - a project round trip;
  - bit-identical macro replay;
  - the strain of a homogeneous stretch;
  - attribution in a two-analysis workspace.
- The GUI starts through the real entry point (`app.main.main`, offscreen). The main window comes
  up and the application exits with code 0.

Assumptions recorded while working autonomously:

- `mts_assets/` holds what appears to be a real 2016 MTS experiment (12 BMP frames, `VDCCam.log`,
  `sensor/specimen.dat`). It was left untouched. Only the existing test that parses it read-only
  ran against it; every new test and probe uses synthetic data.
- "Critical" was applied literally: silent wrong results or silent data loss. Some reviewer
  "High" ratings were raised to Critical on that basis; a few silent but narrow-trigger issues
  stayed Medium and are marked as such.
- Where intended behaviour was unclear, the fix makes the case fail loudly (warning or
  `SessionError`) instead of choosing a behaviour. These are listed in section 3.

## 2. Fixed issues

All tests are in `tests/test_review_critical.py`, and each was run and seen to fail before its fix.

### CR-1: Plugin work lost without a prompt

Commit `3e5d598`.

**Location:** `app/scripting/session.py` (`save_trackers_transaction`, `load_trackers`,
`_plugin_state_changed`) and `app/models/project_state.py`.

**Bug:**
- Save Trackers and Load Trackers on an untitled analysis called `_mark_saved()`, which also
  marks every plugin engine's project state as saved and deletes the analysis's crash-recovery
  copy. A tracker `.npz` holds no plugin state.
- MTS's automatic tracker save goes through the same path.
- Plugin state set up before any seed point (zones, a pressure file) never counted as unsaved,
  because `has_unsaved_changes` only treated seeds or results as document work.

**Failure scenario:**
1. Open a folder, track, and draw affine zones.
2. File → Save Trackers. `has_unsaved_changes` becomes False and the recovery copy is deleted.
3. Quit. There is no question, and the zones are gone; reopening the `.npz` gives 0 zones.

Evidence: `review/repro/scripting/repro_save_trackers_plugin_state.py` and
`repro_plugin_state_not_unsaved.py`.

**Fix:**
- A plugin project-state change is now document work (`ProjectState.touch_plugin_state`), as
  CLAUDE.md already documented ("i.e. unsaved changes").
- Writing or loading a tracker file marks the analysis saved only when no plugin keeps state the
  file cannot hold. The engine running the save is exempt, because MTS persists its own record in
  its experiment folder.

**Behaviour change:** MTS setup before tracking is now unsaved work. Loading another experiment
asks Save/Discard/Cancel first, and the existing test
`test_resume_tears_down_previous_experiment_views` now answers that question.

**Test:** `PluginWorkIsUnsavedWork` (3 tests).

### CR-2: One project file bound to two open analyses

Commit `b2c358d`.

**Location:** `Session.save_project`, `save_analysis` and `open_project`.

**Bug:** Nothing checked which analysis already owned a project path.

**Failure scenarios:**
- Save As the active analysis onto another open analysis's `.ecmproj`. The OS only asks
  "replace?". The other entry, still labelled and keyed by its own folder, now opens this
  analysis's images and points. `find_analysis(folder_B)` returns A's data.
- A script runs `open_project(p)` on a project that is already open. `save_all_projects()` then
  writes both entries to the same file, and the last writer silently wins: unsaved cleanup with
  17 active points was overwritten by 20.

Evidence: `review/repro/scripting/repro_same_project_twice.py` and `repro_open_project_twice.py`.
The GUI side (`main_window.py:680-686, 785-788`) was reported as G10.

**Fix:** `_claim_project` refuses, with a `SessionError`, any save or open onto a project file
that another open analysis uses. The GUI shows it as "Save failed".

**Test:** `OneProjectFilePerAnalysis` (2 tests).

### CR-3: A double-click applied the active canvas tool twice

Commit `a1366b4`.

**Location:** `app/gui/canvas_view.py`, `mouseDoubleClickEvent`.

**Bug:** The handler forwarded to Qt's default implementation, which delivers the second click
as another `mousePressEvent` to the active interaction.

**Failure scenario:**
- Add tool: one double-click adds two identical seeds. They become duplicate tracks in exports
  and are double-weighted in strain fits.
- Delete tool: one double-click deletes the clicked seed and its nearest neighbour. Seed
  deletion has no undo.
- After tracking, two `remove_points` calls run.

Evidence: `review/repro/gui/repro_doubleclick_platform.py` sends a real platform double-click:
"seeds 196 → 194 (removed 2)" and "194 → 196" (two identical points).

**Fix:** While an interaction is installed, the double-click is not passed on as a press.
Double-click still fits the view.

**Test:** `CanvasDoubleClick` (a real platform-level double-click).

### CR-4: Reopened Pressure–Strain projects silently re-aligned different pressures

Commit `4276164`.

**Location:** `plugins/pressure_strain/engine.py`, `project_state` and `restore_project_state`.

**Bug:** Only the CSV path was saved, and restore re-read and re-aligned it with no check:
- A CSV edited after saving gave new pressures with no warning; the analysis was still "saved".
- The logger's `Timestamp` is local wall-clock time, read in the current computer's time zone,
  while `Image_<epoch ms>` frame names are UTC. Opening the project on a computer in another time
  zone moved every frame's pressure by the zone difference.

**Failure scenario** (`review/repro/plugins/p_pressure_tz.py`): the same files under `TZ=CET-1`
give frames 2–6 at `[120, 150, 180, 210, 240]` mbar; under `TZ=UTC0` they give
`[60, 90, 120, 150, 180]`, with no error (`p_pressure_fingerprint.py` shows the edited-file case).

**Fix:** The project state now also stores the CSV's SHA-256 and where the log's clock sat relative
to the frames (`clock_offset_s − first image time`). Restore refuses when either differs: it raises
`SessionError`, the documented path, so the user is warned and the saved state is kept.
- Local-time frame names move together with the log, so they still restore.
- Projects saved without these fields restore as before.
- The README documents this.

**Test:** `PressureRestoreIsVerified` (4 tests). A one-hour-east `datetime` is patched in to
simulate the time zone.

### CR-5: A failed elastic-energy fit silently set the MTS reference to the window's first sample

Commit `9daab27`.

**Location:** `plugins/mts_uniaxial/engine.py`, `detect_reference`.

**Bug:**
- `elastic_energy_minimum` returns index 0 when the fit fails or the window is too short.
- `detect_reference` deliberately skipped every validity check for this method.
- A search window that begins with a displacement hold makes the fit's initial guess
  non-finite ("Initial guess is outside of provided bounds"). The default whole-crop window
  usually includes such a hold.

**Failure scenario:** `review/repro/mts/probe_energy_engine.py` gives "detected ref_sensor_index: 0
… expected onset near sensor index 220", and the status line reports success. Every zero
(strain, force, displacement) then comes from the wrong frame.

**Fix:** The engine runs the unchanged fit (`_elastic_energy_index`) and reports a too-short window
or a failed fit as a `SessionError`. `reference_algorithms.py` and its SHA-256 lock are untouched,
and successful fits give exactly the same index as before (tested).

**Test:** `MtsEnergyReferenceFailsLoudly` (2 tests).

### CR-6: MTS resume silently ignored the files the user selected

Commit `7b3afbf`.

**Location:** `MtsUniaxialEngine.load_experiment`, `window._set_root_candidate` and
`project_io._source_paths`.

**Bug:** With `resume=True`, the given `images` and `sensor` were parsed, then discarded for the
manifest's paths, while the window kept showing the selected file. A project with a non-default
sensor location could not be resumed unless the default file also existed (handoff finding 12).

**Failure scenario:** `review/repro/mts/probe_resume_ignores_selected_files.py`.
1. The user selects `mts/specimen_corrected.dat` and chooses Resume.
2. The experiment silently uses `mts/specimen.dat`: "max force used 5.0 (corrected file max
   10.0)".

**Fix:**
- `images` and `sensor` default to None: the saved files when resuming, the default locations
  for a fresh load. Macros recorded before replay the same.
- Explicit files that differ from the saved project's are refused.
- When a folder holding a project is chosen, the window fills in the files a resume will use.

**Test:** `MtsResumeUsesTheSelectedFiles` (3 tests).

### CR-7: Esc on "Resume project?" wiped the saved MTS project

Commit `4f664e5`.

**Location:** `plugins/mts_uniaxial/window.py`, `_on_load`.

**Bug:** The question had only Yes/No, so Esc and the close button answered No = "start fresh
(overwrite)". That deletes `reference.json` and `trackers.npz` and discards the tracking. The
automatic tracker save marks the analysis saved, so no unsaved-work question came first.

**Failure scenario:** `review/repro/mts/probe_resume_dialog_esc_nosave.py` gives "after:
completed_through = 2 | trackers.npz exists: False | … core has_result: False".

**Fix:** The question gets a Cancel button. Cancel is the Esc/close answer and leaves everything
untouched, and the text says plainly what Yes and No do.

**Test:** `MtsWindowNeverDestroysByAccident.test_escape_on_the_resume_question_changes_nothing`
(a real Esc key on the real dialog).

### CR-8: Scrolling the MTS window changed the fields under the mouse

Commit `620371b`.

**Location:** `plugins/mts_uniaxial/window.py`.

**Bug:** Spin boxes, sliders and combo boxes in the scrolling panel take wheel events without
having focus.

**Failure scenario** (`review/repro/mts/probe_wheel_discards_tracking.py`):

| One wheel notch over | Result |
|---|---|
| The reference spin box | Sets a new reference: the core's tracking, ROI and seeds are discarded and `trackers.npz` is deleted, with no question. |
| A crop slider | Wipes the reference and the saved tracking. |
| The force-channel box | Silently switches the force channel. |

**Fix:** These widgets get `StrongFocus` plus an event filter: they take the wheel only once
focused, and otherwise the event goes on to the scroll area. A real wheel event scrolls the
panel; this could not be checked headless, because Qt does not propagate synthetic wheel events.

**Test:** `MtsWindowNeverDestroysByAccident.test_scrolling_the_window_over_its_fields_changes_nothing`.

### CR-9: An older `.ecmproj` overwrote newer MTS work in the experiment folder

Commit `e21c521`.

**Location:** `plugins/mts_uniaxial/engine.py` (`restore_project_state`, `_wipe_artifacts`,
`_persist_trackers`, the step and export commands), `project_io.py` and `state.py`.

**Bug:** After restore the engine treated `<root>/mts_uniaxial_project` as its own:
- The next MTS edit (even the specimen width) rewrote the folder's `manifest.json` with the older
  experiment.
- Clearing or re-seeding the restored result deleted the folder's newer `trackers.npz`.

**Failure scenario** (`review/repro/mts/probe_ecmproj_clobbers_folder.py`):
1. A is saved as `.ecmproj`.
2. B works on in the folder only (crop 30…160, reference 4, tracked).
3. Reopening A and changing only the width resets the folder to crop 0…199, reference 2.
4. Re-seeding deletes B's `trackers.npz`, the only copy of that tracking.

**Fix:** At restore, a folder project whose analysis entries differ from the restored record is
marked foreign. The compared entries are fingerprints, sync, crop, reference, zeros and specimen
parameters.
- Every `project_io` writer refuses (`ForeignFolderError`).
- Wipes and tracker persistence skip the folder.
- Sync, crop, reference and exports raise a clear `SessionError`.
- The user is warned once.
- A `trackers.npz` this analysis did not write is never deleted, foreign or not.
- A project that matches its folder still writes there (tested).

**Test:** `MtsFolderWorkSurvivesAnOlderProject` (2 tests).

### H-1 (High): Images under non-ASCII paths failed to load on Windows

Commit `0a7ccd9`.

**Location:** `app/core/image_sequence.py:111` (pairs share it).

**Bug:** `cv2.imread` receives the path in the ANSI code page.

**Failure scenario:** A folder named `Müller_10µm` or `細胞` gives "Failed to load image"
(`review/repro/core/unicode_paths.py`, `review/repro/gui/repro_unicode_path.py`). This was also
handoff finding 10.

**Fix:** The bytes are read with `np.fromfile` and decoded with `cv2.imdecode(IMREAD_UNCHANGED)`,
the same decoder. The pixels and therefore the project fingerprints are unchanged: tested for
16-bit PNG, TIFF, BMP and JPEG.

**Test:** `UnicodeImagePaths` (3 tests).

## 3. Open questions about intended behaviour

1. **MTS and unsaved work (CR-1).** MTS keeps its own copy in the experiment folder, yet its setup
   before tracking is now "unsaved changes" and prompts on close or load, as CLAUDE.md describes
   for all plugin state. If MTS should not prompt, add an opt-out engine flag (e.g.
   `SAVES_OWN_STATE`) rather than reverting: zones and pressure files need the protection.
2. **Pressure log time zone (CR-4).** Refusing on a time-zone mismatch is the loud default. Should
   the logger's time zone (or UTC offset) instead be recorded at load time, or chosen by the
   user, so a project opens identically anywhere?
3. **Energy method (CR-5).** IMPLEMENTATION.md says the energy behaviour was "deliberately
   preserved". The fit is unchanged; only the caller now reports its failures. Is that
   acceptable? Should a u* outside the search window, which is silently clamped to its edge
   (AUDIT M4), also be refused?
4. **Authoritative copy (CR-9).** When an `.ecmproj` and the folder project diverge, which wins?
   Today the folder is protected and the restored analysis is limited until the user reloads.
5. **Resume with other files (CR-6).** Should resume ever accept a different (e.g. relocated)
   sensor file, or always require a fresh load?
6. **High-bit-depth images (H-2 below).** Changing the 16-bit normalization changes fingerprints,
   so existing projects of such images would no longer open. Is a migration acceptable?
7. **Aligned image pairs (C-M3).** Should the strain map and strain export include the alignment's
   scale and shear, as the Affine Zone tool does by default?
8. **Leaving the ROI (C-M1).** Should "points that left the ROI" be judged against the seed
   positions rather than the drawn polygon?
9. **Clear ROI (G6).** Should Clear ROI delete seeds? The session docs say yes; the button
   tooltip says no.
10. **Zones and the reference frame (P6).** Should affine zones (image-coordinate polygons)
    survive a reference move, or should the move at least ask?
11. **Logger offset (pressure).** The offset is the median of `Timestamp − Arduino_ms`, which
    includes serial latency. Was a lower-envelope (minimum) offset intended?
12. **MTS parser ambiguity (M8, M9).** Two `Weg`/`Kraft` columns per axis, or several "…ms"
    columns: fail, or pick by exact name?

## 4. Unfixed findings

Evidence paths are in `review/repro/`. "Static" means found by reading, not run.

### High

- **H-2: 12/14/16-bit images lose most of their intensity resolution.**
  - **Where:** `app/core/image_sequence.py`, `_normalize_to_bgr_u8`.
  - **Evidence:**
    - `uint16` is divided by 257, so 12-bit data stored in 16 bits (0–4095) becomes 16 grey
      levels.
    - Signed and wider integers, and floats outside [0, 1], are clipped to 0–255.
    - AUDIT M3 measured 0.16 px against 0.07 px median error on the same motion; still present.
  - **Usually noticed:** the frames look nearly black.
  - **Fix:** one sequence-wide intensity window computed in `validate_all` (e.g. the global
    0.1/99.9 percentiles), applied to every frame and recorded in projects and exports. This
    changes fingerprints, so plan a migration (question 6).

### Medium

**Scripting / session**

- **S4: Re-aligning an image pair detaches it from its project.**
  - **Where:** `session.py:922-941` → `adopt_sequence` → `ProjectState.load_sequence`.
  - **Effect:** The project path, key and origin are cleared, and the change is not unsaved, so
    closing loses it. Ctrl+S then writes a new `-2` file.
  - **Evidence:** `scripting/repro_pair_realign_detaches.py`.
  - **Fix:** Keep the project path and origin for a re-alignment of the same analysis, and mark
    it unsaved.
- **S5: One plugin can block saving.** If any engine's `project_state()` raises, save, checkpoint,
  switch and Save All all fail (`plugins.py:295-306`; static). **Fix:** save the last known
  state for that plugin and warn.
- **Relative paths and `os.chdir`.** `ImageSequence` stores relative paths verbatim
  (`image_sequence.py:23,85`), so after `os.chdir` frames are re-resolved against the new
  directory. File signatures usually make this fail loudly. Handoff finding 11. **Fix:**
  absolutize paths in `ImageSequence.__init__` and `discover`.

**GUI**

- **G3: Long commands can be interrupted by other commands.**
  - **Bug:** GUI handlers and the Script Editor can start commands during a long command. A
    typed but uncommitted timeline value commits inside `track()`, which then discards minutes of
    tracking as stale.
  - **Evidence:** `gui/repro_timeline_uncommitted.py`.
  - **Fix:** commit pending editor input before actions, and refuse state-changing slots and the
    editor's Run while `session.busy`.
- **G4: Pressing OK in a parameter dialog silently rounds stored values.** For example
  `minDistance` 7.125 becomes 7.13 and `qualityLevel` 0.00015 becomes 0.0001, the change is
  recorded and the project becomes dirty (`dialogs.py:60-69,124-134`;
  `gui/repro_param_rounding.py`). **Fix:** apply only edited fields, or use enough decimals.
- **G5: Saving from the console while an ROI is being drawn stores no ROI and marks it saved**
  (`main_window.py:1222-1239,1636`; `gui/repro_roi_definition_save.py`). **Fix:** keep the
  in-progress polygon out of `state.roi`, or cancel the definition in
  `set_scripts_running(True)`.
- **G6: Clear ROI and Detect delete hand-placed seeds without asking, with no undo**
  (`main_window.py:388-390,1701-1709,1774-1783`; `gui/repro_clear_roi_seeds.py`). **Fix:** ask
  when seeds exist (see question 9).
- **G7: Errors in GUI slots are invisible under `pythonw.exe`, the launcher's interpreter.**
  - **Bug:** `app/main.py` installs no `sys.excepthook`, so these errors go nowhere.
  - **Effect:** A failed `rebuild()` leaves the Point Manager permanently dead.
  - **Evidence:** `gui/repro_silent_errors.py`.
  - **Fix:** a `sys.excepthook` that shows a message box and writes a log file. In
    `_open_point_manager`, call `rebuild()` before storing the dialog.
- **G8: The main canvas draws the image half a pixel off.**
  - **Bug:** pixel *i* covers [i, i+1), while OpenCV's pixel centres are integers (AUDIT m2;
    `canvas_view.py:365`).
  - **Effect:** overlays are drawn, and clicked seeds and ROI corners recorded, 0.5 px off.
  - **Fix:** `drawImage(QPointF(-0.5, -0.5), …)`, as `pair_alignment.py` already does.
- **G9: The status bar shows a 1-based "Frame".** Everything else is 0-based, which invites
  off-by-one range entries (`main_window.py:2212-2216`).

**Core**

- **C-M1: Corner detection seeds points up to 1 px outside the ROI polygon.**
  - **Bug:** `ROI.mask` truncates float corners, and `detect_corners` never filters with
    `contains()`.
  - **Effect:** "drop points that left the ROI" then removes points that never moved: 5 of 440
    in `core/roi_mask_checks.py`.
  - **Fix:** `features[roi.contains_many(features)]` in `detect_corners`.
- **C-M2: A settings file that fails to parse is silently erased on the next save.**
  - **Bug:** `load_settings` returns `{}` on any error, and `update_section` writes only one
    section back. A UTF-8 BOM also makes the file unreadable (`core/settings_checks.py`).
  - **Fix:** read with `utf-8-sig`, and rename an unparsable file aside before writing.
- **C-M3: For aligned image pairs the strain map and `export_strain` report residual strain
  only.** The alignment's scale and shear are not included, unlike the Affine Zone tool, and the
  `.npz` does not say so (question 7).
- **C-M4: `compute_metrics` is very slow on dense grids.** Its `left_roi` check makes one Python
  `pointPolygonTest` per point and frame: 20,000 points × 100 frames take 5.6 s with an ROI
  (`core/cleanup_checks.py`). **Fix:** a vectorized point-in-polygon test.
- **C-M5: No limit on the strain window.** Memory grows with radius²: about 1 GB at radius 200,
  and about 25 GB extrapolated at 1000 (`core/strain_scale.py`). The canvas only catches
  `ValueError`. **Fix:** cap the radius or the points per window, and catch `MemoryError`.

**Plugin SDK and plugins**

- **P3: The zip-install path guard can be escaped on Windows.**
  - **Bug:** it rejects drive letters only at the start of a member path. `evil/Y:/x.py`
    resolves to `Y:x.py`, and NTFS stream names (`a.txt:stream`) are accepted
    (`packages.py:111-128`; `plugins/p_zip_drive.py`).
  - **Fix:** reject any component containing `:`, and check `resolve().is_relative_to(scratch)`.
- **P4: A failing install rollback can hide plugins.** `_roll_back` stops at the first `OSError`,
  leaving earlier versions hidden as `.<id>.previous-*` folders that discovery ignores
  (`packages.py:240-251`; `plugins/p_rollback.py`). **Fix:** try each step on its own and
  report leftovers.
- **P5: Affine-zone RANSAC with at most 6 points does a plain least-squares fit.** That fit is
  pulled by the outlier and can drop good points (`affine.py:109-117`;
  `plugins/p_ransac_zone.py`). **Fix:** use minimal 3-point samples or refuse; correct the
  docstring.
- **P6: Moving the reference frame deletes all affine zones.**
  - **Bug:** `_confirm_range_change` does not list them (`affine_zones/engine.py:476-484`;
    static), so there is no question and no undo.
  - **Fix:** a "what would be lost" engine hook, or keep the zones (question 10).
- **M6 (MTS): A read-only experiment folder blocks the reference step.**
  - **Bug:** The load tolerates write failures, but `_apply_reference` raises and invalidates the
    reference (`engine.py:521-525`; `mts/probe_unwritable_folder.py`).
  - **Fix:** warn and keep the in-memory reference.
- **M7 (MTS): Parser warnings are never shown.**
  - **Bug:** Assumed units, positional fallback and averaged duplicates go only into the
    manifest.
  - **Effect:** A blank line before the units row makes `ms`/`kN` count as a skipped row, so s/mm/N
    are assumed: a silent 1000× time error (`mts/probe_parsers.py` case 2). Narrow trigger.
  - **Fix:** skip blank lines when locating the units row, and report warnings through
    `ctx.warn`.
- **M8 (MTS): With two `Weg` or `Kraft` columns per axis, the last one silently wins.** A setpoint
  column then replaces the measured one (`parsers.py:187-195`; case 1). **Fix:** prefer exact
  names; fail or warn on ambiguity (question 12).
- **M9 (MTS): The image time column is the first header containing "ms".** An "Exposure [ms]"
  column therefore wins, and constant timestamps are accepted (`parsers.py:88,113`; case 5).
  **Fix:** match `Time [ms]` exactly and require increasing times.
- **M10 (MTS): The image-log fallback always starts at row 3.** An unrecognized short header drops
  the first frames without recording them (`parsers.py:91-93`; case 3). **Fix:** detect data
  rows by image extension plus a numeric time.
- **M11 (MTS): A failed `trackers.npz` write is easy to miss.** It shows only a passing status
  message. Plots then work but export says "Track in the core…"
  (`engine.py:797-805`; `mts/probe_misc.py` case 3). **Fix:** `ctx.warn` with the reason.
- **AUDIT M2 (MTS), still present:** exported coordinates (points valid on every frame) and the
  strains (per-frame subsets) come from different point sets.

### Low

**Session and scripting**

- `remove_seeds([])` still discards the result.
- `set_seeds` checks bounds in float64 before casting to float32, so x = w − 1e-8 becomes w.
- `entry.stem` is not reset when an analysis's content is replaced.
- A listener error raised after a command replaces its return value: "Save failed" after a
  successful save.
- `--run` and `--check-plugin` are matched anywhere in argv.
- `coalesce=True` collapses destructive MTS crop/offset edits in macros.
- CLAUDE.md claims `set_frame_range` coalesces; it does not.
- `recover_analyses` copies with `shutil.copyfile` and is not atomic.
- `run_script` rejects UTF-8-BOM and coding-cookie scripts, because it decodes text rather than
  compiling bytes.
- The executor's LINE hook pumps Qt and raises Stop in non-main threads.
- `run_script(namespace=)` leaves `__file__` behind.

**GUI**

- `canvas.refresh()` re-decodes the frame inside before-listeners.
- `_on_current_changed` reverts the frame without notifying the engines.
- The Tracker dialog drops edits made on other algorithms' pages.
- The pair dialog re-sends rounded offsets.
- `confirm_quit` stops recording even when the quit is cancelled.
- `_save_all` returns silently while busy.
- Two simultaneous instances can both offer the same recovery data.
- The Point Manager shows "r/N" rather than point ids.
- `imageClicked` is dead code.

**Core**

- `natural_sort_key` raises on names like `a1²2.png`; use `isdecimal()`.
- The out-of-image test mixes pixel conventions (`cleanup.py:127`).
- Strain called without `valid` treats frozen lost points as valid.
- The strain conditioning limit (1e-4) lets thin windows amplify noise unflagged.
- Fitted F near the edge of the point cloud is the window-centroid value (undocumented).
- The strain colour scale samples the zero-strain reference frame.
- `export_strain` and `save_trackers` add the suffix case-sensitively, so `X.NPZ` becomes
  `X.NPZ.npz`.
- `auto_radius` raises when most points are duplicates.
- `fit_affine` with no more points than the sample size never refits on its inliers.
- Two `principal_stretches` implementations exist; `overlay_render._ramp` and `_diverging`
  duplicate each other; `image_pair.overlap_rect` is unused.
- The CSV export labels columns `p1…pN` by position among kept points, not by result point id;
  the bundle `.npz` has the ids.

**Plugins**

- `conformance.py` misses `from app.plugins import api`, which loads Qt, and duplicates
  `validate_plugin_class`.
- The SDK template's `restore_project_state` lacks an `isinstance(state, dict)` check.
- `gauge.py:168-171` swallows exceptions.
- `zero_pressure` accepts any truthy value, so `"False"` means zeroed.
- Pressure provenance embeds per-frame identity matrices, making the first CSV cell huge.
- Zone CSV directions are written as `nan` with 6-decimal λ.
- `fit_zone_affine` defaults to `sample_size=3`, while the engine and dialog use 6.
- Replacing a plugin deletes the old version with `rmtree`, while Remove uses the trash.
- `loader.py` re-points a foreign `plugins` package's `__path__`.
- The zones and gauge sub-windows connect signals directly instead of through `ctx.subscribe`.

**MTS**

- `export-<id>/` folders survive invalidation, while the README says the project cannot hold
  stale data.
- `MN` is parsed as `mN`.
- Frame 0 cannot be typed into the reference box directly.
- The offset box is limited to ±60 s and 1 decimal, so script-set offsets display wrongly.
- Measures write clamped displacement outside sensor coverage.
- `time_s` is written with 6 significant digits.
- A damaged manifest leads `detect_reference` into a `TypeError`.
- A `_restore_trackers` failure is reported only in the status bar.
- `_resolve_inputs` silently takes the first `*.dat` or `*.log`.
- `splitlines()` also splits on `\x85` and `\x1c`–`\x1e`.
- Material widgets re-issue every material command from rounded displays.
- The manifest is written twice per material change.
- `aligned_data.csv` always subtracts the reference force, whatever the force basis (AUDIT m6).
- The last frame is the image nearest the crop end, which can lie past it (R17).

## 5. Recommended next steps

1. Decide the open questions in section 3, especially 1 (MTS prompts), 2 (pressure time zone) and
   6 (bit depth), which determine follow-up code changes.
2. Fix the Medium items that can silently degrade results or lose work, in this order:
   - G7 (`sys.excepthook` for the pythonw launcher);
   - C-M1 (ROI seeds);
   - M7/M8/M9 (MTS parser ambiguity and warnings);
   - C-M2 (settings erasure);
   - S5 (one plugin blocking saves);
   - P4 (install rollback);
   - G3 (busy guards);
   - G4 (dialog rounding).
3. Add `review/e2e_invariants.py`, or an equivalent test module, to `scripts/check.py`. It runs
   in about 25 s and is the only check that ties the exports, project round trip, worker
   determinism and strain accuracy together.
4. Address H-2 (bit depth) together with a fingerprint migration for existing projects.
5. When a plugin feature touches persistence, test the two-copies cases (folder project against
   `.ecmproj`, and two open analyses) that CR-2 and CR-9 covered. Both bugs lived where one piece
   of state had two homes.
