# ECM Tracker: architecture and invariants

Written for the November 2026 review (`review-fixes` branch). On Windows and default macOS file
systems `REVIEW/` and the existing `review/` folder are the same directory. The older review
notes in that folder (`CODE_REVIEW.md`, `FIX_PLAN.md`, `IMPLEMENTATION.md`,
`CODEX_HANDOFF_9_13.md`) describe earlier rounds.

## What the program is for

ECM Tracker is a PySide6 desktop tool (it also runs headless) for measuring how a specimen
deforms in a sequence of microscope or camera images. The user loads an image folder, picks a
reference frame and a last frame, draws an ROI, and seeds points (Shi-Tomasi corners or a regular
grid). The points are tracked forward and backward through the range. Low-quality tracks are
filtered out, without destroying data and with undo, and the surviving coordinates are exported
(`.npy` + `.bundle.npz`, `.csv`), along with full-field strain (`.npz`). Bundled plugins turn the
tracks into mechanics:

- **MTS Uniaxial**: synchronises with an MTS load-frame sensor stream and exports stress and
  stretch.
- **Affine Zones**: per-zone affine deformation.
- **Pressure–Strain**: principal strain against a pressure log.

The numbers feed real experiments, so silently wrong coordinates, misaligned frames and lost
analyses are the failure modes that matter.

## Stack, entry points, how to run

- Python 3.12 (uv-managed, `.python-version`), dependencies in `pyproject.toml` / `uv.lock`:
  PySide6, opencv-python, numpy<2, scipy, matplotlib. No frozen build; it always runs from source.
- `uv sync`, then:
  - `uv run tracker` (`app.main:main`) starts the GUI: `QApplication` → `theme.apply_theme` →
    splash → `MainWindow` → `offer_recovery()`.
  - `uv run tracker --run script.py` runs a script headless. It is handled before PySide6 is
    imported, through `app.scripting.cli` → `runner.run_script`, with `session`/`app`/`np`
    predefined.
  - `uv run tracker --script script.py` starts the GUI and runs the script in it.
  - `uv run tracker --check-plugin DIR` runs plugin conformance (`app.plugins.conformance`).
  - `import ecm_tracker` is the library façade over `app.scripting`.
  - On Windows, `Start ECM Tracker.bat` starts the folder's own `.venv`.
- Tests: `uv run python scripts/check.py` runs every `tests/test_*.py` as its own process with
  `QT_QPA_PLATFORM=offscreen` and a temporary `TRACKER_CONFIG_DIR`. It then runs
  `--check-plugin` on every plugin and the SDK example's unit tests, and parses all sources. A
  single module runs with `uv run python -m tests.test_pipeline`. The baseline on this branch
  passes in about 90 s.

## Layers (dependency direction `gui → plugins(api) → plugins(base, loader) → scripting → models → core`)

| Layer | Qt? | Responsibility |
|---|---|---|
| `app/core/` | no | Pure logic. `image_sequence` (discovery, decode → BGR uint8, LRU, fingerprint, on-disk signatures), `roi`, `feature_detection`, `tracking` + `trackers/` (registry; `lk`, `lk_affine`, `dic`, shared `icgn`), `track_workers` (worker processes), `cleanup`, `quality`, `strain`, `affine`, `kinematics`, `image_pair`, `pair_transform`, `export`, `tracker_io` (`.npz` snapshot), `project_io` (`.ecmproj`), `folder_scan`, `settings`, `atomic_io`, `result` (`TrackerResult`). |
| `app/models/` | no | `ProjectState`: mutable per-analysis state (sequence, indices, ROI, parameters, seeds, result, active mask, undo stack, revisions). `tracker_result` re-exports `TrackerResult`. |
| `app/scripting/` | no | `Session`: the only mutation path (commands, events, recorder, strict validation, projects, workspace of analyses, recovery). Also `PluginRegistry` (plugin engines), `recorder`, `runner`/`cli`, `executor` (GUI-thread script execution). |
| `app/plugins/` | split | SDK. `base`/`loader`/`packages`/`testing` are Qt-free (`PluginEngine`, `EngineContext`, `@command`). `api`/`manager`/`manager_dialog` are Qt (`PluginContext`, Plugin Manager). |
| `plugins/` | split | Bundled plugins (`mts_uniaxial`, `affine_zones`, `pressure_strain`, `_sdk/example`). Each keeps a Qt-free `engine.py` and a Qt window. |
| `app/gui/` | yes | `MainWindow` (wires the toolbar, menus and dialogs to Session commands), `canvas_view`, `timeline`, `cleanup_dialog`, `dialogs`, `autosave`, `analyses_panel`, `folders_dialog`, `pair_alignment`, `point_manager`, the scripting console and editor (`gui/scripting/`). |

## Data flow, input to output

1. **Load.** `discover()` sorts the supported images in a folder naturally (hidden files are
   skipped), giving an `ImageSequence`. `Session.validate_sequence` → `validate_all()` decodes
   every frame and normalizes it:
   - uint16 → `//257`
   - float [0,1] → ×255
   - 1- or 4-channel → BGR

   It also enforces one frame shape, hashes the ordered normalized pixels into a SHA-256
   **fingerprint**, and records each file's `(size, mtime_ns)` signature. Only a fully
   validated sequence is installed (`ProjectState.load_sequence`), and the range starts as
   `[0, n-1]`.
2. **Range and ROI.** `set_frame_range(reference, last)` and `set_roi*`. Changing the range or
   ROI discards the result, and moving the reference also clears the ROI and seeds.
3. **Seeds.** Shi-Tomasi corners (`cv2.goodFeaturesToTrack` with the ROI mask on the reference
   frame) or a regular grid inside the ROI, stored as `ProjectState.features` (P×2 float32,
   image coordinates).
4. **Track.** `Session.track` → `core.tracking.track(sequence, ref, last, seeds, params,
   method, workers)`:
   - **Forward.** The algorithm's `step` runs frame to frame, reference → last. Validity is
     cumulative: a lost point stays lost and is frozen at its last valid coordinate.
   - **Backward.** Seeded from the forward last-frame positions (only forward-valid points
     start), it runs last → reference. Its arrays are reversed into cut order.
   - **FB error.** The per-point mean and max of `|fw − bw|` over the frames valid in both
     passes, excluding the last frame (the seed). The value is +inf if there is no such frame.
   - **Parallel algorithms** (`lk_affine`, `dic`) are tracked in fixed 128-point chunks. The
     chunks may go to `python -m app.core.track_workers` processes, and the result does not
     depend on the worker count.
   - **Result.** An immutable `TrackerResult` whose arrays are cut-indexed (row 0 = reference).
   - **Stale-result guard.** The result is installed only if `state.revision` did not change
     while tracking ran.
5. **Quality and cleanup.** `cleanup.compute_metrics` derives per-point metrics: fail counts,
   max/mean step error, FB mean/max, max step, left image/ROI, and min eigenvalue.
   `build_mask(Thresholds)` gives a keep mask, and `Session.apply_keep_mask` ANDs it into
   `active_mask` and pushes an undo snapshot. The result itself is never changed.
6. **Outputs.**
   - `export_npy`: `coords.npy` (frames × kept × 2), `coords.bundle.npz` (coords, point_ids,
     frame_indices) and `sequence.txt` (`ref last`).
   - `export_csv`: one row per frame, x/y per kept point.
   - Both write only *exportable* points: active **and** valid on every frame.
   - `export_strain`: `.npz` with F, Green-Lagrange strains and principal strains for the
     active points, NaN where undefined.
7. **Persistence.**
   - `.ecmproj` (zip): `project.json` (sequence paths relative + absolute, fingerprint, frames,
     ROI, parameters, plugin states, summary) and `trackers.npz` (`tracker_io` v3 snapshot:
     seeds, ROI, range, result arrays, active mask, parameter sets, fingerprint).
   - Standalone `.npz` tracker files.
   - `settings.json` in the config directory (`TRACKER_CONFIG_DIR` / XDG / `~/.config/feature_tracker`).
   - A recovery folder (`<config>/recovery/<uuid>/`) for parked analyses and crash recovery.
   - All of these go through `atomic_io.atomic_open`: temp file + fsync + `os.replace`.
8. **Workspace.** Several analyses can be open. The active one lives in `ProjectState`. The
   others are *listed* (nothing decoded) or *parked* (in memory, plus their data in their own
   project or a scratch `.ecmproj` in the storage folder). `switch_analysis` prepares the target
   first, then parks and installs within one change block.
9. **Plugins.** Engines (`session.plugin(id)`) hold workflow state and expose `@command`s,
   which are recorded. Their `project_state()` is stored in the manifest and restored on
   open/switch/recovery. Plugins read tracks through the `EngineContext` façade. Its indices
   are global, while `coords()` is cut-indexed.

## Invariants the results depend on

1. **Frame range.** `0 <= reference_index <= last_index < total_images` at all times, including
   inside tracker and project files.
2. **Cut alignment.** Every `TrackerResult` per-frame array has `n_frames == last − reference
   + 1` and row `t` is global frame `reference + t`. An installed result always has
   `result.reference_index == state.reference_index` and `result.last_index ==
   state.last_index`, because any range change discards the result. Exports and plugins map
   row → global frame with this offset only.
3. **Point alignment.** Column `j` is the same physical point in every result array, in the
   active mask, in the metrics, and in `point_ids` of every export. `coords_fw[0] == seeds`
   exactly.
4. **Cumulative validity.**
   - `status_fw` is non-increasing in cut order.
   - `status_bw` is non-decreasing in cut order (cumulative from the last frame backwards), and
     `status_bw[-1] <= status_fw[-1]`.
   - A dead point's coordinate equals its last valid coordinate.
   - `coords_bw[-1] == coords_fw[-1]`.
   - All coordinates are finite, statuses are 0/1, and errors are non-negative and never NaN.
5. **FB error.** The mean and max are taken over frames valid in both passes, excluding the last
   frame. The value is +inf when no such frame exists, and 0 for a one-frame result. Summaries
   loaded from files are re-derived, not trusted.
6. **Immutability.** `TrackerResult` and its arrays are read-only and owned. Cleanup only changes
   `active_mask` (shape `(P,)`), which only shrinks via `apply_keep_mask`. Undo restores the
   exact previous snapshot, and a new result resets the mask to all-true and clears undo.
7. **Exports.**
   - Coordinate exports contain exactly the active points that are valid on every frame of the
     range, with rows `reference..last` and `point_ids` naming result columns.
   - Strain exports keep partly lost points with NaN strains.
   - Strain uses only active points as neighbours.
8. **Determinism.** The tracking result does not depend on the worker count or the chunk
   distribution, and a recorded macro replays to bit-identical exports.
9. **Content identity.** A project or tracker file is applied only to a sequence with the same
   frame count and the same ordered normalized-content fingerprint. A frame whose file changed
   on disk after validation is refused, not silently re-read.
10. **Atomic persistence.** A write never replaces a good file with a partial or invalid one: the
    data is validated before writing and goes through temp + fsync + replace.
11. **Unsaved work.** Every scientific change advances `revision` or `settings_revision`.
    `has_unsaved_changes` compares them with the saved revisions. No close, switch, load or
    quit path discards unsaved work without asking, and crash recovery keeps scratch copies.
12. **No stale installs.** A long operation (tracking, loading, switching) never installs output
    computed from inputs that changed while it ran.
13. **Attribution in the workspace.** An analysis's data, project path, scratch copy and plugin
    states stay attached to that analysis (its folder or project) across park, switch, save-all,
    close and recovery.
14. **Qt-free core.** `app/core`, `app/models` and `app/scripting` (and plugin engines) import no
    PySide6, so the whole pipeline runs and is tested headlessly.

## Data in the repository

- `mts_assets/` holds what appears to be a real MTS experiment from 2016: 12 BMP frames,
  `VDCCam.log` and `sensor/specimen.dat`. `tests/test_mts_uniaxial.py` parses it read-only. This
  review left it alone and used only synthetic data.
- `examples/pressure.csv` is an example pressure log for the Pressure–Strain plugin.
