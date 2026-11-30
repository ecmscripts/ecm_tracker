# ECM Tracker plugin contract — API 2

This document, the template in [_sdk/example](_sdk/example/__init__.py), and the
[API reference](plugin-api.html) are sufficient to write a plugin. Do not read or import
host GUI/model/core internals. This is a trusted Python extension API, not a sandbox.

API 2 adds the **engine**: every plugin action is a scriptable, recordable command. API 1
plugins (no engine) still load unchanged, but their actions cannot be scripted or recorded —
write new plugins against API 2.

## Start here

1. Copy the template folder into **Plugins → Open Plugins Folder**, rename it using
   letters/digits/underscores (the folder name is the plugin id, as in `session.plugin("id")`),
   and choose **Reload Plugins**.
2. `engine.py` — the plugin's state and actions, **Qt-free**: subclass `PluginEngine`, make
   every action an `@command` (see "The engine" below).
3. `window.py` — the PySide6 view: it calls engine commands and redraws on engine events and
   host signals. It never changes plugin state itself.
4. `__init__.py` — `API_VERSION = 2`, a nonempty string `NAME`, string `DESCRIPTION`, integer
   `ORDER` (default 100), `ENGINE = YourEngine`, and `launch()`, which imports the window
   **inside** the method and returns it (or None for an action without a window). Expose
   `PLUGIN = YourClass`. A malformed plugin is disabled independently.
5. Read tracked data with `ctx.tracks()`; use its validity mask in EVERY displacement/strain
   calculation.
6. Test headless (`app.plugins.testing`): the pure calculation, the engine's commands, and that
   a recorded macro replays to the same result. Then run the host check (`--check-plugin`).

All plugins live in one folder, `plugins/` next to the application; plugins included with the
app and ones you add are treated the same. **Plugins → Manage Plugins…** lists every plugin:
check or uncheck it to enable or disable it (disabled plugins are not imported and get no
side-pane button; new plugins start enabled), install one from a `.zip`, or remove one.
A distributable plugin is a zip of its folder (`my_plugin/__init__.py` inside the archive).
Updating the app replaces the included plugins' files, so to customize one, copy it under a
new folder name instead of editing it in place.

## The engine: scripting, macros, headless runs

The host has ONE kernel, the scripting `Session`. Every GUI action, console line, script and
headless run (`tracker --run script.py`) goes through it, and the macro recorder writes every
top-level command as Python. A plugin joins this by putting its state and actions into an
engine. A session creates the engine on first use and keeps it, so the plugin window, the
console, scripts and macros all drive **the same object**:

```python
mts = session.plugin("mts_uniaxial")      # the engine (created on first use)
mts.set_crop(120, 4800)                    # recorded: session.plugin('mts_uniaxial').set_crop(120, 4800)
session.plugins.ids()                      # the scriptable plugins
```

Rules (the `--check-plugin` command verifies the mechanical ones):

1. **Qt-free.** `engine.py` and everything `__init__.py` imports at module level must not
   import PySide6 (or `PluginContext`/`CanvasInteraction`/`PluginSignals`). Import the window
   lazily in `launch()`. The engine then also runs in headless scripts and batch jobs.
2. **All workflow state lives in the engine** — files loaded, parameters that define results,
   zones, steps reached. The window holds only view state (scroll positions, open plots, an
   unsaved text field, a live preview). One engine exists per session; it outlives the window
   and is discarded only when the plugin's code unloads (reload/disable/remove) or the session
   ends.
3. **Every action that changes state or writes files is an `@command`** on the engine, and
   the window calls it. Never mutate engine state from the window — then the click is not
   scriptable and not recorded.
4. **Arguments are plain data and fully determine the result**: numbers, strings, paths,
   booleans, None, lists/tuples/dicts of those, numeric arrays. Never read the current frame,
   a widget, or saved preferences inside a command: the window passes them explicitly
   (`export_csv(path, strain_mode=self.mode())`). A macro must replay identically on another
   machine. Round mouse-picked coordinates (e.g. `round(x, 2)`) *before* the command, so the
   macro holds exactly the applied values. Use defaults equal to the built-in behaviour —
   keyword arguments equal to their default are omitted from the recording.
5. **A command either succeeds or raises** (`SessionError` for "cannot do that now",
   `ValueError`/`IndexError` for bad arguments, `OSError` for files) and is recorded only on
   success. Validate before changing anything — with the SDK's shared validators, so every
   plugin accepts the same values: `require_int(value, name)` / `require_float(value, name)`
   from `app.plugins`, and `ransac_parameters(...)` from `app.plugins.analysis` for RANSAC
   arguments. For a problem that did not stop the command
   (e.g. a project file could not be written although the data is loaded) call
   `self.ctx.warn(message)`; for information `self.ctx.status(message)`. The window catches
   the exceptions and shows them; scripts see them.
6. **Change host state only through `self.ctx.session`** — the strict scripting API
   (`set_frame_range`, `load_sequence`, `save_trackers`, …; see `help(session)`) — or
   `self.ctx.apply_keep_mask(keep)`. Session commands a command runs are part of it: they are
   not recorded separately and every notification is delivered once, when the outermost
   command returns.
7. **Reads are plain methods/properties** (never recorded): `zones`, `kinematics()`,
   `summary()`. Give every engine a class docstring with a short usage example and every
   command a docstring — they become the generated API reference
   (*Script Editor → Help → Session API Reference*).
8. **Events.** Wrap state changes in `with self._change(KIND):` (or `self._notify(KIND)` for
   derived data) with your own string kinds; the window subscribes with
   `ctx.subscribe(engine, callback)` and receives the `frozenset` of kinds once per outermost
   command, whoever called it (window, console, script).
9. **Host changes.** Override `on_session_changed(kinds)` (kinds: `Change.SEQUENCE`,
   `RANGE`, `FRAME`, `ROI`, `SEEDS`, `RESULT`, `MASK`, `PARAMS`, `DISPLAY`, `PAIR`, `PROJECT`,
   `WORKSPACE`, `NORMALIZATION`). Switching to another open analysis (the app can hold several experiments) arrives
   as `SEQUENCE`, like loading new images: reset what belonged to the old images. It
   receives only the changes made by **others** (the user, a script, another plugin); do the
   follow-up of your own session changes inside the command that made them. It runs before the
   GUI refreshes and before windows hear about the change. Changes you make there are
   consequences, not recorded. An exception is reported, never propagated — a broken plugin
   cannot break a core command.
10. **Cosmetic or view-only actions** that should never reach a macro (a color, a display
    toggle) are `@command(record=False)` or plain window code. `@command(coalesce=True)` lets
    consecutive calls of a *full-state* setter (all of the concept's values as arguments, e.g.
    `set_crop(start, end)`) collapse into the last one — never use it on partial updates.
11. **Projects.** State that belongs to the analysis is saved with its project (`.ecmproj`, and
    the copies that keep the workspace's inactive analyses and unsaved work): return it from
    `project_state()` as a JSON object with a format version (`None` = nothing to save), and take
    it back in `restore_project_state(state)`. The session calls the latter after your
    `SEQUENCE` reset when a project or an analysis with state for your plugin is opened (the
    session's range, ROI, seeds and result are already the project's), or when your engine is
    created while one is active. Validate there and raise to refuse (the user is warned; the
    state stays in the project); never change the session there. A change of `project_state()`
    after one of your commands gives the analysis unsaved changes, so keep exports and view
    state out of it. Store file paths also relative to `self.ctx.source_dir` (projects move) and
    re-check files you re-read (fingerprints). State of a plugin that is not loaded is kept in
    the project as it is.

Opening an engine plugin's window is a view action and is not recorded; a plugin without an
engine is recorded as the GUI-only `app.launch_plugin("id")`.

Before a window action runs a command that **replaces the images** (`ctx.session.load_sequence`
inside an engine command), the window calls `if not self.ctx.confirm_unsaved(): return`, so the
user can save the active analysis's unsaved seed points and tracking first. (Those commands
replace the active analysis's images; File → Open adds a new analysis and asks nothing.) Engines
never ask (scripts and macros run unattended).

## Data: one coherent snapshot

`ctx.tracks(active_only=True) -> TrackingSnapshot | None`. None means no result.
The snapshot is detached, read-only by contract, and remains a description of the OLD
state after an event. Request a new snapshot after scientific state changes.

| Field | Meaning |
|---|---|
| revision | Monotonic host scientific-state version; use for stale-result checks and caches |
| frame_indices (N,) | Global image indices; first is reference_index |
| point_ids (A,) | Original zero-based point columns, stable within this result |
| coords (N,A,2) | Image pixels, (x,y), x right / y down; origin upper left |
| valid (N,A) | True = measured/trusted; False = lost track with frozen coordinates. Check it per frame: with "recover lost points" a point can be invalid on some frames and valid again later |
| quality (N,A) | Forward per-step quality of the tracking algorithm; ignore the seed row and invalid entries |
| tracking_method | Id of the producing tracking algorithm (`"lk"` = pyramidal Lucas-Kanade) |
| tracking_params | Read-only producing algorithm parameters (legacy results may have none) |
| error_kind | photometric (lower better), min_eigenvalue (higher better), or unknown |
| reference_index / last_index | Inclusive GLOBAL bounds |

N is tracked frames, A is active points, P is all original points. Arrays are mutually
aligned. An all-filtered result has A=0, not None. Inactive points are omitted, but failed
tracks are retained with valid=False. Point IDs are NOT stable across a new tracking run.
Never infer validity from finite coordinates or a zero displacement.

`ctx.frame_tracks(global_index)` returns `(point_ids, xy, valid)` for one frame, or
None outside the tracking result. Snapshots are cached; repeated paint calls do not copy
the whole trajectory. Frame indices must be integers. Image helpers accept global indices:
`frame_bgr` is read-only uint8 H×W×3 BGR; `frame_rgb` and `frame_gray` are owned copies.
They return what the tracker and the canvas show: the user may have set an intensity
normalization (Normalize in the toolbar), which evens out lighting changes between frames
without changing the images. Pass `raw=True` for the original image, e.g. when you measure
absolute gray values. `Change.NORMALIZATION` reports that it was set, changed or removed
(tracked coordinates are unaffected; redraw images you show).
`image_size()` returns (height,width), or None. No sequence raises RuntimeError; an
out-of-range image raises IndexError.

These readers exist on both contexts: the engine's `EngineContext` (Qt-free, `engine.ctx`)
and the window's `PluginContext` (a superset that adds the GUI). Cache derived data keyed on
`ctx.revision` (plus your own state), not on events, so it is always consistent.

For an aligned image pair, these image helpers return the shared overlap crops and tracking
coordinates use that same cropped origin. Displacement excludes the manual alignment shift.
`frame_paths` still identifies the original source files (which may have different dimensions);
always use the image helpers for pixels that match tracking coordinates. The saved `.ecmpair.json`
setup records the source references, shift, crop origin, and sequence identity.

Legacy adapters remain supported: `coords()`, `track_status()`, `point_indices()`,
`active_mask`, `frame_count`, `point_count`, `n_active`, `current_cut`,
`global_to_cut`, `cut_to_global`. Conversions are arithmetic, NOT bounds validation.
`metrics()` contains ALL P points (not A), with read-only arrays; use point_ids to select.

`ctx.strain(radius=None, active_only=True) -> StrainField | None` is the host's full-field strain
(`app/core/strain.py`): a local deformation gradient `F` fitted at every point and frame to the
points within `radius` px in the reference frame (None: 2.5 x the typical spacing). `field.F` is
`(frames, points, 2, 2)`; `exx`/`eyy`/`exy` (Green-Lagrange), `e1`/`e2` (principal stretch - 1),
`lambda1`/`lambda2`, `max_shear`, `area_change`, `rotation_deg` are `(frames, points)`, aligned
with `ctx.tracks(active_only)` and NaN where a point is not validly tracked or has fewer than 6
valid points in its window. Use it instead of fitting your own per-point gradients.
`roi` is a detached copy; changing it does not change the host.
`roi_corners`, `roi_contains`, and `roi_mask` are the usual ROI read interface.

## Mutation and events

All engine and window code runs on the Qt main thread (or the script's thread headless). A
worker may compute from a detached snapshot; deliver its answer back and reject a changed
revision.

`ctx.apply_keep_mask(keep, revision=snapshot.revision)` accepts a one-dimensional mask
of length A or P. It can only remove currently active points, is undoable, returns how many
points it removed, and raises ValueError for wrong shape/length or a stale revision.

Engines change everything else through `ctx.session` (strict: out-of-range values raise):

| Session command | Effect | Change kinds |
|---|---|---|
| load_sequence(paths, source_dir) | Validates first; replaces the session (order kept verbatim) | SEQUENCE |
| set_frame_range(ref, last) | Inclusive global bounds; changed bounds discard tracking; a moved reference clears ROI/seeds | RANGE (+RESULT, ROI, SEEDS) |
| set_current_frame(i) | Display navigation only; never recorded; no revision change | FRAME |
| save_trackers(path) / load_trackers(path) | Atomic NPZ; load validates before installing | — / RANGE, SEEDS, ROI, RESULT, MASK, FRAME, PARAMS |
| apply_keep_mask / cleanup / undo_cleanup | Active-set changes | MASK |
| track / clear_tracking | Result installed or discarded (resets the mask) | RESULT |
| set_normalization(region, method, ...) / clear_normalization | Intensity normalization of the frames (settings only); keeps the result | NORMALIZATION |

The window's `PluginContext` keeps the API-1 adapters `load_sequence` (error box, returns
bool), `set_frame_range`/`set_reference_frame`/`set_last_frame`/`set_current_frame` (clamped),
`save_trackers`/`load_trackers`. Windows of API-2 plugins call engine commands instead.

The window also sees every host change as a Qt signal (`ctx.signals`):
sequence_changed, range_changed, seeds_changed, roi_changed, result_changed, mask_changed,
frame_changed(int). They fire after the engines reacted, whoever made the change. Events are
invalidation notifications, not a transaction log: re-read state in the callback and tolerate
repeated events. Do not mutate the session recursively inside those callbacks. Tracking
initiated before a scientific-state change cannot install its stale result.

`save_trackers(path)` writes a complete atomic NPZ. `load_trackers(path)` requires a loaded
matching image sequence. Current files carry ordered image-content fingerprints and producing
LK metadata. Legacy v1 files have count-only identity; legacy quality is explicitly unknown.
Failures raise ValueError/OSError and do not partially install the candidate.

## Drawing and ownership

`add_overlay(fn)` calls `fn(painter, ctx)` in widget/screen pixels; map image positions with
`image_to_screen(x,y)`. Do not hold a painter after the callback. A failing painter is removed.
`remove_overlay(fn)` is idempotent. `request_redraw()` requests a repaint.

Subclass `CanvasInteraction` for on_press/on_move/on_release/on_cancel, receiving image-space
QPointF values. `begin_canvas_interaction(handler)` replaces the current capture and cancels
conflicting tools. `end_canvas_interaction()` releases only YOUR capture. Cancellation must
discard unfinished geometry. Sequence/range replacement cancels unfinished interactions.
When the drawing is complete, hand the geometry to an engine command.

The manager owns the plugin context and returned window. Visible relaunch focuses it;
relaunch after an ordinary close calls launch() again on the same instance (return your
cached window to keep its state; a different returned window replaces and deletes the
closed one). Deleted-window relaunch releases the old instance and creates a fresh one — the
engine is unaffected by any of this. Reload, disable, reinstall, remove and shutdown call
on_unload, disconnect managed subscriptions, remove overlays, release owned capture, schedule
window deletion—even if plugin cleanup raises—and discard the engine (`on_unload` of the
engine runs too). While a script runs, plugin windows are disabled like the main window.
Use `ctx.subscribe(source, callback)` (a Qt signal or your engine) for lifecycle-managed
callbacks; direct `ctx.signals.x.connect(...)` remains a legacy API but requires manual
disconnection. on_unload must stop/join your own workers and timers; host disposal is not
thread cancellation.

`ctx.window` is supported ONLY as a Qt parent. `ctx.canvas` and `ctx.result` are legacy
advanced escape hatches, not a stable implementation API. Names starting with _ are private.
New plugins must not use them. These adapters remain in API 2; removing them requires a major
API revision. Do not use them to change scientific state.

## Math helpers and conventions

### Image-pair alignment

`ctx.frame_bgr(i)` and tracked coordinates use the cropped, aligned image system. Original
`ctx.frame_paths` remain source references, not interchangeable pixel arrays. Pair setups save
all alignment parameters and editor presets; translation-only v1 setups remain supported.

`ctx.alignment_affine(global_index)` returns a detached, read-only 2x2 **restoration** matrix C.
It is identity for ordinary sequences, the original pair reference, and rigid-only alignment.
If the destination-to-reference linear warp is L=R U (proper rotation R, symmetric positive
stretch U), C=R inv(U) R.T. It restores scale/shear without reintroducing alignment's rigid
translation or rotation. A missing sequence raises RuntimeError; an invalid index raises IndexError.

`compose_alignment_affines(F, current, reference)` from `app.plugins.analysis` computes
`current @ F @ inv(reference)`. Pass C for the actual global current and tracked reference
frames, not cut indices. Corrected eigenvectors describe restored, rotation-aligned coordinates;
map them with `inv(C_current)` and normalize to draw directions over the aligned image. Do not
change point membership, validity, or pixel-space RANSAC thresholds when restoring deformation.
The Affine Zone Tool applies this correction through its checkbox; other plugins opt in explicitly.

Import helpers from `app.plugins.analysis`, never `app.core`.
`fit_affine(ref,cur,valid)` returns (eligible_indices,F,b) for cur=ref@F.T+b, or None
for insufficient/poor geometry. At least 3 finite non-collinear correspondences are required;
centered SVD condition >= 10,000 is rejected. This is a numerical guard, not an uncertainty bound.
Coordinates assume square pixels (or calibration applied before fitting), a fixed camera,
and homogeneous in-plane motion over the selected points. Perspective/out-of-plane motion
requires a calibrated model; this SDK does not silently correct it. Generic affine fitting permits reflections; mechanical principal-stretch analysis rejects
det(F)<=0 and condition(F)>1e8. Invalid mechanics is NaN, never plausible zero strain.

`principal_stretches(F)` returns descending stretches and CURRENT-image axes of B=F F.T.
Equal stretches have undefined (NaN) axes. `compute_series(coords,time_ms,status)` returns
engineering principal strains lambda-1, not infinitesimal tensor strain or Green strain.
Reference rows need the same valid geometry as all other rows. Optional loading_axis_deg
defines reference-image axial stretch |F a0| (clockwise from +x). fit_reason and residual_rms diagnose each row; a rejected row is retained.
Without it, axial stretch
assumes the major principal stretch: a legacy tensile-only convention.

Use all valid correspondences including reference validity. Do not relabel the major
principal direction as the loading axis in compression/shear. Incompressible uniaxial
Cauchy conversion uses sigma=lambda_axial*force/A0; predicting transverse stretch
lambda_axial^(-1/2) additionally assumes equal transverse stretches.

RANSAC is deterministic and returned inliers satisfy the RETURNED model's pixel threshold.
The final threshold classification need not equal the least-squares refit support.
ROI is a plugin-owned polygon utility. atomic_open / atomic_save_npy replace ONE file only.

## Testing and dependencies

From the app folder (Python 3.12, on every platform):

    uv sync --locked
    uv run python -m unittest discover -s plugins/_sdk/example -p test_*.py
    uv run tracker --check-plugin plugins/_sdk/example --report plugin-check.json

The `--check-plugin` command executes trusted code, checks supported imports/metadata,
verifies that the package and its engine import without Qt, lists the engine's commands
(warning about undocumented ones), runs the engine's hooks on an empty headless session, and
exercises empty-session launch/events/relaunch/unload. It does NOT prove scientific
correctness or test modal workflows. Read the JSON report.

`app.plugins.testing` (Qt-free) has what plugin tests need: `sample_tracks()` and `FakeContext`
for pure calculations (nonzero global indices and a failed track); `synthetic_session()` — a
headless session on a synthetic speckle sequence with known translation, seeded and tracked;
`attach_engine(MyEngine, session, "my_plugin")` — your engine as `session.plugin("my_plugin")`
returns it; and `replay(script, session)` to run a recorded macro (`session.start_recording()`
… `session.stop_recording().script()`) on a fresh session and compare. The template's
`test_engine.py` shows all three kinds of test. Add analytic fixtures for your own quantities.

The host provides NumPy, OpenCV, PySide6, SciPy and matplotlib; exact versions are pinned in
the app's uv.lock. Import PySide6, never PyQt. To use another package, add it to the app with
`uv add <package>` so `uv sync` installs it on every machine; do not install packages
automatically from a plugin.

## Scientific provenance outside this general SDK

The MTS elastic-energy reference is an intentionally preserved, physically motivated
approximation evaluated by the project authors using tests and finite-element simulations.
It is not asserted to be an exact zero-force equilibrium. Its implementation, fitting,
selection and existing fallback behavior are unchanged by this API cleanup. A returned index
zero from that legacy method is not a solver-success certificate. Users must assess the fit.

MTS resumes validate raw sensor/log hashes. Legacy projects without hashes resume only through
crop, requiring reference selection/tracking again; no raw files are deleted. MTS manifest v2
is authoritative; per-step JSON/CSV files are inspection snapshots. An export_generation
points to a complete immutable export directory; unreferenced generations are recoverable,
not current results. Core .bundle.npz exports atomically bind coordinates, point IDs and
global frame indices; loose .npy/.txt companions exist for legacy consumers only.
MTS clamp displacement is the sum of the two channels; force is A, B, or their average.
This assumes the acquisition channels already use compatible extension/force signs.
No sign is inferred from the data. Unknown declared units and clock resets are rejected;
missing legacy units/positional column fallback and skipped row numbers are recorded.
Pressure CSV exports retain the exact plotted values and a first-row provenance_json field
with the capture-time clock model, logger clock offset/residual, source hash and reference.
