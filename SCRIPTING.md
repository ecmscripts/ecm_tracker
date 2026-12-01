# Scripting ECM Tracker with Python

Everything you can do with the toolbar and menus is also a Python command on one object, the
**session**. The same API is used in four ways:

| Where | How | `session` is |
|---|---|---|
| **Python Console** (dock under the image) | *Scripting → Console*, `Ctrl+Shift+P` | the open project — commands update the GUI |
| **Script Editor** (tabbed `.py` editor) | *Scripting → Editor*, `Ctrl+Shift+E`; `F5` run, `F9` run selection, `Shift+F5` stop | the open project |
| **Headless** (no window) | `tracker --run script.py [args]` or `python -m ecm_tracker script.py` | a fresh session |
| **Your own program** | `import ecm_tracker as et; s = et.Session()` | whatever you create |

`tracker --script script.py` starts the GUI and runs the script inside it (output goes to the
console).

## Recording macros

Press **Record** (toolbar *SCRIPT* group, `Ctrl+Shift+R`). The Script Editor opens a live
*Macro* tab and the status bar shows **● REC**. Every action that changes the project (from a
button, a dialog, the console, a script or a plugin) is appended as one line of Python. Press
**Stop Rec** to turn the tab into an ordinary script you can edit, run (`F5`) and save.

```python
# ECM Tracker macro - recorded 2026-10-20 14:03
from ecm_tracker import get_session

session = get_session()

session.open_directory(r"C:\data\experiment")
session.set_frame_range(0, 40)
session.set_roi_rectangle(60.12, 50.46, 240.0, 180.0)
session.detect_corners(maxCorners=500, qualityLevel=0.01, minDistance=7.0, blockSize=7, useHarrisDetector=False, k=0.04)
session.track(win_size=21, max_level=3, max_iter=30, epsilon=0.01, flags=0, min_eig_threshold=0.0001)
session.cleanup(fb_mean=0.5, drop_left_image=True)
session.remove_points([17, 42])
session.export_npy(r"C:\data\experiment\coords.npy")
```

Things to know about recording:

* **Replays are exact.** Detection and tracking are recorded with *every* parameter, so a
  macro doesn't depend on the saved defaults of the computer that replays it. Mouse-drawn ROIs
  and seed points are rounded to 0.01 px *before* they are applied, so the script holds exactly
  the values the GUI used.
* Each committed frame-range edit is recorded separately. This preserves partial bound changes
  and the clearing of seeds or tracking when a range is changed and then changed back.
* Navigation (current frame, zoom, pan) and marker display settings are not recorded. They
  don't change results.
* A recorded macro starts with `session = get_session()`. Inside the app that's the open
  project, and in a plain Python program it's a new headless session. So the same file runs in
  the editor, with `tracker --run`, and with plain `python`.
* What you do in a plugin window is recorded too, as that plugin's commands, e.g.
  `session.plugin('mts_uniaxial').set_crop(0, 4200)`. These lines replay headless like every
  other line. Opening a plugin's window is a view action and is not recorded (a plugin without
  a scripting engine is recorded as the GUI-only `app.launch_plugin("...")`).

## The API at a glance

`help(session)` in the console, or *Script Editor → Help → Session API Reference*, lists every
command with its documentation.

```python
# load
session.open_directory(folder)            # natural filename order
session.open_files([...])                 # natural filename order
session.load_sequence(paths, source_dir)  # order kept verbatim
session.open_image_pair(ref, dst, translation=(dx, dy), ...)
session.open_pair_setup(path) / session.save_pair_setup(path)

# frames (global indices: 0 = first loaded image)
session.set_frame_range(reference, last)  # moving the reference clears ROI + seeds
session.set_current_frame(i)

# region of interest
session.set_roi([(x, y), ...]) / session.set_roi_rectangle(x0, y0, x1, y1)
session.set_roi_circle(cx, cy, radius) / session.clear_roi()

# seeds (keyword arguments update the stored parameters first)
session.detect_corners(maxCorners=300, qualityLevel=0.01, minDistance=7.0)
session.detect_grid(spacing_x=20, spacing_y=20)
session.set_seeds(points) / add_seed(x, y) / add_seeds(points) / remove_seeds(indices) / clear_seeds()

# tracking
session.track(win_size=31, max_level=3)   # forward + backward pyramidal LK
session.clear_tracking()
# try settings on a few points first: the same tracker on the same frames, nothing is changed
# (with recover=True a full run finds more than a preview: there every point has its neighbours)
probes = session.probe_points(24)         # seed indices: spread out, plus the result's worst points
preview = session.preview_track(probes, method="dic", subset_radius=12)  # a TrackerResult of them
preview.status_fw[-1].mean()              # share still valid on the last frame
preview.loss_reason_fw, preview.lost_at() # why (a trackers.LOSS_REASONS code) and on which cut
                                          # frame each point's own track ended (-1: it did not)

# the window size: try sizes on the probes, recommend the smallest one close to the best sizes
# on both counts (probe positions kept, forward-backward error); see app/core/size_search.py
found = session.optimize_window_size()    # the current method; win_size / subset_radius from
                                          # about 0.4x to 2.5x of its current value
found = session.optimize_window_size(method="dic", low=6, high=40,
                                     survival_tolerance=0.05, error_tolerance=0.25)
found.best, found.explanation, found.notes
[(t.value, t.survival, t.error, t.acceptable) for t in found.trials]
session.set_tracking_params(**{found.param: found.best})  # applying it is up to you

# cleanup (each keyword enables one filter; undo with undo_cleanup())
session.cleanup(fb_mean=0.5, fb_max=2.0, fw_failures=0, distance=15, drop_left_image=True, drop_left_roi=True)
session.cleanup(fw_failures=0, bw_failures=0)  # only complete tracks (the dialog's "Remove incomplete tracks")
session.cleanup_mask(...)                 # preview the keep-mask without applying it
session.remove_points(indices) / session.undo_cleanup()

# results
session.coords()          # (frames, points, 2), row 0 = reference frame
session.valid()           # (frames, points) bool
session.point_ids()       # column of each point in the full result
session.metrics()         # per-point FB error, failure counts, max step, ...
session.recovered()       # (frames, points) bool: valid positions found again after a loss
session.exportable_mask() # active points valid on every frame (what exports write)
session.export_npy(path) / session.export_csv(path)
session.export_npy(path, complete_only=False)  # every active point; NaN (CSV: empty cells) where
                                               # it has no valid position, plus `valid` in the bundle

# full-field strain: a local deformation gradient F fitted at every point and frame to the
# points within `radius` px of it in the reference frame (None = 2.5 x the point spacing)
field = session.strain()                  # or session.strain(radius=40)
field.exx, field.eyy, field.exy           # Green-Lagrange strain, each (frames, points)
field.e1, field.e2                        # principal strains (stretch - 1); also lambda1, lambda2,
                                          # max_shear, area_change, rotation_deg, F, n_points
                                          # NaN where a point is lost or has < 6 valid neighbours
session.export_strain(path, radius=40)    # one .npz: coords, valid, F, exx, eyy, exy, e1, e2, ...
session.save_trackers(path) / session.load_trackers(path)

# projects (.ecmproj: the image list + everything above + the plugins' state, reopened and
# verified in one call)
session.save_project(path)                # the session becomes that project
session.open_project(path)                # reload the images, then restore range/ROI/seeds/result
session.save_project_copy(path)           # a backup; not recorded, changes nothing
session.project_path                      # the open project file (None: untitled)
session.has_unsaved_changes               # seeds/result differ from the last save or load

# several analyses (one per experiment folder; every command above works on the active one)
session.add_analyses([folder_a, folder_b, "c.ecmproj"])  # list them; nothing is decoded yet
session.open_analysis(folder)             # add (or find) one and make it active
session.switch_analysis(folder)           # or an index; the current one waits on disk, unsaved
                                          # work included
session.analyses / session.active_analysis  # what is open (label, folder, counts, unsaved, ...)
session.save_analysis(i) / session.save_all_projects()  # never-saved ones go next to their images
session.default_project_path()            # <image folder>/<folder name>.ecmproj (numbered if taken)
session.close_analysis(i)                 # discards its unsaved work
session.set_analysis_flag(folder, "green")  # quality flag: "green" / "yellow" / "red" / None
                                          # (written at once to <folder>/.ecm_tracker.json)
session.rename_analysis(folder, "new name")  # rename its image folder on disk (see below)
session.rename_analyses({folder_a: "A", folder_b: "B"}, rename_projects=True)
session.check_rename({folder_a: "A"})     # [problem or None, ...]: what a rename would refuse
session.open_files(paths, new_analysis=True)  # every open_* command takes new_analysis=True
session.save_meta_project("batch.ecmmeta")  # the list of open analyses + the active one
session.open_meta_project("batch.ecmmeta")  # all of them again, continuing with the active one
                                          # (closes others unless keep_open=True)

# parameters
session.corner_params / grid_params / lk_params           # read (copies)
session.set_corner_params(...) / set_grid_params(...) / set_lk_params(...)

# tracking algorithm ("lk" = pyramidal Lucas-Kanade, the default; "lk_affine" = Lucas-Kanade with
# an affine window; "dic" = digital image correlation)
session.tracking_methods                  # available algorithm ids
session.track(method="dic", subset_radius=15, shape=1)  # DIC with a 31x31 px affine subset
session.track(method="lk_affine", win_size=31, normalize=True)  # affine LK, fixed reference
session.tracking_method / tracking_params # selected algorithm and its parameters (copy)
session.set_tracking_method("lk", win_size=31)  # select + update its parameters
session.set_tracking_params(win_size=31)  # update the selected algorithm's parameters
session.track(method="lk", win_size=31)   # select, update and track in one call
session.track(method="lk", reference=0)   # LK against the pass's first frame (no drift);
                                          # 2 = previous frame (incremental, the default)
# "lk_affine" and "dic" can look for lost points again (off by default): on every later frame,
# from where a point's tracked neighbours say it is, accepted only if it matches its own
# reference window. A point hidden for a few frames then comes back; valid() is no longer
# cumulative, and recovered() marks what was found that way. Needs the fixed reference.
session.track(method="lk_affine", recover=True)
session.cleanup(recovered=0)              # drop the points that needed it (or allow up to N frames)
# "lk_affine" and "dic" share large jobs among worker processes. The result is the same with
# any number, so this is a preference of the machine (not recorded, not saved in projects).
session.set_tracking_workers(4)           # 0 = automatic (half the CPU cores, at most 8), 1 = none
session.tracking_workers                  # the current preference

# intensity normalization: evens out lighting that flickers or drifts. Only settings: the
# images are never changed, and the tracker, corner detection and the display read through it.
session.set_normalization((x, y, width, height), "linear")  # the region to keep constant
                                          # methods: "gain" / "offset" (brightness), "linear"
                                          # (brightness + contrast), "percentile" (low=, high=),
                                          # "histogram"; strength=0..1 blends the correction in
session.normalization                     # the settings as a dict, or None
session.clear_normalization()             # back to the original images
session.frame(i) / session.frame_gray(i)  # what the tracker sees (normalized if one is set);
session.frame(i, raw=True)                # the original image
session.normalization_lut(i)              # the 256-entry table applied to frame i
session.normalization_stale               # True: the result was tracked with other settings

# display (cosmetic, never recorded)
session.set_display_params(color_by="fb_error", trail="full", show_vectors=True, vector_scale=5)
                                          # color_by: "uniform" / "fb_error" / "displacement"
session.set_display_params(color_by="exx", strain_map=True, strain_radius=40)
                                          # a strain ("exx" / "eyy" / "exy" / "e1" / "e2") on a
                                          # blue-gray-red scale; strain_map fills the area between
                                          # the points; strain_radius 0 = automatic
                                          # trail: "none" / "previous" / "full"

# plugins
session.plugin("mts_uniaxial")           # a plugin's commands (see "Plugins" below)
session.plugins.ids()                    # the scriptable plugins
```

Rules the kernel enforces (the same ones the GUI enforces):

* Changing an input to tracking (range, ROI, seeds) **discards** the tracking result. The GUI
  asks first; a script doesn't.
* The intensity normalization is a setting, like the tracker's parameters: setting, changing
  or removing it **keeps** the tracking result (its coordinates are still valid positions).
  `session.normalization_stale` tells you that the result predates the current settings; run
  `track()` again to use them. Every frame is matched to the *reference frame*, which itself is
  never changed.
* Invalid values raise errors instead of being clamped. For example, an unknown parameter
  raises `TypeError`, an out-of-range value raises `ValueError`, and running a step too early
  raises `SessionError` (e.g. `track()` without seeds).
* `cleanup()` and `remove_points()` only ever *remove* points from the active set. Each one can
  be undone with `undo_cleanup()`.
* A lost point stays lost: `valid()` is cumulative along a track. The one exception is tracking
  with `recover=True`, where a point can be invalid on some frames and valid again later
  (`recovered()` marks those positions). Positions where `valid()` is False are frozen at the
  last valid one and are never measurements.
* `preview_track()`, `probe_points()` and `optimize_window_size()` are reads: they change
  nothing and are not recorded.
* Long commands report progress (a cancellable dialog in the GUI, a one-line counter
  headless). Cancelling raises `OperationCancelled`.

## Several analyses at once

A session can hold many analyses, one per experiment folder, project or image pair. One is
*active*: it is what every other command works on. The others keep almost nothing in memory.
A *listed* analysis is just its folder until you switch to it. A parked one keeps its verified
image list (no decoded frames) and waits on disk, in its own project when that is saved and
unchanged, otherwise in a scratch copy in a temporary folder (in the GUI, its crash-recovery
folder). Switching back is fast: the images are not decoded again.

```python
from pathlib import Path

folders = sorted(p for p in Path(r"C:/data/batch_3").iterdir() if p.is_dir())
for index in session.add_analyses(folders):   # a folder that keeps a project opens with it
    session.switch_analysis(index)
    if not session.has_result:
        session.set_roi_rectangle(60, 50, 240, 180)
        session.detect_corners(maxCorners=300)
        session.track()
session.save_all_projects()                    # exp_1/exp_1.ecmproj, exp_2/exp_2.ecmproj, ...
```

* A folder that contains `.ecmproj` files opens its most recently saved project (tracking,
  cleanup, range and parameters included). `switch_analysis(i, without_project=True)` and
  `open_analysis(folder, without_project=True)` open the images alone.
* `open_directory`, `open_files`, `load_sequence`, `open_image_pair`, `open_pair_setup` and
  `open_project` replace the active analysis's content, as they always did; pass
  `new_analysis=True` to add a new analysis instead.
* `switch_analysis`, `close_analysis`, `save_analysis` and `set_analysis_flag` take an index of `session.analyses`
  or the folder / project path an analysis was opened as (`session.analyses[i].key`). The GUI
  records the path, so a macro finds the same experiment again (one that is not open yet is
  opened) and replays headless.
* A *meta project* (`.ecmmeta`) is a saved list of analyses: `save_meta_project(path)` writes
  the image folders (or project files, for a project kept elsewhere) of the open analyses and
  which one is active, relative to the meta project and absolute. `open_meta_project(path)`
  lists them all (nothing decoded), closes open analyses that are not in it (their unsaved
  work is discarded, unless `keep_open=True`) and opens the one that was active. It holds no
  analysis data: save the analyses' work with `save_all_projects()` first. Missing folders are
  skipped (`session.meta_project_missing`) and kept in the file when it is saved again;
  `session.meta_project_path` / `meta_project_changed` say which one is open and whether
  analyses were added or closed since.
* Plugin engines see a switch as a new image sequence (`SEQUENCE`). The list itself changing
  is the `WORKSPACE` change kind.
* `rename_analyses` renames image folders on disk and everything follows them: project files
  named after their folder (`<old>.ecmproj`, `<old>-2.ecmproj` ..., unless
  `rename_projects=False`), the image paths inside every project file in the renamed folders
  and of every open analysis (crash-recovery copies included; relative paths stay valid even
  where a project's absolute paths come from another computer), the parked and active analyses
  (the active one keeps its unsaved work, current frame and cleanup history), the quality
  flags. It is all or nothing: every name is checked first (`check_rename`; names must be
  valid on Windows and macOS, not taken, and not nested in another renamed folder), and a
  failure on disk (a file in use) renames everything back. Image pairs have no folder of their
  own; an open pair whose images would move must be closed first.

## Plugins

Every plugin's actions are commands too, on the plugin's *engine*:
`session.plugin("<plugin id>")` (the id is the plugin's folder name). The plugin window and
your script share that one engine, so a command typed in the console updates the open window,
and a click in the window is visible to the script. Engines work headless as well, so a
plugin workflow can run as a batch job.

```python
mts = session.plugin("mts_uniaxial")
mts.set_specimen(10.0, 0.5)                       # cross-section, mm
mts.load_experiment(r"C:\data\specimen-3", resume=False)
mts.set_crop(120, 4800)                           # sensor samples
mts.detect_reference("Set preforce", preforce=0.1)  # sets the tracked range
session.set_roi_rectangle(60, 50, 240, 180)
session.detect_corners()
session.track()
mts.apply_ransac()
mts.export_aligned()
mts.export_measures()

zones = session.plugin("affine_zones")
z = zones.add_zone([(60, 50), (240, 50), (240, 180), (60, 180)])
zones.apply_ransac(z, reproj=2.0)
zones.export_csv(r"C:\data\zones.csv")

ps = session.plugin("pressure_strain")
ps.load_pressure(r"C:\data\pressure.csv")
ps.export_csv(r"C:\data\pressure_strain.csv", strain_mode="mean", zero_pressure=True)
```

`help(session.plugin("mts_uniaxial"))` documents a plugin; *Script Editor → Help → Session API
Reference* lists every plugin's commands and reads. Rules:

* Commands change state and are recorded; reads (`mts.kinematics()`, `zones.stretches()`,
  `ps.plot_series()`, `.state`, `.summary()`) are not.
* Commands validate like session commands and raise instead of guessing: e.g.
  `load_experiment` on a folder that already holds an MTS project asks you to pass
  `resume=True` or `resume=False`.
* `session.plugins.ids()` lists the scriptable plugins. In the app, a disabled or broken
  plugin raises a clear error. Headless runs load plugins from the `plugins` folder whether or
  not they are enabled in the Plugin Manager.
* A plugin keeps its state for the whole session: closing its window does not reset it.
  Reloading or disabling the plugin discards its engine, but the analysis state below stays
  with the analysis and comes back when the engine is created again.
* A plugin's analysis state is saved with the project (`session.save_project`) and restored by
  `open_project` / switching analyses: the affine zones, the MTS experiment (inputs, sync, crop,
  reference, specimen) and the Pressure–Strain pressure file. Changing it is an unsaved change.

## GUI-only helpers: `app`

Inside the app, `app` gives scripts the window: `app.launch_plugin(id)` (open a plugin's
window), `app.plugin(id)` (the running plugin's window side), `app.plugins()`,
`app.fit_view()`, `app.zoom_in()`, `app.save_view("view.png")` (the canvas with its overlays),
`app.message(text)`, `app.process_events()`, plus `app.window` / `app.canvas` for advanced use.

## Quick scripts (Ctrl+1 / Ctrl+2 / Ctrl+3)

Scripts you use all the time go in one of three quick slots: the small **1 2 3** buttons next
to the timeline's play button. Click an empty slot (or drop a `.py` file on it) to choose its
script; afterwards a click, or **Ctrl+1 / Ctrl+2 / Ctrl+3** (**⌘1-3** on macOS) from any window
of the app, runs it. Right-click a slot to open the script in the editor, assign another one or
clear it; the Script Editor's **Run → Assign to Quick Slot** assigns the current tab, and
**Scripting → Quick Scripts** lists the slots.

A quick script runs exactly like **Scripting → Run Script File…** (same namespace, `__file__` set,
output in the Python console), but the console only opens when the script fails. While it
runs, its slot shows a red stop square: click it or press the same shortcut again to stop it. If the Script
Editor has unsaved changes to the file, the editor's version runs. The slots are a setting of
the computer (they are not stored in projects); a slot whose file has moved turns red.

## Running long scripts in the GUI

Scripts run on the GUI thread, so the window repaints and the **Stop** button / `Ctrl+C`
work. While a script runs, the main window's controls are locked so a click can't change the
project under the script. `print()` output goes to the editor's output pane (or the console),
and `input()` opens a small dialog.

## Using it as a library

```python
import ecm_tracker as et

session = et.Session()                    # headless, built-in parameter defaults
session.open_directory("data/experiment")
session.set_roi_circle(240, 180, 150)
session.detect_corners(maxCorners=300)
session.track()
session.cleanup(fb_mean=0.5, drop_left_image=True)
xy = session.coords()
```

`import ecm_tracker` never imports Qt, so it works on servers and in notebooks. From another
project, install this one (`uv add --editable <path>` or `pip install -e <path>`). Listen to
state changes with `session.add_listener(callback)`. Record programmatically with
`rec = session.start_recording()` … `session.stop_recording().script()`.

Ready-made scripts are in `examples/scripts/`; in the editor they're under *File → Open Example*:
`basic_workflow.py`, `batch_folders.py` (one recipe over many experiment folders),
`parameter_sweep.py` (pick the LK window by FB error), `use_as_library.py` and
`mts_batch.py` (the MTS Uniaxial plugin workflow over many experiment folders, headless).
