# ECM Tracker implementation handoff for findings 9 through 13

Prepared on 2026-11-05 for a new Codex session in `C:\Users\raulh\software\ecm_tracker`.

Implement the five remaining defects below, add regression tests, and complete the repository checks. Findings 1–8 from the same whole-project review have already been fixed in the working tree. Preserve those changes. This is an implementation task, not another review-only pass.

**Numbering matters:** these are findings 9–13 from the November conversation. The existing `review/CODE_REVIEW.md`, `FIX_PLAN.md`, and `IMPLEMENTATION.md` describe an older September review with identifiers such as R09 and R13. Those identifiers refer to different issues. Use the five definitions in this handoff.

## Starting state and constraints

- Repository HEAD when this handoff was written: `9d18c82e12af43ac922f7898a7a4f315cc0699a3`. The fixes for 1–8 are **uncommitted** on top of that commit. Do not reset, restore, clean, or replace them with HEAD versions.
- Read `CLAUDE.md` and any applicable repository instructions before editing. Recheck the working tree; the user may have made additional changes after this handoff.
- Use the existing `.venv\Scripts\python.exe`. Verified environment: Windows, Python 3.12.13, NumPy 1.26.4, OpenCV 4.11.0, PySide6 6.11.1. No dependency change is currently needed.
- Keep `app/core`, `app/models`, `app/scripting`, and plugin engines Qt-free. Route application-state changes through Session/engine APIs. Preserve image normalization, fingerprints, frame ordering, cancellation, and transactional installation of validated candidates.
- Work only on 9–13 and necessary tests/documentation. Do not modify user datasets or run destructive experiments. Use temporary fixtures and isolated settings. Do not commit or publish unless requested.
- No sub-agents are requested by this handoff. Follow the new session's tool and delegation instructions.
- If Git reports dubious ownership, a read-only command can use `git -c safe.directory=C:/Users/raulh/software/ecm_tracker status --short`; do not change global Git configuration just for this task.

### Existing fixes to preserve

| Finding | Implemented behavior |
|---|---|
| 1 | MTS tracker writes only mark the session saved after the manifest succeeds. Failed commits preserve dirty state, recovery data, and the atomic tracker snapshot. |
| 2 | Dirty detection includes parameter changes and deletion of all points/results, including workspace switching and recovery. Fresh image sequences with only an ROI retain their prior non-prompting behavior. |
| 3 | Affine LK evaluates bounds and correlation at the final returned warp. |
| 4 | Pressure–Strain restores scale/shear removed by pair alignment, consistently for plot and CSV. |
| 5 | Script Editor saves use atomic replacement and preserve the original on write/flush/replace failure. |
| 6 | Cleanup, Point Manager, and Plugin Manager are locked during scripts; queued mutations are guarded. |
| 7 | Frame-range macro edits are preserved individually, including partial bounds and intermediate invalidation. |
| 8 | Image-log rows naming an image but missing a timestamp fail explicitly instead of silently dropping a frame. |

These changes touch `SCRIPTING.md`, `app/core/trackers/lk_affine.py`, `app/gui/main_window.py`, `app/gui/scripting/editor.py`, `app/models/project_state.py`, `app/plugins/manager.py`, `app/plugins/manager_dialog.py`, `app/scripting/session.py`, `app/scripting/workspace.py`, `plugins/mts_uniaxial/engine.py`, `plugins/mts_uniaxial/parsers.py`, `plugins/pressure_strain/{README.md,analysis.py,engine.py}`, and `tests/test_scripting.py`. The new, currently untracked `tests/test_review_reliability.py` contains 18 passing regressions and must be retained.

The full `scripts/check.py` gate passed during the fix batch: 18 test modules, four plugin conformance checks, five SDK tests, and 124 Python files parsed. The final targeted reliability suite passed with 18 tests after its last two additions. Run the gate again for your baseline and after implementation. GUI checks so far used offscreen Qt; packaged executables, macOS, and physical-experiment accuracy were not exercised.

All five remaining defects below were reproduced again against the current working tree while preparing this handoff. Source references are current at the date above; use the named symbols if line numbers move.

## Finding 9 DIC automatic references retain full images per reference generation

**Confirmed:** retained reference memory grows with the number of distinct per-point reference generations. Exhausting RAM on a large dataset is a credible consequence of the measured allocation pattern; an actual out-of-memory crash was not induced.

**Code:** `app/core/trackers/dic.py:78`, `_DicPass._set_references`; line 83 stores the full image and both full gradients; line 108 prunes only unreferenced generations; line 113, `_gather`, reads point subsets from those full arrays; lines 155–165 select per-point updates in `__call__`.

In AUTO mode, different points refresh their references at different frames. `_frames[frame]` holds three full-resolution float32 arrays for every generation still needed by at least one usable point. The existing pruning correctly removes unused generations, but cannot release generations still referenced by one point. This is excessive retained storage, rather than an absence of any pruning. The ordinary sequence LRU cache does not bound these separate DIC arrays.

### Reproduction

Use `trackers.get('dic').start_pass(params)` with the following deterministic fixture; it runs without Qt or image files:

```python
import cv2
import numpy as np
from app.core.trackers import get
from app.core.trackers.base import AUTO

rng = np.random.default_rng(7)
initial = cv2.GaussianBlur(
    rng.integers(40, 210, (320, 400), dtype=np.uint8), (5, 5), .8)
points = np.array([[x, y] for y in (60, 140, 220)
                   for x in (60, 140, 220, 300)], float)
tracker = get('dic').start_pass(get('dic').defaults | dict(
    reference=AUTO, update_zncc=.999, min_zncc=.75,
    subset_radius=15, max_iter=100, tolerance=.01))
previous = initial.copy()
current = previous.copy()
alive = np.ones(len(points), bool)
for x, y in points.astype(int).copy():
    r = 22
    patch = current[y-r:y+r+1, x-r:x+r+1]
    patch[:] = np.clip(patch.astype(float) + rng.normal(0, 3, patch.shape),
                       0, 255).astype('uint8')
    points, status, error = tracker(previous, current, points, alive)
    alive &= status.astype(bool)
    previous = current.copy()
print(len(tracker._frames), int(alive.sum()))
print(sum(a.nbytes for triple in tracker._frames.values() for a in triple))
```

Observed: all 12 points survived; retained generations grew from 2 to 12; the three-array reference storage reached **18,432,000 bytes** for a 128,000-byte uint8 frame. Storage is approximately `12 * H * W` bytes per generation. At 4096×4096, one generation alone would require 192 MiB for those arrays, excluding other tracking memory.

### Fix direction and acceptance

Store the reference intensities/gradients actually needed by each point, or use another bounded representation that does not retain a whole image per sparse reference generation. A subset must own its data: a NumPy view into a full image still keeps that image alive. Preserve the gradient halo and numerical conventions in `icgn.gradients`, the reference center/offset, affine shape resets, Hessian statistics, and FIXED/INCREMENTAL/AUTO semantics. Do not evict an active reference arbitrarily or force all points to refresh together to reduce memory.

Add a deterministic retained-array-storage regression using staggered updates. Prefer structural byte accounting over a flaky RSS ceiling. Verify fixed/incremental/automatic modes, translation and affine shape functions, lost points, forward/backward passes, and cancellation/restart. Existing numerical checks are in `tests/test_trackers.py`. Compare coordinates, statuses, and quality on stable fixtures before and after the storage change.

## Finding 10 Windows Unicode image paths fail at decoding

**Confirmed on the installed Windows/OpenCV environment.** A valid image whose path contains non-ASCII characters is rejected as unreadable.

**Code:** `app/core/image_sequence.py:111`, `ImageSequence.load_bgr`, calls `cv2.imread(path, cv2.IMREAD_UNCHANGED)`. Pair sources inherit this decoding path through `_PairSources` at `app/core/image_pair.py:46`.

### Reproduction

In a temporary directory, create `München/测试.png` using Python file I/O, not `cv2.imwrite`:

```python
pixels = np.full((20, 20, 3), 128, np.uint8)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(cv2.imencode('.png', pixels)[1].tobytes())
Session().open_files([path])
```

Observed: the file exists; `cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)` returns shape `(20, 20, 3)`; the application raises `OSError('Failed to load image: ...')`. This can affect both filenames and parent folders, including experiment/user directories.

### Fix direction and acceptance

Read encoded bytes through Unicode-capable Python/NumPy file I/O and decode through OpenCV while preserving `IMREAD_UNCHANGED`. Centralize it at the shared decoding boundary so ordinary sequences, pairs, projects, and plugin-loaded images benefit. Retain contextual errors for missing, empty, corrupt, and unsupported files; the existing dtype normalization, float scale convention, BGR ordering, dimension validation, immutable cache entries, and fingerprints must remain intact.

Add round-trip checks using Unicode directories and filenames for an ordinary sequence and an aligned pair. Create test files with `imencode` plus Python I/O so fixture creation does not share the same Windows path defect. Include a uint16/grayscale case and corrupt/empty-file failures. Validate against the existing image-pair and pipeline tests. Do not change accepted bit depths or normalization as part of this fix.

## Finding 11 Relative image paths are resolved again after the working directory changes

**Confirmed:** a project can save successfully but refer to nonexistent images after `os.chdir`, even though the originally loaded files still exist. Later frame access can fail for the same reason.

**Code:** `app/core/image_sequence.py:23`, `discover`, returns joined paths without absolutizing them; line 85, `ImageSequence.__init__`, stores them verbatim. Follow `Session.open_directory` at `app/scripting/session.py:745`, `load_sequence` at line 770, `adopt_sequence` at line 787, and `_install_sequence` at line 819. `app/core/project_io.py:101`, `path_entry`, calls `abspath` at save time; `sequence_spec` at line 132 also serializes `source_dir`. In contrast, aligned pairs already normalize their source paths in `app/core/image_pair.py:61`.

### Reproduction

1. Create a temporary `experiment/images` folder with two frames using `tests.synthetic.make_sequence` and an empty sibling `experiment/elsewhere` folder.
2. Change CWD to `experiment`; call `s.open_directory('images')` and `s.set_seeds([[70, 70]])`.
3. Change CWD to `experiment/elsewhere`.
4. Save to an **absolute** project destination, then reopen it in a fresh Session. Restore the original CWD in `finally`.

Observed: reopening reports missing `experiment/elsewhere/images/img_0.png`. The real `experiment/images/img_0.png` still exists. The error comes from stored source paths, not a relative project destination.

### Fix direction and acceptance

Capture absolute filesystem paths when inputs enter the sequence/session, before validation or any progress callback can change CWD. Normalize associated `source_dir` and analysis identity where needed, not only the filenames written into projects. Prefer lexical absolute paths; do not introduce symlink resolution or path-case rewriting without a demonstrated need. Keep natural sorting for `open_directory`/`open_files` and exact input order for `load_sequence`.

Cover the constructor and the public load paths, including caller-supplied `ImageSequence` objects passed to `adopt_sequence`. After changing CWD, assert successful cached and uncached frame reads, `unchanged_on_disk`, tracking, checkpointing, workspace parking/restoration, project save/reopen, and export. Also test a different directory containing different images with the same relative names, so a fix cannot silently select the wrong dataset. Existing project relocation/fingerprint protections must still pass. This overlaps the same loader as finding 10 and is sensible to implement alongside it.

## Finding 12 MTS resume validates default input locations before reading the saved locations

**Confirmed:** an experiment created with custom input locations cannot be resumed with `load_experiment(root, resume=True)` when the default locations are absent, although its manifest is valid and directly loadable.

**Code:** `plugins/mts_uniaxial/engine.py:253`, `MtsUniaxialEngine.load_experiment`. Lines 266–269 resolve and parse the caller/default inputs before checking the saved project and reaching `project_io.load_project(root)` at line 278. `_resolve_inputs` starts at line 290. The manifest-aware loader already resolves saved/relocated source paths and validates raw fingerprints in `plugins/mts_uniaxial/project_io.py:236`.

### Reproduction

1. Use `tests.test_mts_uniaxial.make_mts_experiment(root, n_frames=4)` inside a temporary root.
2. Rename that fixture's `veddac` directory to `custom_images` before loading.
3. Load with `engine.load_experiment(root, images='custom_images', resume=False)` and set reference 0.
4. In a new Session, call `session.plugin('mts_uniaxial').load_experiment(root, resume=True)` without repeating `images`.

Observed: `SessionError('Images folder not found: .../veddac')`. Separately, `plugins.mts_uniaxial.project_io.load_project(root)` returns a valid state. The failure occurs before the saved locations are consulted. A custom sensor location has the analogous ordering problem.

### Fix direction and acceptance

Validate the root and determine whether a saved project exists first. When resuming, use the manifest-aware loader and `_adopt_state`; resolve/parse fresh input arguments only for a fresh load. Preserve `resume=None` → `ProjectExistsError` and `resume=False` → explicit fresh-load behavior. Do not silently fall back to a fresh load, weaken raw-data fingerprint checks, or overwrite artifacts after a failed resume.

Test custom images, custom sensor file/folder, default locations absent, and default locations present but corrupt/unrelated. Include moved experiment roots, successful restoration of tracking/masks, and failed resume leaving the current session and on-disk project intact. Keep the completed finding 1 persistence transaction and finding 8 strict image-log parsing. No changes to `reference_algorithms.py` or its scientific equations are needed.

## Finding 13 GUI scripts cannot import helpers beside the script

**Confirmed:** the same script succeeds headless and fails in the GUI with `ModuleNotFoundError` when it imports a sibling module.

**Code:** `app/gui/scripting/host.py:231`, `ScriptingHost.execute_source`, only assigns `__file__` before invoking the executor. `run_file` at line 238 manages `sys.argv` but does not put the script directory on `sys.path`. The editor's `_run` at `app/gui/scripting/editor.py:576` uses `execute_source(..., script_path=editor.path)` directly, so fixing `run_file` alone misses editor execution. Compare `app/scripting/runner.py:96`, `run_script`, which inserts the script folder at line 115 and removes it in `finally` at line 121.

### Reproduction

In a temporary directory outside the repository, write:

```python
# handoff_helper_13.py
VALUE = 123
```

```python
# main.py
import handoff_helper_13
assert handoff_helper_13.VALUE == 123
```

Create an offscreen QApplication and MainWindow. Call `window.scripting.run_file(absolute_main_path)` **before** the headless run. Observed: `RunOutcome.ok == False` with `ModuleNotFoundError("No module named 'handoff_helper_13'")`. Then `app.scripting.runner.run_script(absolute_main_path, session=Session())` succeeds. The order matters because a prior successful import can mask the defect via `sys.modules`.

### Fix direction and acceptance

Give file-backed GUI execution a temporary script-directory import context, preferably through a Qt-free helper shared with the headless runner. Put it around the actual execution boundary used by Run File, saved editor buffers, and saved-buffer selections. Preserve the GUI executor's output capture, event pumping, Stop behavior, tracebacks/linecache, shared namespace, and busy-state cleanup. Do not fix this with `os.chdir`: that would interact badly with finding 11 and change script data-path semantics.

Restore temporary import-path/argument changes on success, exceptions, and cancellation, including nested execution. Avoid accumulating entries or removing a pre-existing identical entry by mistake. An unsaved buffer or console command must not borrow a stale script directory just because a previous run left `__file__` in the shared namespace. Treat `script_path` as the explicit source of execution context. Do not broaden this into automatic module reloading.

Use unique helper module names or clean only test-owned `sys.modules` entries between cases. Test Run File, a saved editor buffer containing unsaved edits, a saved-buffer selection, repeated runs, exceptions, Stop, and nested headless runs. Confirm `sys.path`, `sys.argv`, and CWD are restored as appropriate, and GUI locks from finding 6 are released. Keep a live reference to QApplication; close test windows with `tests.windows.close_discarding`.

## Suggested implementation order

1. Establish the current baseline and reproduce the five cases with temporary fixtures.
2. Implement 10 and 11 together at the shared image-loading/path boundary, with separate assertions for each defect.
3. Fix 12 without changing saved-project compatibility or reference algorithms.
4. Fix 13 at the shared script execution boundary while preserving GUI responsiveness and cancellation.
5. Fix 9 with numerical parity checks and an explicit retained-memory bound. This is the most algorithm-sensitive change; retain focused checkpoints in your diff.
6. Run all relevant targeted tests, then the full quality gate. Inspect the final diff for unrelated edits and preserve every earlier fix.

## Validation and completion

Run from the repository root in PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
& .\.venv\Scripts\python.exe -m tests.test_review_reliability
& .\.venv\Scripts\python.exe scripts/check.py
```

`scripts/check.py` discovers `tests/test_*.py` automatically and runs modules in isolated subprocesses with temporary settings, caches, and fixtures. A new unittest module needs its usual `if __name__ == '__main__': unittest.main()` entry point. Follow the established plain-module runner convention if adding tests elsewhere. Do not install a new test framework just for this work.

Acceptance requires all five defects to be fixed, meaningful desired-behavior regression tests, preservation of the 1–8 regressions, and a passing full gate. Exercise load → configure → track → cancel/restart → edit → save → reopen → export with the path fixes; exercise script cancellation and GUI state restoration with the import fix. If practical verification is blocked, state the exact remaining limitation instead of claiming success.

Finish with a concise summary of fixes by number, files changed, tests and outcomes, and any unresolved compatibility or verification limits. Keep the work uncommitted unless the user requests commits. Do not interpret passing tests as proof that the entire application is bug-free.

## Prompt to use in the new session

> Read `review/CODEX_HANDOFF_9_13.md` and the repository instructions. Implement findings 9–13 defined in that handoff, preserving the existing uncommitted fixes and regression tests for 1–8. Add targeted regressions, run the full quality gate, and complete the work in this session. Do not merely propose a plan. Do not change user datasets or commit unless I ask.
