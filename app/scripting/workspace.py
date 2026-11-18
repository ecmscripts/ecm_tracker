"""The analyses open in a session: its workspace.

A :class:`~app.scripting.session.Session` works on one analysis at a time (its live
``ProjectState``), but it can hold many: one per experiment folder, project or image pair. The
others stay cheap, so a workspace can hold a large number of experiments:

* **listed** (added, never opened): the folder, its image count and the summary of the project
  kept in it. Nothing is decoded.
* **parked** (opened earlier): the verified image list (paths, fingerprint, file signatures; no
  decoded frames) and the cleanup undo history. The analysis itself (range, ROI, parameters, seed
  points, tracking result, mask) is on disk: in its own project file when it is saved and
  unchanged, otherwise in a *scratch* project file in the session's storage directory.
* **active**: the live state.

Scratch files are ordinary project files (:mod:`app.core.project_io`) that also say whether
they hold unsaved work, which makes the storage directory a crash-recovery folder as well (the
GUI points it at its recovery directory).

This module holds the entries and their read-only description; the commands that add, switch,
save and close analyses are :class:`~app.scripting.session.Session` methods.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Optional, Tuple

from app.core.image_pair import AlignedImagePairSequence


@dataclass(frozen=True)
class AnalysisInfo:
    """One analysis of the workspace, as listed by :attr:`Session.analyses` (a snapshot).

    ``n_frames`` is the number of frames (before the analysis is opened: the images found in its
    folder or recorded in its project); the counts are None when not known yet."""

    label: str  # the image folder's name (an image pair: its two file names)
    folder: Optional[str]  # the image folder, where its project is saved by default
    project_path: Optional[str]  # its project file (opened from, saved to, or found in the folder)
    active: bool
    opened: bool  # its images were verified in this session (False: only listed so far)
    unsaved: bool  # document changes, including parameters and deleted points, not yet saved
    n_frames: Optional[int]
    n_seeds: Optional[int]
    n_points: Optional[int]  # tracked points (0: not tracked)
    n_active: Optional[int]  # tracked points that survived cleanup
    recovered: bool = False  # restored from a crash-recovery copy and not saved since
    error: Optional[str] = None  # why it could not be opened the last time
    # The folder or project it was opened as (else its project file): commands accept it in
    # place of the list index, so a recorded macro finds the same analysis again. None for one
    # opened another way and never saved.
    key: Optional[str] = None
    # Its quality flag ("green", "yellow", "red"; None: not flagged), set by hand with
    # Session.set_analysis_flag and kept in the image folder (app.core.analysis_flags).
    flag: Optional[str] = None
    # Identifies the analysis for as long as it is open (also across a rename of its folder).
    uid: Optional[str] = None
    # An image pair: it has no folder of its own (so it cannot be renamed).
    pair: bool = False


def file_signature(path) -> Optional[Tuple[int, int]]:
    """``(size, mtime_ns)`` of a file, or None if it cannot be read."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def folder_label(folder) -> str:
    folder = os.path.normpath(os.fspath(folder))
    return os.path.basename(folder) or folder


def sequence_label(sequence, source_dir) -> str:
    """The list label of a loaded sequence: its folder's name, or an image pair's file names."""
    if isinstance(sequence, AlignedImagePairSequence):
        return " ↔ ".join(os.path.basename(p) for p in sequence.paths)
    return folder_label(source_dir or os.path.dirname(os.path.abspath(sequence.paths[0])))


class Analysis:
    """One analysis of the workspace (internal; the session reads and changes these fields).

    While the analysis is active, the live state is authoritative and only the bookkeeping
    fields (identity, scratch file) are used; the description fields hold its parked or listed
    state otherwise."""

    def __init__(self, *, folder=None, project=None, origin=None, label=None, n_frames=None,
                 summary=None, recovered=False, copy_of=None, file=None, stem=None):
        self.uid = uuid.uuid4().hex
        # ("folder", path) / ("project", path): what it was added as, so adding the same folder
        # or project again finds it. None once its content was replaced.
        self.origin = origin
        self.stem = stem  # default project file name of a listed image pair
        self.folder = folder
        self.project_path = project
        self.label = label or (folder_label(folder) if folder else "Analysis")
        self.n_frames = n_frames
        self.summary = dict(summary or {})  # project_io.SUMMARY_KEYS counts
        self.recovered = recovered
        self.copy_of = copy_of  # a recovered copy: the project it was made from
        self.error = None
        # Where it is opened from next time: a project file (its own or its scratch copy), or
        # None to open the images of `folder`.
        self.file = file
        self.file_is_scratch = False
        self.file_signature = None  # of its own project file when it was parked from it
        # Parked: the verified sequence (frames released) and what the file does not hold.
        self.sequence = None
        self.source_dir = None
        self.pair_setup_path = None
        self.current_index = 0
        self.undo_stack = []
        self.dirty = recovered  # differs from its project file (and from any saved state)
        self.unsaved = recovered  # dirty and has seed points or tracking (see has_unsaved_changes)
        # Its scratch copy in the storage directory, and the content key (live revision and
        # settings revision) of the state it holds.
        self.has_scratch = False
        self.scratch_key = None
        # While active: (content key, file signature) of its project file when that file held
        # the live state (after a save or open), so parking can tell the file still is that save.
        self.saved_state = None
        # ((folder, key), flag): its quality flag as last read from (or written to) its folder.
        self.flag_cache = None

    @property
    def opened(self) -> bool:
        return self.sequence is not None
