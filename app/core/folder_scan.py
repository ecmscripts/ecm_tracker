"""Find experiment folders: the folders at or below a root that directly contain images.

Used to open many experiments at once (one analysis per image folder). Only folder listings
are read: no image is decoded.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.core.image_sequence import discover, natural_sort_key
from app.core.project_io import find_project

MAX_DEPTH = 3  # subfolder levels below the root that are searched
MAX_FOLDERS = 500  # image folders reported at most
MAX_VISITED = 5000  # folders listed at most (a guard against scanning a whole drive)


@dataclass(frozen=True)
class ImageFolder:
    path: str  # absolute
    n_images: int
    project: Optional[str]  # the project kept in the folder (see project_io.find_project)


def describe(folder) -> Optional[ImageFolder]:
    """The folder as an :class:`ImageFolder`, or None if it holds no supported images."""
    try:
        n_images = len(discover(os.fspath(folder)))
    except OSError:
        return None
    if not n_images:
        return None
    return ImageFolder(os.path.abspath(folder), n_images, find_project(folder))


def scan(root, max_depth: int = MAX_DEPTH) -> Tuple[List[ImageFolder], bool]:
    """``(folders, truncated)``: the root and its subfolders (up to ``max_depth`` levels) that
    contain images, in natural path order. Hidden folders and symbolic links are skipped;
    ``truncated`` is True when a limit stopped the search early."""
    root = os.path.abspath(os.fspath(root))
    found, visited, truncated = [], 0, False
    queue = deque([(root, 0)])
    while queue:
        folder, depth = queue.popleft()
        visited += 1
        if visited > MAX_VISITED or len(found) >= MAX_FOLDERS:
            truncated = True
            break
        described = describe(folder)
        if described is not None:
            found.append(described)
        if depth >= max_depth:
            continue
        try:
            with os.scandir(folder) as entries:
                children = [e.path for e in entries
                            if not e.name.startswith(".") and e.is_dir(follow_symlinks=False)]
        except OSError:
            continue
        children.sort(key=lambda p: natural_sort_key(os.path.basename(p)))
        queue.extend((child, depth + 1) for child in children)
    found.sort(key=lambda f: [natural_sort_key(part) for part in os.path.relpath(f.path, root).split(os.sep)])
    return found, truncated
