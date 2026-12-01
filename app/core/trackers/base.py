"""The tracking-algorithm interface and registry (Qt-free).

:func:`app.core.tracking.track` owns everything that does not depend on the algorithm: the
forward pass, the backward pass seeded from the forward endpoints, cumulative validity (a lost
point stays lost and frozen), the forward-backward error, cancellation and the
:class:`~app.core.result.TrackerResult`. An algorithm supplies only the frame-to-frame *step*:
given the previous and current grayscale frames and the previous point positions, where are the
points now, which of them tracked, and how good was each match.

An algorithm is a :class:`TrackingAlgorithm` with a stable ``id`` and a flat schema of
:class:`Param` s. The schema drives validation (lenient for persisted settings, strict for
scripts) and the generated widgets of the Tracker dialog, so registering an algorithm is all it
takes to make it selectable in the GUI, scriptable, recordable and savable.
"""
import math
import numbers
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_METHOD = "lk"

# What an algorithm's per-step ``err`` values mean; selects the applicable cleanup filters.
ERROR_KINDS = ("photometric", "min_eigenvalue", "unknown")

# Values of the ``reference`` parameter, shared so a script means the same with every algorithm:
# match against the pass's first frame, re-cut the reference when the match degrades, or match
# against the previous frame.
FIXED, AUTO, INCREMENTAL = 0, 1, 2

# Why a point's own track ended in a pass (``TrackerResult.loss_reason_fw`` / ``_bw``).
# TRACKED: it never did. LOST: the algorithm gives no reason. NO_SEED: the backward pass had no
# valid position on the last frame to start the point from.
TRACKED, LOST, LEFT_IMAGE, LOW_SCORE, NOT_CONVERGED, WEAK_TEXTURE, NO_SEED = range(7)
LOSS_REASONS = {
    TRACKED: "tracked",
    LOST: "the tracker lost the point",
    LEFT_IMAGE: "its window left the image",
    LOW_SCORE: "the match was too poor",
    NOT_CONVERGED: "the refinement found no stable match",
    WEAK_TEXTURE: "its window has too little texture",
    NO_SEED: "it has no valid position on the last frame to start from",
}

# Parameter names reserved by Session.track(method=..., progress=..., **params).
_RESERVED_PARAMS = {"method", "progress"}

# step(prev_gray, cur_gray, prev_pts, alive) -> (next_pts, status, err)
#   prev_pts: (P, 2) float32 positions on prev_gray; alive: (P,) bool, False = already lost
#   next_pts: (P, 2) positions on cur_gray, status: (P,) nonzero = tracked, err: (P,) >= 0.
#   Any of the three may be None (no positions = every point fails; no err = +inf).
#
# A step may be an object that says more about its last call through two optional members:
#   step.loss_reasons  (P,) uint8: for the points that call failed, why (a LOSS_REASONS code)
#   step.loss_scores   (P,) float: for those points the match score (e.g. the ZNCC) that was
#                      not good enough, NaN where there is none
#   step.shapes()      (P, 2, 2) float: each point's local deformation gradient from the pass's
#                      first frame to the current one, as far as the algorithm estimates it
Step = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple]


class Matcher:
    """Matches points against the windows of ONE fixed frame, each from a given starting guess
    (what :meth:`TrackingAlgorithm.start_recovery` returns).

    Unlike a :data:`Step` it keeps nothing from call to call: where a point is on a frame
    depends only on that frame, the point's reference window and the guess. That is what lets
    the pipeline find a lost point again from where its neighbours are (see
    :mod:`app.core.recovery`).
    """

    #: (P,) bool: the points whose reference window can be matched at all.
    usable: np.ndarray

    def match(self, gray, rows, positions, shapes, min_start_score: float = -1.0):
        """Match points ``rows`` (indices into the points the matcher was started with) on
        ``gray``, starting each at ``positions[k]`` with the window deformed by ``shapes[k]``
        (2x2, reference -> current).

        Returns ``(positions (k, 2) float64, ok (k,) bool, err (k,) float, shapes (k, 2, 2))``;
        ``err`` is what the algorithm's step reports for a tracked point (lower is better) and
        only meaningful where ``ok``. A point whose match at the starting guess already scores
        below ``min_start_score`` (the algorithm's own score, e.g. the ZNCC) may be given up
        without refining it. The result of a point must not depend on the other rows."""
        raise NotImplementedError


def recover_param() -> "Param":
    """The shared ``recover`` parameter of the algorithms that implement
    :meth:`TrackingAlgorithm.start_recovery`. Off by default, so existing settings, saved
    trackers and macros reproduce their results."""
    return Param(
        "recover", False, "recover lost points", optional=True,
        help="Look for every lost point again on each later frame, starting from where its "
             "tracked neighbours say it should be, and accept it only if it matches its "
             "original window. A point hidden for a few frames (a reflection, a blurred "
             "frame, a sudden jump) then comes back instead of staying lost. Needs the fixed "
             "reference window; with another reference nothing is recovered.")


@dataclass(frozen=True)
class Param:
    """One flat, JSON-serializable algorithm parameter.

    The type of ``default`` (bool, int or float) is the parameter's type. ``choices`` is a tuple
    of ``(label, value)`` pairs for an enumerated value; otherwise ``low``/``high`` bound it.
    ``label``, ``step``, ``decimals`` and ``help`` only shape the dialog widget.
    """

    name: str
    default: object
    label: str = ""
    low: Optional[float] = None
    high: Optional[float] = None
    step: Optional[float] = None
    decimals: Optional[int] = None
    choices: Tuple[Tuple[str, object], ...] = ()
    help: str = ""
    #: A strict parameter set may leave this one out (its default is then used): for a
    #: parameter added after complete sets were already written into results and scripts.
    optional: bool = False

    def coerce(self, value):
        """``value`` as this parameter's type; ValueError if it is not acceptable."""
        if isinstance(self.default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{self.name} must be True or False")
            return value
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{self.name} must be a number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{self.name} must be finite")
        if isinstance(self.default, int) and not number.is_integer():
            raise ValueError(f"{self.name} must be an integer")
        if (self.low is not None and number < self.low) or (self.high is not None and number > self.high):
            raise ValueError(f"{self.name} is outside {self.low}..{self.high}")
        converted = int(value) if isinstance(self.default, int) else number
        if self.choices and converted not in [choice for _, choice in self.choices]:
            raise ValueError(f"{self.name} must be one of {[choice for _, choice in self.choices]}")
        return converted


class TrackingAlgorithm:
    """A point-tracking algorithm: a parameter schema plus the per-frame step.

    Subclasses set ``id`` (stable: it is stored in settings, saved trackers and macros),
    ``label``, ``description`` and ``params``, and implement :meth:`start_pass`.
    """

    id: str = ""
    label: str = ""
    description: str = ""
    params: Tuple[Param, ...] = ()
    #: True if every point is tracked independently of the others (the result of a point does
    #: not depend on which other points share its step). The pipeline then tracks the points
    #: in fixed-size chunks, one step per chunk, and may spread the chunks over worker
    #: processes, which import the algorithm's module to find it in the registry.
    parallel: bool = False
    #: The name of the parameter that sets the window size (the one :meth:`window_size` reads,
    #: an integer with ``low``/``high``), or None. It lets the window-size search
    #: (:mod:`app.core.size_search`) try other sizes.
    size_param: Optional[str] = None

    @property
    def settings_section(self) -> str:
        """The settings.json section holding the user's saved defaults for this algorithm."""
        return f"tracker_{self.id}"

    @property
    def defaults(self) -> dict:
        return {param.name: param.default for param in self.params}

    def validate(self, values) -> dict:
        """Merge acceptable ``values`` over the defaults. Invalid entries fall back to their
        default and unknown keys are dropped, so bad persisted settings never break startup;
        the session rejects them for scripts instead."""
        values = values if isinstance(values, dict) else {}
        result = self.defaults
        for param in self.params:
            if param.name in values:
                try:
                    result[param.name] = param.coerce(values[param.name])
                except ValueError:
                    pass
        return result

    def checked(self, params) -> dict:
        """``params`` coerced to the schema; ValueError if any is missing or invalid (the strict
        check a :meth:`start_pass` typically begins with)."""
        missing = [param.name for param in self.params
                   if param.name not in params and not param.optional]
        if missing:
            raise ValueError(f"Missing {self.label or self.id} parameter(s): {', '.join(missing)}")
        return {param.name: param.coerce(params.get(param.name, param.default))
                for param in self.params}

    def error_kind(self, params: dict) -> str:
        """What the step's ``err`` values mean with ``params`` (one of :data:`ERROR_KINDS`)."""
        return "unknown"

    def window_size(self, params: dict) -> int:
        """Side (px) of the local window around each point, drawn by the canvas; 0 for none."""
        return 0

    def start_pass(self, params: dict) -> Step:
        """Check ``params`` strictly (ValueError) and return the :data:`Step` for one pass.

        Called once per pass (forward, then backward) and, for a :attr:`parallel` algorithm,
        per chunk of points, so a stateful algorithm can keep per-pass state, e.g. the seed
        frame captured on the first call, in the returned step."""
        raise NotImplementedError

    def prepare_steps(self, steps, prev_gray, cur_gray, points, alive) -> None:
        """Optional hook of a :attr:`parallel` algorithm, called before each frame transition
        with the steps of all chunks tracked in this process and what each is about to be
        called with (``points[i]``, ``alive[i]`` for ``steps[i]``). An algorithm can do work
        here that is cheaper once for all chunks than once per chunk (e.g. something that
        processes the whole frame) and leave the outcome in the steps. It must not change any
        point's result, and a step must also work when this was not called."""

    def start_recovery(self, params: dict, gray, points) -> Optional["Matcher"]:
        """A :class:`Matcher` of ``points`` ((P, 2), on ``gray``, a pass's first frame) for
        finding lost points again, or None when ``params`` do not ask for it or the algorithm
        cannot match against one fixed frame. It must accept exactly the matches the
        algorithm's own step would (same criterion, same thresholds)."""
        return None


_registry: Dict[str, TrackingAlgorithm] = {}


def register(algorithm: TrackingAlgorithm, *, replace: bool = False) -> TrackingAlgorithm:
    """Make ``algorithm`` selectable; ``replace`` swaps in a new version under the same id."""
    if not isinstance(algorithm, TrackingAlgorithm):
        raise TypeError("Tracking algorithms must subclass TrackingAlgorithm")
    if not isinstance(algorithm.id, str) or not algorithm.id.isidentifier():
        raise ValueError("A tracking algorithm id must be a Python identifier")
    if algorithm.id in _registry and not replace:
        raise ValueError(f"Tracking algorithm {algorithm.id!r} is already registered")
    names = [param.name for param in algorithm.params]
    if len(set(names)) != len(names) or _RESERVED_PARAMS & set(names):
        raise ValueError(f"Tracking algorithm {algorithm.id!r} has duplicate or reserved parameter names")
    for param in algorithm.params:
        param.coerce(param.default)  # a default outside its own range is a programming error
    _registry[algorithm.id] = algorithm
    return algorithm


def unregister(method: str) -> None:
    """Remove a registered algorithm (the built-in default cannot be removed)."""
    if method == DEFAULT_METHOD:
        raise ValueError("The default tracking algorithm cannot be unregistered")
    _registry.pop(method, None)


def get(method: str) -> TrackingAlgorithm:
    """The registered algorithm ``method``; ValueError listing the available ones otherwise."""
    try:
        return _registry[method]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown tracking method {method!r}. Available: {', '.join(_registry)}"
        ) from None


def is_registered(method) -> bool:
    return isinstance(method, str) and method in _registry


def available() -> List[TrackingAlgorithm]:
    """The registered algorithms, in registration order (the default first)."""
    return list(_registry.values())
