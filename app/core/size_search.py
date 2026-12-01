"""Finding a good window size for a tracker on a few probe points (Qt-free).

Why not minimize a cost function: survival (the share of probe positions a tracker keeps) rises
with the window and levels off, and the forward-backward error falls and levels off (with plain
Lucas-Kanade on deforming material it can rise again). What a large window costs is not in
either number: it averages the local deformation (spatial resolution) and takes longer. A
minimizer of any blend of the two therefore drifts to large windows or wanders on the plateau,
and with a few dozen probes both curves are noisy and step-wise, so neither ``fmin``
(Nelder-Mead) nor a golden-section search has the smooth single minimum it needs.

The rule here follows what subset-size studies in DIC recommend, **the smallest window that is
about as good as the best ones**, with "good" weighing both numbers alike. For every size tried
(:func:`decide`):

* its *survival* is the share of probe positions with a valid position over the forward pass
  (recovered positions count),
* its *error* is the median forward-backward error of the probes, over the probes that every
  size which does not lose many of them tracks, so a small window cannot look precise by losing
  the hard points,
* both are judged by their *trend* over the sizes, the running median of each size and its two
  neighbours: with a few dozen probes a single size can keep a few more or fewer probes by
  chance (a probe just passing the correlation limit under a reflection), and one lucky size
  must not set the bar,
* its *score* is how far it is from the best survival and from the best error of all sizes,
  whichever is further, in units of the tolerances: ``survival_tolerance`` (a share of the
  positions, at least one probe's worth, since a single probe is not significant) and
  ``error_tolerance`` (relative, at least :data:`ERROR_FLOOR` px). A size with a score up to 1 is
  *acceptable*: close to the best on both counts. When the best survival and the best error lie
  at different sizes and no size is within the tolerances on both, the bar rises to the lowest
  score (the best compromise) and the search says so. Neither number can decide alone.

The recommendation is the smallest acceptable size (a smaller window resolves local
deformation better and is faster). :func:`search` finds it with few runs: a
coarse scan of :data:`INITIAL_TRIALS` sizes spaced evenly on a log scale between the limits,
then a bisection between the recommended size and the next smaller one tried, since
acceptability behaves like a threshold in the size. Each size costs one probe run
(:func:`app.core.probe.run_probe`); runs already made can be handed in (``known``).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from app.core import trackers
from app.core.result import TrackerResult

DEFAULT_SURVIVAL_TOLERANCE = 0.05  # share of probe positions below the best that is accepted
DEFAULT_ERROR_TOLERANCE = 0.25  # relative forward-backward error above the best that is accepted
ERROR_FLOOR = 0.002  # px: differences in FB error below this are noise, never a reason
INITIAL_TRIALS = 7
MAX_REFINEMENTS = 6
MIN_COMMON_SHARE = 0.25  # the common probes must be at least this share (and 3) to be used


class SizeSearchError(ValueError):
    """The window size of this algorithm cannot be searched (no size parameter, bad limits)."""


def size_param(method: str):
    """The :class:`~app.core.trackers.Param` that sets the window size of algorithm ``method``,
    or None when it has none."""
    algorithm = trackers.get(method)
    name = getattr(algorithm, "size_param", None)
    return next((param for param in algorithm.params if param.name == name), None) if name else None


def allowed_values(param, low: Optional[int] = None, high: Optional[int] = None) -> list:
    """The values ``param`` can take (its range and step) within ``low..high``."""
    step = int(param.step or 1)
    values = range(int(param.low), int(param.high) + 1, max(1, step))
    lo = int(param.low) if low is None else low
    hi = int(param.high) if high is None else high
    return [int(v) for v in values if lo <= v <= hi]


def _snap(values: Sequence[int], target: float) -> int:
    return int(min(values, key=lambda v: (abs(v - target), v)))


def default_range(param, current: int) -> Tuple[int, int]:
    """Search limits around the ``current`` value: from about 0.4x to 2.5x of it, within the
    parameter's range and with at least five sizes to try."""
    values = allowed_values(param)
    low, high = _snap(values, current * 0.4), _snap(values, current * 2.5)
    while len([v for v in values if low <= v <= high]) < 5 and (low > values[0] or high < values[-1]):
        index_low, index_high = values.index(low), values.index(high)
        low, high = values[max(0, index_low - 1)], values[min(len(values) - 1, index_high + 1)]
    return low, high


def initial_values(values: Sequence[int], count: int = INITIAL_TRIALS, include=()) -> list:
    """About ``count`` of ``values`` spaced evenly on a log scale (both ends included), plus the
    values of ``include`` that lie among them."""
    values = sorted(values)
    if len(values) <= count:
        chosen = set(values)
    else:
        targets = np.geomspace(max(values[0], 1), values[-1], count)
        chosen = {_snap(values, t) for t in targets} | {values[0], values[-1]}
    chosen |= {int(v) for v in include if int(v) in values}
    return sorted(chosen)


@dataclass(frozen=True)
class SizeTrial:
    """One window size tried on the probes."""

    value: int  # of the size parameter
    window: int  # side of the window, px
    survival: float  # share of probe positions with a valid position (forward pass)
    reach_last: int  # probes with a valid position on the last frame
    n_points: int
    error: float  # median forward-backward error, px, as compared (see decide); NaN: none
    seconds: float  # how long tracking the probes took
    acceptable: bool = False
    survival_trend: float = float("nan")  # what is judged: the running medians (see decide)
    error_trend: float = float("nan")
    score: float = float("nan")  # distance from the best on both counts, in tolerances


@dataclass(frozen=True)
class SizeSearch:
    """The window sizes tried and the one recommended (see the module docstring)."""

    method: str
    param: str  # the size parameter's name
    label: str  # and its label
    params: dict = field(repr=False)  # the other parameters the probes were tracked with
    trials: Tuple[SizeTrial, ...]
    best: int  # the recommended value of the size parameter
    survival_star: float  # the best survival (trend)
    error_star: float  # the best error (trend)
    survival_limit: float  # the lowest survival accepted
    error_limit: float  # the largest error accepted
    bar: float  # the score accepted: 1, or more when no size is within the tolerances on both
    survival_tolerance: float
    error_tolerance: float
    low: int  # the limits searched
    high: int
    explanation: str
    notes: Tuple[str, ...] = ()
    results: Dict[int, TrackerResult] = field(default_factory=dict, repr=False, compare=False)

    def trial(self, value: int) -> Optional[SizeTrial]:
        return next((t for t in self.trials if t.value == value), None)

    @property
    def best_trial(self) -> SizeTrial:
        return self.trial(self.best)

    def params_for(self, value: int) -> dict:
        """The full parameters of size ``value``."""
        return dict(self.params, **{self.param: int(value)})


def _survival(result: TrackerResult) -> float:
    return float(result.status_fw.astype(bool).mean())


def _trend(values) -> np.ndarray:
    """Running median of each value and its neighbours (NaN ignored; at the ends the mean of
    the two there are)."""
    values = np.asarray(values, dtype=np.float64)
    trend = np.empty_like(values)
    for i in range(len(values)):
        window = values[max(0, i - 1):i + 2]
        window = window[np.isfinite(window)]
        trend[i] = float(np.median(window)) if window.size else np.nan
    return trend


def decide(results: Dict[int, Tuple[TrackerResult, float]], survival_tolerance: float,
           error_tolerance: float) -> dict:
    """Compare the sizes tried (``{value: (result, seconds)}``, results of the same probes).

    Returns a dict with, per value, ``survival`` / ``error`` (as measured) and
    ``survival_trend`` / ``error_trend`` / ``score`` / ``acceptable`` (as judged), and ``best``
    (the recommended value), ``survival_star``, ``error_star``, ``bar`` (the score accepted),
    ``survival_limit`` and ``error_limit`` (what that bar means for each number)."""
    if not results:
        raise ValueError("No window sizes were tried")
    values = sorted(results)
    survival = {v: _survival(results[v][0]) for v in values}
    survival_trend = dict(zip(values, _trend([survival[v] for v in values])))
    survival_star = max(survival_trend.values())
    # One probe more or less is not significant: never ask for more than that.
    n_points = max(1, results[values[0]][0].n_points)
    survival_unit = max(survival_tolerance, 1.0 / n_points)
    survival_score = {v: (survival_star - survival_trend[v]) / survival_unit for v in values}

    # The error over the probes that every size not losing many of them tracks: a size that
    # loses the hard probes must not look precise for it.
    fb = {v: np.asarray(results[v][0].fb_mean_error, dtype=np.float64) for v in values}
    n = len(fb[values[0]])
    competitive = [v for v in values if survival_score[v] <= 3.0] or values
    common = np.logical_and.reduce([np.isfinite(fb[v]) for v in competitive])
    use_common = common.sum() >= max(3, MIN_COMMON_SHARE * n)
    errors = {}
    for v in values:
        rows = fb[v][common] if use_common else fb[v]
        rows = rows[np.isfinite(rows)]
        errors[v] = float(np.median(rows)) if rows.size else float("nan")
    error_trend = dict(zip(values, _trend([errors[v] for v in values])))
    finite = [error_trend[v] for v in values if np.isfinite(error_trend[v])]
    error_star = min(finite) if finite else float("nan")
    error_unit = max(error_star * error_tolerance, ERROR_FLOOR) if finite else float("nan")

    score = {}
    for v in values:
        if not finite:
            error_score = 0.0
        elif np.isfinite(error_trend[v]):
            error_score = max(0.0, error_trend[v] - error_star) / error_unit
        else:
            error_score = np.inf
        score[v] = max(survival_score[v], error_score)
    bar = max(1.0, min(score.values()))
    acceptable = {v: score[v] <= bar + 1e-9 for v in values}
    return dict(survival=survival, error=errors, survival_trend=survival_trend,
                error_trend=error_trend, score=score, acceptable=acceptable,
                best=min(v for v in values if acceptable[v]), survival_star=survival_star,
                error_star=error_star, bar=bar,
                survival_limit=survival_star - bar * survival_unit,
                error_limit=error_star + bar * error_unit if finite else float("nan"))


def summarize(method: str, params: dict, results: Dict[int, Tuple[TrackerResult, float]], *,
              survival_tolerance: float = DEFAULT_SURVIVAL_TOLERANCE,
              error_tolerance: float = DEFAULT_ERROR_TOLERANCE, low: Optional[int] = None,
              high: Optional[int] = None) -> SizeSearch:
    """The :class:`SizeSearch` of the sizes tried so far (``{value: (result, seconds)}``; only
    those within ``low..high`` when given)."""
    param = size_param(method)
    if param is None:
        raise SizeSearchError(f"{trackers.get(method).label or method} has no window size to search")
    algorithm = trackers.get(method)
    results = {int(v): r for v, r in results.items()
               if (low is None or v >= low) and (high is None or v <= high)}
    verdict = decide(results, survival_tolerance, error_tolerance)
    best, s_star, e_star = verdict["best"], verdict["survival_star"], verdict["error_star"]
    values = sorted(results)
    low = values[0] if low is None else int(low)
    high = values[-1] if high is None else int(high)
    trials = []
    for v in values:
        result, seconds = results[v]
        trials.append(SizeTrial(
            value=v, window=int(algorithm.window_size(dict(params, **{param.name: v}))),
            survival=verdict["survival"][v],
            reach_last=int(result.status_fw[-1].astype(bool).sum()), n_points=result.n_points,
            error=verdict["error"][v], seconds=float(seconds),
            acceptable=bool(verdict["acceptable"][v]),
            survival_trend=float(verdict["survival_trend"][v]),
            error_trend=float(verdict["error_trend"][v]), score=float(verdict["score"][v])))
    trials = tuple(trials)
    chosen = next(t for t in trials if t.value == best)
    label = param.label or param.name
    explanation, notes = _explain(label, chosen, trials, s_star, e_star, verdict["bar"], low,
                                  high, param)
    return SizeSearch(
        method=method, param=param.name, label=label,
        params={k: v for k, v in params.items() if k != param.name}, trials=trials, best=best,
        survival_star=s_star, error_star=e_star, survival_limit=verdict["survival_limit"],
        error_limit=verdict["error_limit"], bar=verdict["bar"],
        survival_tolerance=survival_tolerance, error_tolerance=error_tolerance, low=low,
        high=high, explanation=explanation, notes=tuple(notes),
        results={v: results[v][0] for v in values})


def _px(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.2g} px" if value < 0.01 else f"{value:.3g} px"


def _explain(label, chosen: SizeTrial, trials, s_star, e_star, bar, low, high, param):
    best_survival = max(trials, key=lambda t: (t.survival_trend, -t.value))
    best_error = min((t for t in trials if np.isfinite(t.error_trend)),
                     key=lambda t: (t.error_trend, t.value), default=None)
    explanation = (f"{label} {chosen.value} (a {chosen.window} px window) is the smallest size "
                   f"close to the best on both counts: it keeps {chosen.survival_trend:.0%} of "
                   f"the probe positions (most: {s_star:.0%}, at {best_survival.value})")
    if best_error is not None:
        explanation += (f" with a median forward–backward error of {_px(chosen.error_trend)} "
                        f"(least: {_px(e_star)}, at {best_error.value})")
    explanation += (". Both are trends over neighbouring sizes; this size alone measured "
                    f"{chosen.survival:.0%} and {_px(chosen.error)}.")
    if any(t.value > chosen.value for t in trials):
        explanation += (" Larger windows gain little here and average more of the local "
                        "deformation; they also take longer.")
    notes = []
    if bar > 1.0 + 1e-9:
        notes.append(f"No size is within the tolerances on both counts: the sizes that keep "
                     f"the most probes are not the most precise ones. {chosen.value} is the best "
                     f"compromise ({bar:.1f}× the tolerances away from the best); widen a "
                     f"tolerance to favour one of them.")
    values = [t.value for t in trials]
    if chosen.value == max(values) and chosen.value >= high:
        notes.append("The largest size tried is the first good one: a larger maximum may keep "
                     "still more probes.")
    if chosen.value == min(values) and chosen.value <= low and low > int(param.low):
        notes.append("Even the smallest size tried is good enough: a smaller minimum may do as "
                     "well with finer detail.")
    if s_star < 0.5:
        notes.append("Even the best size keeps fewer than half of the probe positions: the "
                     "window size is not what loses them (the probe map shows where and why).")
    if chosen.n_points < 16:
        notes.append(f"Only {chosen.n_points} probes: more probes give a steadier answer.")
    return explanation, notes


class Cancelled(Exception):
    """The evaluation asked to stop."""


def search(evaluate: Callable[[int], Optional[Tuple[TrackerResult, float]]], method: str,
           params: dict, low: int, high: int, *,
           survival_tolerance: float = DEFAULT_SURVIVAL_TOLERANCE,
           error_tolerance: float = DEFAULT_ERROR_TOLERANCE, known=None,
           started: Optional[Callable[[int, int, int], None]] = None) -> Optional[SizeSearch]:
    """Find the smallest good window size of ``method`` between ``low`` and ``high`` (values
    of its size parameter; ``params`` are the other parameters).

    ``evaluate(value)`` tracks the probes with that size and returns ``(result, seconds)``, or
    None to cancel (then None is returned). ``known`` (``{value: (result, seconds)}``) are runs
    already made with these probes and parameters. ``started(number, estimate, value)`` is
    called before each new run (``number`` from 0, ``estimate`` the expected count)."""
    param = size_param(method)
    if param is None:
        raise SizeSearchError(f"{trackers.get(method).label or method} has no window size to search")
    check_limits(param, low, high)
    check_tolerances(survival_tolerance, error_tolerance)
    values = allowed_values(param, low, high)
    current = params.get(param.name)
    results = {int(v): r for v, r in (known or {}).items() if int(v) in values}
    plan = initial_values(values, include=[current] if isinstance(current, int) else ())
    estimate = len([v for v in plan if v not in results]) + int(np.ceil(np.log2(max(2, len(values) / len(plan)))))
    counter = [0]

    def run(value: int) -> None:
        if value in results:
            return
        if started is not None:
            started(counter[0], max(estimate, counter[0] + 1), value)
        counter[0] += 1
        outcome = evaluate(value)
        if outcome is None:
            raise Cancelled
        results[value] = outcome

    try:
        for value in plan:
            run(value)
        for _ in range(MAX_REFINEMENTS):
            best = decide(results, survival_tolerance, error_tolerance)["best"]
            below = [v for v in results if v < best]
            if not below:
                break
            lower = max(below)
            i_low, i_high = values.index(lower), values.index(best)
            if i_high - i_low <= 1:
                break
            run(values[(i_low + i_high) // 2])
    except Cancelled:
        return None
    return summarize(method, params, results, survival_tolerance=survival_tolerance,
                     error_tolerance=error_tolerance, low=low, high=high)


def check_limits(param, low, high) -> None:
    for name, value in (("low", low), ("high", high)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise SizeSearchError(f"{name} must be an integer value of {param.name}")
    if not param.low <= low < high <= param.high:
        raise SizeSearchError(f"The limits must satisfy {int(param.low)} <= low < high <= "
                              f"{int(param.high)} (got {low} and {high})")
    if len(allowed_values(param, low, high)) < 3:
        raise SizeSearchError(f"Give {param.name} limits with at least three values between them")


def check_tolerances(survival_tolerance, error_tolerance) -> None:
    for name, value in (("survival_tolerance", survival_tolerance),
                        ("error_tolerance", error_tolerance)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise SizeSearchError(f"{name} must be a number from 0 to 1")
