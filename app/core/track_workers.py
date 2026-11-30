"""Worker processes for the tracking pipeline (Qt-free).

:func:`track_chunks` and :func:`track_pass` spread the point chunks of a parallel algorithm
over worker processes and return exactly what the functions of the same name in
:mod:`app.core.tracking` return in one process. Processes, not threads: the per-point work is
numpy on small arrays, which holds the interpreter lock.

Every worker is a fresh ``python -m app.core.track_workers``: it reads one pickled job from its
standard input, decodes the frames itself, and writes pickled messages (progress, then the
result or an error) to its standard output. Workers are started per tracking run and never
import the caller's ``__main__`` module, so they cannot start a second GUI or re-run a user
script. Cancelling kills them; a worker whose parent is gone stops at its next frame.
"""
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import threading
import traceback
from typing import Optional

from app.core.image_sequence import ImageSequence

# Seconds between polls of the caller's progress callback (which keeps a GUI responsive and
# carries the cancel request) while no worker reports anything.
_POLL_SECONDS = 0.05
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Environment variables that set the thread count of the numeric libraries numpy may be built on.
_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class WorkersUnavailable(RuntimeError):
    """Worker processes cannot be used for this run (the caller tracks in-process instead)."""


def supports(sequence, algorithm) -> bool:
    """Whether workers can track ``sequence`` with ``algorithm`` at all: they decode plain image
    files themselves (pair sequences and other subclasses produce frames their own way) and
    find the algorithm by importing its module (one defined in a script cannot be imported)."""
    module = type(algorithm).__module__
    return type(sequence) is ImageSequence and bool(module) and module not in (
        "__main__", "__mp_main__", "builtins")


def _sequence_spec(sequence) -> dict:
    """What a worker needs to decode the same frames as ``sequence``."""
    return dict(paths=list(sequence.paths), float_scale=sequence._float_scale,
                frame_shape=sequence._frame_shape, signatures=sequence._file_signatures)


def _build_sequence(spec: dict) -> ImageSequence:
    sequence = ImageSequence(spec["paths"], cache_size=2)
    sequence._float_scale = spec["float_scale"]
    sequence._frame_shape = spec["frame_shape"]
    sequence._file_signatures = spec["signatures"]
    return sequence


def _python_executable() -> str:
    """The interpreter for workers: the console one, also when the GUI runs under pythonw."""
    executable = sys.executable
    if not executable:
        raise WorkersUnavailable("the Python interpreter path is unknown")
    folder, name = os.path.split(executable)
    if name.lower().startswith("pythonw"):
        console = os.path.join(folder, "python" + name[len("pythonw"):])
        if os.path.exists(console):
            return console
    return executable


def _start_worker(job: dict):
    """Start one worker on ``job``; returns ``(process, stderr file)``."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [_PROJECT_ROOT] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    # One worker per core is the parallelism. A threaded BLAS or OpenMP runtime would start a
    # full thread pool in every worker, and the pools then fight over the cores: with OpenBLAS
    # (numpy's macOS and Linux wheels) that made 7 workers ten times slower than one process.
    for name in _THREAD_VARIABLES:
        env[name] = "1"
    errors = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(
            [_python_executable(), "-m", "app.core.track_workers"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        errors.close()
        raise WorkersUnavailable(f"could not start a worker process ({exc})") from exc
    try:
        pickle.dump(job, process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        process.stdin.close()
    except OSError as exc:
        process.kill()
        process.wait()
        process.stdout.close()
        errors.close()
        raise WorkersUnavailable(f"a worker process did not accept its job ({exc})") from exc
    return process, errors


def _read_messages(index: int, stream, messages: "queue.Queue") -> None:
    """Reader thread: forward a worker's messages, then ``("eof",)`` when its output ends."""
    try:
        while True:
            messages.put((index, pickle.load(stream)))
    except Exception:  # EOFError at the normal end; anything else is a broken stream
        messages.put((index, ("eof",)))


def _stderr_tail(errors, limit: int = 2000) -> str:
    try:
        errors.seek(0)
        return errors.read().decode("utf-8", "replace").strip()[-limit:]
    except (OSError, ValueError):
        return ""


def track_chunks(sequence, reference_index: int, last_index: int, seed_chunks, algorithm,
                 params: dict, progress=None, processes: int = 2, normalized=None):
    """:func:`app.core.tracking.track_chunks` on up to ``processes`` worker processes.

    Returns the per-chunk ``(forward, backward)`` in chunk order, or None if
    ``progress(done, total)`` asked to cancel. The caller checks :func:`supports` first. Raises
    :class:`WorkersUnavailable` when the workers fail as processes (the caller then tracks
    in-process); an exception the tracking itself raised in a worker is re-raised.

    ``normalized`` (a :class:`~app.core.normalization.NormalizedFrames` of ``sequence``) makes
    the workers track its intensity-normalized frames: each rebuilds the view from the settings
    and the reference histogram, which gives the lookup tables of this process exactly.
    """
    steps = 2 * (last_index - reference_index)
    return _run(sequence, seed_chunks, None, algorithm, params, progress, processes, normalized,
                dict(reference_index=reference_index, last_index=last_index),
                steps=steps, total=steps, done0=0)


def track_pass(sequence, frame_order, seed_chunks, valid_chunks, algorithm, params: dict,
               progress=None, processes: int = 2, normalized=None, *, total=None, done0: int = 0):
    """:func:`app.core.tracking.track_pass` (one pass along ``frame_order``) on up to
    ``processes`` worker processes; see :func:`track_chunks`. Returns one
    :class:`~app.core.tracking.PassArrays` per chunk, in chunk order."""
    steps = len(frame_order) - 1
    return _run(sequence, seed_chunks, valid_chunks, algorithm, params, progress, processes,
                normalized, dict(frame_order=[int(index) for index in frame_order]),
                steps=steps, total=steps if total is None else total, done0=done0)


def _run(sequence, seed_chunks, valid_chunks, algorithm, params, progress, processes,
         normalized, task: dict, *, steps: int, total: int, done0: int):
    """Deal the chunks out to worker processes that each run ``task`` on theirs, and collect
    the per-chunk results in chunk order (None if cancelled). A worker reports ``steps``
    progress steps; the caller's ``progress`` gets ``(done0 + steps done, total)``."""
    spec = _sequence_spec(sequence)
    normalization = None if normalized is None else normalized.spec()
    module = type(algorithm).__module__
    count = max(1, min(int(processes), len(seed_chunks)))
    # Deal the chunks out in turn: neighbouring chunks (which tend to fail together, making
    # them cheap) land on different workers.
    groups = [list(range(g, len(seed_chunks), count)) for g in range(count)]
    workers, readers = [], []
    messages: "queue.Queue" = queue.Queue()
    try:
        for index, group in enumerate(groups):
            job = dict(task, sequence=spec, method=algorithm.id, module=module,
                       params=dict(params), chunks=[seed_chunks[c] for c in group],
                       valid=None if valid_chunks is None else [valid_chunks[c] for c in group],
                       normalization=normalization)
            workers.append(_start_worker(job))
            reader = threading.Thread(target=_read_messages, daemon=True,
                                      args=(index, workers[-1][0].stdout, messages))
            reader.start()
            readers.append(reader)

        done = [0] * count
        results = [None] * count
        pending = set(range(count))
        while pending:
            try:
                index, message = messages.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                message = None
            if message is not None:
                kind = message[0]
                if kind == "progress":
                    done[index] = message[1]
                elif kind == "result":
                    results[index] = message[1]
                    done[index] = steps
                    pending.discard(index)
                elif kind == "error":
                    _, exc, text = message
                    if isinstance(exc, Exception):
                        raise exc
                    raise RuntimeError(f"Tracking failed in a worker process:\n{text}")
                elif index in pending:  # "eof" without a result: the process died
                    process, errors = workers[index]
                    process.wait()
                    detail = _stderr_tail(errors)
                    raise WorkersUnavailable(
                        f"a worker process ended unexpectedly (exit code {process.returncode})"
                        + (f": {detail}" if detail else ""))
            if progress is not None and progress(done0 + sum(done) // count, total):
                return None
    finally:
        for process, errors in workers:
            if process.poll() is None:
                process.kill()
            process.wait()
        for reader in readers:
            reader.join(timeout=5)
        for process, errors in workers:
            process.stdout.close()
            errors.close()

    parts = [None] * len(seed_chunks)
    for group, group_parts in zip(groups, results):
        for chunk, arrays in zip(group, group_parts):
            parts[chunk] = arrays
    return parts


# ------------------------------------------------------------------------------- the worker
def _picklable(exc: BaseException) -> Optional[BaseException]:
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:
        return None


def main() -> int:
    """Entry point of a worker process (``python -m app.core.track_workers``)."""
    # The original standard output is the message channel; anything a library prints goes to
    # standard error instead, so it cannot corrupt the stream.
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def send(message) -> None:
        pickle.dump(message, channel, protocol=pickle.HIGHEST_PROTOCOL)
        channel.flush()

    try:
        job = pickle.load(sys.stdin.buffer)
    except Exception:
        return 2
    try:
        import importlib

        import cv2

        from app.core import trackers, tracking

        # One worker per core is the parallelism; OpenCV's own thread pool would only compete.
        cv2.setNumThreads(1)
        try:
            importlib.import_module(job["module"])
            algorithm = trackers.get(job["method"])
        except Exception as exc:
            raise WorkersUnavailable(
                f"tracking algorithm {job['method']!r} is not available in a worker "
                f"process ({exc})") from exc
        sequence = _build_sequence(job["sequence"])
        frames = sequence
        if job.get("normalization") is not None:
            from app.core.normalization import NormalizedFrames

            frames = NormalizedFrames.from_spec(sequence, job["normalization"])

        def progress(done, total):
            send(("progress", done))  # raises once the parent is gone, which ends this worker
            return False

        if "frame_order" in job:
            parts = tracking.track_pass(frames.load_gray, job["frame_order"], job["chunks"],
                                        job["valid"], algorithm, job["params"], progress)
        else:
            parts = tracking.track_chunks(frames.load_gray, job["reference_index"],
                                          job["last_index"], job["chunks"], algorithm,
                                          job["params"], progress)
        send(("result", parts))
    except BrokenPipeError:
        return 1
    except Exception as exc:
        try:
            send(("error", _picklable(exc), traceback.format_exc()))
        except Exception:
            return 1
    return 0


if __name__ == "__main__":
    # Run the importable module's main, so exceptions pickle under their importable name.
    from app.core.track_workers import main as _worker_main

    sys.exit(_worker_main())
