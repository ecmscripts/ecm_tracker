"""Same as repro_executor_threads.py but with the GUI's real poll (QApplication.processEvents),
and a Stop requested while worker threads run user code: where does the KeyboardInterrupt land?"""
import os, tempfile, threading, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from app.scripting.executor import ScriptExecutor

app = QApplication([])
out = []
ex = ScriptExecutor({"__name__": "__main__"}, out.append, out.append,
                    poll=QApplication.processEvents, poll_interval=0.0)
# Stop is requested from a GUI timer (as the Stop button would) while the script runs.
QTimer.singleShot(200, ex.request_stop)
source = '''
import threading, time
stopped_in = []
def work():
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.5:
            pass
    except KeyboardInterrupt:
        stopped_in.append(threading.current_thread().name)
threads = [threading.Thread(target=work, name=f"worker{i}") for i in range(3)]
for t in threads: t.start()
for t in threads: t.join()
main_finished = True
'''
t0 = time.monotonic()
outcome = ex.run_source(source, "<script>")
print("run ok:", outcome.ok, "interrupted:", outcome.interrupted, f"elapsed {time.monotonic()-t0:.1f}s")
print("KeyboardInterrupt landed in:", ex.namespace.get("stopped_in"))
print("script ran to the end despite Stop:", ex.namespace.get("main_finished", False))
