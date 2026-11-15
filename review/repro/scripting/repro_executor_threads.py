"""ScriptExecutor's LINE hook runs poll() (the GUI passes QApplication.processEvents) and raises
the Stop KeyboardInterrupt in whatever thread executes a line of user code -- including worker
threads a script starts (ThreadPoolExecutor.map over a function defined in the script)."""
import threading

from app.scripting.executor import ScriptExecutor

poll_threads = set()


def poll():
    poll_threads.add(threading.current_thread().name)


out = []
ex = ScriptExecutor({"__name__": "__main__"}, out.append, out.append, poll=poll, poll_interval=0.0)
source = '''
from concurrent.futures import ThreadPoolExecutor
import time

def work(i):
    total = 0
    for k in range(20000):
        total += k
    return total

with ThreadPoolExecutor(4, thread_name_prefix="worker") as pool:
    results = list(pool.map(work, range(8)))
'''
outcome = ex.run_source(source, "<script>")
print("ok:", outcome.ok)
print("threads that ran poll():", sorted(poll_threads))
print("poll ran off the main thread:", any(t != "MainThread" for t in poll_threads))
