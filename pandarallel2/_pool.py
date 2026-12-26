"""The worker processes, and handing work to them.

Each worker is a fresh Python program that reads tasks from one pipe and writes answers to another, and
one thread here looks after each worker. This avoids the usual freezes: a worker is not a copy of the
running program (a fork), no memory is shared, and when a worker dies its pipe closes, which wakes up
the thread that was waiting for it.
"""

import atexit
import collections
import contextlib
import os
import pickle
import queue
import subprocess
import sys
import threading
import time
import warnings

import cloudpickle
import numpy as np
import pandas as pd

IN_WORKER = "PANDARALLEL2_WORKER"
IDLE_SECONDS = 300  # after this long without work, a worker leaves and gives its memory back

# The pipes move to private file numbers first. After that, print() and programs started by the user's
# function can neither write into the answers nor wait for our tasks.
_START = """
import os, pickle, sys
tasks, answers = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)
sys.path[:] = pickle.load(tasks)
from pandarallel2._worker import main
main(tasks, answers)
"""

# All cores are busy already, so the math libraries inside a worker should not start more threads.
_ONE_THREAD_EACH = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"),
    "1",
)


class Settings:
    nb_workers = 1
    progress_bar = False


def _environment():
    return {**_ONE_THREAD_EACH, **os.environ, IN_WORKER: "1"}


class Worker:
    def __init__(self):
        self.process = subprocess.Popen(
            [sys.executable, *subprocess._args_from_interpreter_flags(), "-P", "-c", _START],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None if sys.__stderr__ else subprocess.DEVNULL,
            env=_environment(),
            # Ctrl+C then reaches only this program, which stops the workers itself.
            start_new_session=True,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        pickle.dump(sys.path, self.process.stdin)

    def ask(self, message, report=None):
        """Send a message and wait for the answer. If this fails in any way, the worker is stopped."""
        try:
            pickle.dump(message, self.process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
            self.process.stdin.flush()
            while isinstance(answer := pickle.load(self.process.stdout), int):
                report(answer)
            return answer
        except (EOFError, OSError, pickle.UnpicklingError):  # the worker is dying: wait to learn its exit code
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=5)
            self.stop()
            code = self.process.returncode
            hint = " The computer probably ran out of memory: try fewer workers." if code == -9 else ""
            raise RuntimeError(f"A worker process died (exit code {code}) while running your function.{hint}") from None
        except BaseException:
            self.stop()
            raise

    def stop(self):
        with contextlib.suppress(OSError), self.process:
            self.process.kill()


_idle = []


def shutdown():
    """Stop the workers that are waiting for the next call."""
    while _idle:
        _idle.pop().stop()


atexit.register(shutdown)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_idle.clear)  # they belong to the parent


def run(function, args, kwargs, tasks, sizes):
    """Yield (results, error) for each task, in order, while the workers compute.

    A task is a tuple (loop, *data); in the worker, loop(call, *data) calls the function once for each of
    its items. sizes says how many items each task has.
    """
    try:
        # Each warning filter is packed by itself, because loading one imports the module of its warning class.
        filters = [(entry[2].__module__, cloudpickle.dumps(entry)) for entry in warnings.filters]
        function = cloudpickle.dumps((function, args, kwargs, (pd.options.d, filters, np.geterr())))
    except Exception as error:
        error.add_note(
            "Your function, and everything it uses, is sent to other processes, and something here cannot be sent."
            " Create such things (open files, connections, locks) inside the function."
        )
        raise
    progress_bar = Settings.progress_bar
    introduction = {
        "function": function,
        "path": sys.path,
        "folder": os.getcwd(),
        "environment": _environment(),
        "progress": progress_bar,
        "idle": IDLE_SECONDS,
    }
    waiting = collections.deque(enumerate(tasks))
    events = queue.SimpleQueue()
    team, stopping = [None] * min(Settings.nb_workers, len(tasks)), False

    def introduce(worker, seat):
        team[seat] = worker
        if stopping:
            worker.stop()
        return worker.ask(introduction)

    def hire(seat):
        while True:
            try:
                worker = _idle.pop()
            except IndexError:
                worker = Worker()
                introduce(worker, seat)
                return worker
            with contextlib.suppress(RuntimeError):  # it left when nobody needed it
                if introduce(worker, seat) == "ready":
                    return worker
                worker.stop()

    def look_after_a_worker(seat):
        worker = None
        while True:
            try:
                number, task = waiting.popleft()
            except IndexError:
                return
            try:
                worker = worker or hire(seat)
                answer = worker.ask(cloudpickle.dumps(task), lambda count: events.put((number, count)))
                results, error = cloudpickle.loads(answer)
            except BaseException as problem:
                results, error = [], problem
            if error is not None:
                waiting.clear()  # like pandas, do not go on after an error
            events.put((number, (results, error)))

    threads = [threading.Thread(target=look_after_a_worker, args=(seat,), daemon=True) for seat in range(len(team))]
    answers, done = {}, [0] * len(tasks)
    try:
        for thread in threads:
            thread.start()
        for number in range(len(tasks)):
            while number not in answers:
                # Without a time limit, Windows would not let Ctrl+C through.
                with contextlib.suppress(queue.Empty):
                    key, answer = events.get(timeout=0.1)
                    if isinstance(answer, int):
                        done[key] = answer
                    else:
                        done[key], answers[key] = sizes[key], answer
                    if progress_bar:
                        _draw(sum(done), sum(sizes))
            yield answers.pop(number)
    finally:
        if progress_bar:
            print(file=sys.stderr)
        waiting.clear()
        # After an error, workers that finish their task right away can be kept. The others must be stopped.
        patience = time.monotonic() + 0.3
        for thread in threads:
            if thread.is_alive():
                thread.join(max(0, patience - time.monotonic()))
        stopping = True
        for thread, worker in zip(threads, team):
            if thread.is_alive():
                if worker:
                    worker.stop()
                thread.join()
        _idle.extend(worker for worker in team if worker and worker.process.returncode is None)


def _draw(done, total):
    share = done / total
    print(f"\r[{'#' * int(30 * share):<30}] {share:4.0%} {done}/{total}", end="", file=sys.stderr, flush=True)
