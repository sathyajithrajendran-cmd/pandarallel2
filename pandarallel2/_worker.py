"""What runs inside a worker process."""

import contextlib
import os
import pickle
import queue
import site
import sys
import threading
import time
import traceback
import warnings

import cloudpickle
import numpy as np
import pandas as pd

from pandarallel2 import pandarallel
from pandarallel2._pack import pack

# Python and installed packages live here. Checking all their files for edits on every call would be slow.
INSTALLED = tuple(os.path.join(folder, "") for folder in (sys.prefix, sys.base_prefix, site.getusersitepackages()))


def main(tasks, answers):
    born, idle = time.time(), None
    sys.stdout = sys.stderr
    pandarallel.initialize()  # so that a parallel_* call inside the user's function works (it runs right here)
    inbox = queue.SimpleQueue()
    threading.Thread(target=_listen, args=(tasks, inbox), daemon=True).start()

    def send(answer):
        pickle.dump(answer, answers, protocol=pickle.HIGHEST_PROTOCOL)
        answers.flush()

    while True:
        try:
            message = inbox.get(timeout=idle)
        except queue.Empty:
            os._exit(0)

        if isinstance(message, dict):  # a new call begins
            sys.path[:] = message["path"]
            os.chdir(message["folder"])
            if message["environment"] != dict(os.environ):
                os.environ.clear()
                os.environ.update(message["environment"])
            idle, progress, payload, function = message["idle"], message["progress"], message["function"], None
            send("old" if _edited_since(born) else "ready")
            continue

        results, error, reported = [], None, time.monotonic()

        def call(item):
            nonlocal reported
            result = function(item, *args, **kwargs)
            if isinstance(result, pd.Series):
                # pandas shows every row through the same object, which may be what we got back.
                result = result.copy(deep=False)
            results.append(result)
            if progress and time.monotonic() - reported > 0.2:
                reported = time.monotonic()
                send(len(results))

        try:
            if function is None:
                function, args, kwargs, settings = cloudpickle.loads(payload)
                _use_settings(*settings)
            loop, *data = cloudpickle.loads(message)
            loop(call, *data)
        except BaseException as problem:
            error = _ready_to_travel(problem)
        try:
            answer = cloudpickle.dumps((pack(results), error))
        except Exception as problem:
            answer = cloudpickle.dumps(([], _ready_to_travel(problem)))
        send(answer)


def _listen(tasks, inbox):
    """Pass messages on, and leave at once when the main program is gone, even in the middle of work."""
    try:
        while True:
            inbox.put(pickle.load(tasks))
    finally:
        os._exit(0)


def _edited_since(moment):
    """True if a module of the user was edited since then, so that we may be using its old version."""
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if isinstance(file, str) and not file.startswith(INSTALLED):
            with contextlib.suppress(OSError):
                if os.path.getmtime(file) > moment:
                    return True
    return False


def _use_settings(options, filters, numpy_errors):
    """Take over the settings of the main program."""
    with warnings.catch_warnings(action="ignore"):  # the main program has shown them
        _use_options(options, pd.options.d)
    # Filters for packages that this function does not use are left out, so that they need not be imported here.
    filters = [cloudpickle.loads(entry) for module, entry in filters if module in sys.modules]
    if warnings.filters != filters:
        warnings.resetwarnings()
        warnings.filters.extend(filters)
    np.seterr(**numpy_errors)


def _use_options(options, mine, path=""):
    for name, value in options.items():
        if isinstance(value, dict):
            _use_options(value, mine.get(name, {}), f"{path}{name}.")
        elif name in mine and mine[name] != value:
            pd.set_option(path + name, value)


def _ready_to_travel(error):
    """The exception, or a stand-in if it cannot be sent, with the worker's traceback attached."""
    where = "".join(traceback.format_exception(error))
    try:
        cloudpickle.loads(cloudpickle.dumps(error))
    except Exception:
        error = RuntimeError(f"{type(error).__name__}: {error}")
    error.add_note(f"In the worker process:\n{where}")
    return error
