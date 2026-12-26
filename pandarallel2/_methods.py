"""The parallel versions of the pandas methods.

pandas stays in charge. It decides what the user's function sees, and what becomes of the results: once
the workers have results, pandas runs its own method here with a stand-in that hands them out.
"""

import contextlib
import copy
import functools
import inspect
import itertools
import os
import sys
from array import array

import numpy as np
import pandas as pd

from pandarallel2 import _pool
from pandarallel2._pack import SeriesBlock, join, unpack

TASKS_PER_WORKER = 16  # more, smaller tasks share uneven work better


def in_parallel(cls, name, method):
    """The parallel version of a pandas method. method does the work, or returns NotImplemented if pandas should."""

    @functools.wraps(getattr(cls, name))
    def parallel(self, *given, **named):
        call = Call(getattr(self, name), given, named)
        if (
            callable(call.function)
            and not isinstance(call.function, np.ufunc)
            and _pool.Settings.nb_workers > 1
            and _pool.IN_WORKER not in os.environ
            and not getattr(sys, "frozen", False)  # there, sys.executable is the user's program and not Python
        ):
            answer = method(self, call)
            if answer is not NotImplemented:
                return answer
        return call.original(*given, **named)

    return parallel


class Call:
    """One call of a pandas method: the user's function, its arguments, and pandas' own options."""

    def __init__(self, original, given, named):
        bound = inspect.signature(original).bind(*given, **named)
        bound.apply_defaults()
        self.original, self.options = original, dict(bound.arguments)
        self.function = self.options.pop("func")
        self.args = self.options.pop("args", None) or ()
        self.kwargs = self.options.pop("kwargs", None) or {}

    def run(self, length, task, table=None):
        """Cut range(length) into pieces, give task(start, stop) of each to a worker, and yield (results, error)."""
        workers = _pool.Settings.nb_workers
        count = workers * TASKS_PER_WORKER
        if table is not None:
            # pandas keeps each column of its newer types separately, so small pieces of a wide table are slow to send.
            separate = sum(isinstance(kind, pd.api.extensions.ExtensionDtype) for kind in table.dtypes)
            count = max(workers, min(count, 10_000 // (separate + 1)))
        count = min(length, count)
        pieces = list(itertools.pairwise(length * i // count for i in range(count + 1)))
        tasks = [task(start, stop) for start, stop in pieces]
        return _pool.run(self.function, self.args, self.kwargs, tasks, [stop - start for start, stop in pieces])

    def replay(self, finished):
        """Let pandas run its own method on results that are already there."""
        results, error = iter(()), None
        wrong_count = RuntimeError("pandas called the function an unexpected number of times. Please report this bug.")

        def next_result(*_args, **_kwargs):
            nonlocal results, error
            while True:
                for result in results:
                    return result
                if error is not None:
                    raise error
                packed, error = next(finished, ([], wrong_count))
                results = iter(unpack(packed))

        with contextlib.closing(finished):
            answer = self.original(next_result, **self.options)
            for _ in itertools.chain(results, finished):
                raise wrong_count
        return answer


# DataFrame.apply


def each_row_or_column(frame, call):
    axis = {0: 0, "index": 0, "rows": 0, 1: 1, "columns": 1}.get(call.options["axis"])
    if (
        axis is None
        or 0 in frame.shape
        or call.options["engine"] not in (None, "python")
        or not call.options["by_row"]
        or call.options["result_type"] not in (None, "expand", "reduce")
    ):
        return NotImplemented
    if call.options["raw"]:
        lines = frame.values if axis else frame.values.T
        return call.replay(call.run(len(lines), lambda a, b: (_arrays, lines[a:b], lines.flags.writeable)))
    if axis == 0:
        return call.replay(call.run(frame.shape[1], lambda a, b: (_series, frame.iloc[:, a:b], 0)))
    rows = _convert_nested(frame)
    finished = call.run(len(frame), lambda a, b: (_series, rows.iloc[a:b], 1), rows)
    return _join_rows(frame, call, finished) if type(frame) is pd.DataFrame else call.replay(finished)


def _convert_nested(frame):
    """Turn a table with pyarrow lists or structs into Python objects, if pandas would do that to show its rows.

    One missing number in such a column makes pandas show all its numbers as floats, so a worker, which has only some
    of the rows, could not do it.
    """
    nested = any(isinstance(kind, pd.ArrowDtype) and kind.pyarrow_dtype.num_fields for kind in frame.dtypes)
    return frame.astype(object) if nested and frame.iloc[0].dtype == object else frame


def _series(function, frame, axis):
    frame.apply(function, axis=axis)


def _arrays(function, lines, writeable):
    lines.flags.writeable = writeable
    for line in lines:
        function(line)


def _join_rows(frame, call, finished):
    """Build the usual results directly. pandas would walk through all rows again, and that takes time."""
    answers = []
    with contextlib.closing(finished):
        for packed, error in finished:
            if error is not None:
                raise error
            answers.append(packed)
    first, result = answers[0], None
    if isinstance(first, SeriesBlock):
        if all(map(first.fits, answers)):
            result = join(answers, frame.index)
    elif pd.api.types.is_scalar(first[0]):
        result = pd.Series(list(itertools.chain.from_iterable(map(unpack, answers))), frame.index)
    if result is None:
        return call.replay((packed, None) for packed in answers)
    return result.__finalize__(frame, method="apply")


# DataFrame.map, Series.map and Series.apply


def each_value(_, call):
    if call.options.get("engine") is not None or not call.options.get("by_row", True):
        return NotImplemented
    values = []
    try:
        call.original(values.append, **call.options)  # pandas shows us the values
    except Exception:
        return NotImplemented  # sparse data cannot be recorded like this
    if len(values) < 2:
        return NotImplemented
    return call.replay(call.run(len(values), lambda a, b: (_values, values[a:b])))


def _values(function, values):
    for value in values:
        function(value)


# DataFrame.groupby(...).apply and Series.groupby(...).apply


def each_group(groupby, call):
    data, names, sizes, columns = groupby.obj, [], [], None
    if data.ndim == 2 and not data.columns.is_unique:
        return NotImplemented

    def look(group):
        nonlocal columns
        names.append(group.name)
        sizes.append(len(group))
        if group.ndim == 2:
            columns = group.columns

    call.original(look, **call.options)
    if len(sizes) < 2:
        return NotImplemented
    if columns is not None:
        data = data.iloc[:, data.columns.get_indexer(columns)].set_axis(columns, axis=1)
    edges = np.cumsum([0, *sizes])
    order = np.argsort(groupby.ngroup().to_numpy(), kind="stable")[: edges[-1]]  # rows without a group are last
    data = data.take(order)

    def task(a, b):
        return _groups, data.iloc[edges[a] : edges[b]], edges[a : b + 1] - edges[a], names[a:b]

    return call.replay(call.run(len(sizes), task, data if data.ndim == 2 else None))


def _groups(function, data, edges, names):
    for name, start, stop in zip(names, edges, edges[1:]):
        group = data.iloc[start:stop]
        object.__setattr__(group, "name", name)  # the way pandas does it
        function(group)


# rolling(...).apply and expanding(...).apply


def each_window(windows, call):
    # pandas runs one step that calls the function for every window of a column. We put our own in its place.
    # If a later pandas no longer has this step, it does not see ours, and does everything itself.
    pandas_step = getattr(windows, "_generate_cython_apply_func", None)

    def our_step(_args, _kwargs, raw, _function):
        def run_column(values, begin, end, min_periods, **_):
            # One window over everything makes pandas show us the whole column the way it shows windows.
            shown = []
            everything = np.array([0]), np.array([len(values)])
            pandas_step((), {}, raw, lambda column: shown.append(column) or 0.0)(values, *everything, 0)
            column = shown[0] if raw else shown[0].iloc

            # Like pandas, skip windows that hold too few numbers.
            end = np.maximum(begin, end)
            count = np.concatenate([[0], np.isfinite(values).cumsum()])
            called = np.flatnonzero(count[end] - count[begin] >= min_periods)

            def task(a, b):
                starts, stops = begin[called[a:b]], end[called[a:b]]
                low = starts.min()
                return _windows, column[low : stops.max()], starts - low, stops - low

            output, done = np.full(len(begin), np.nan), 0
            if len(called):
                with contextlib.closing(call.run(len(called), task)) as finished:
                    for packed, error in finished:
                        numbers = array("d", unpack(packed))  # takes exactly what pandas takes
                        output[called[done : done + len(numbers)]] = numbers
                        done += len(numbers)
                        if error is not None:
                            raise error
            return output

        return run_column

    windows = copy.copy(windows)
    windows._generate_cython_apply_func = our_step
    return windows.apply(call.function, args=call.args, kwargs=call.kwargs, **call.options)


def _windows(function, column, starts, stops):
    column = column if isinstance(column, np.ndarray) else column.iloc
    for start, stop in zip(starts, stops):
        function(column[start:stop])
