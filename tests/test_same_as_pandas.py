"""Every parallel_* method must give exactly what pandas gives.

look() describes everything a function can see about its argument, so comparing looks checks
that a worker hands the function the same thing pandas hands it.
"""

import inspect
import os
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest
from helpers import ARROW, look, look_number, outcome, same
from pandas.api.indexers import FixedForwardWindowIndexer

from pandarallel2 import _methods, _pool

RANDOM = np.random.default_rng(0)
DATES = pd.date_range("2024-01-30", periods=40, freq="D", name="day")
ARROW_SERIES = {str(dtype): pd.Series(values * 10, dtype=dtype) for dtype, values in ARROW.items()}


def frames():
    floats = pd.DataFrame(RANDOM.random((40, 3)), columns=list("abc"))
    floats.iloc[3, 1] = np.nan
    floats.attrs["source"] = "test"
    mixed = pd.DataFrame(
        {"i": range(40), "f": floats["a"], "s": ["x", None] * 20, "b": [True, False] * 20, "d": DATES}
    )
    pairs = pd.MultiIndex.from_product([range(20), ["l", "r"]], names=["n", "side"])
    arrow = ARROW and {
        "pyarrow": pd.DataFrame(ARROW_SERIES),
        "pyarrow integers": pd.DataFrame({"a": range(40), "b": range(40, 0, -1)}, dtype="int64[pyarrow]"),
        "pyarrow lists": pd.DataFrame({name: ARROW_SERIES["list<item: int64>[pyarrow]"] for name in "ab"}),
        "pyarrow lists and sparse numbers": pd.DataFrame(
            {"a": ARROW_SERIES["list<item: int64>[pyarrow]"], "b": pd.arrays.SparseArray([0, 1] * 20), "c": range(40)}
        ),
    }
    return {
        "floats": floats,
        "integers": pd.DataFrame({"a": range(40), "b": range(40, 0, -1)}, index=pd.RangeIndex(10, 90, 2, name="n")),
        "mixed": mixed,
        "text": mixed[["s"]].assign(t="y"),
        "objects": pd.DataFrame({"a": ["x", 1, None, 2.5] * 10, "b": [[1], {}, (), "z"] * 10}, dtype=object),
        "nullable": pd.DataFrame({"a": pd.array([None] + [1] * 39, "Int64"), "b": pd.array([1.5] * 40, "Float64")}),
        "one nullable column": pd.DataFrame({"a": pd.array([None] + [1] * 39, "Int64")}),
        "categories": pd.DataFrame({"a": pd.Categorical(["x", "y"] * 20), "b": pd.Categorical(["y", "x"] * 20)}),
        "dates": pd.DataFrame({"a": DATES, "b": DATES[::-1]}, index=DATES),
        "dates with time zone": pd.DataFrame({"a": DATES.tz_localize("Asia/Kolkata"), "b": 1}),
        "repeated labels": pd.DataFrame(RANDOM.random((40, 3)), columns=list("aba"), index=[0, 1] * 20),
        "two-level labels": pd.DataFrame(RANDOM.random((40, 40)), index=pairs, columns=pairs),
        "one row": floats[:1],
        "one column": floats[["a"]],
        "no rows": floats[:0],
        "no columns": floats[[]],
        **arrow,
    }


FRAMES = frames()


def change(row):
    row.iloc[0] = 0
    return row


def add_label(row):
    row["new"] = 1
    return row


def first(x):
    return np.asarray(x).ravel()[0]


RESULTS = {
    "float": lambda x: 1.5,
    "numpy float": lambda x: np.float64(len(x)),
    "numpy small float": lambda x: np.float32(0.1),
    "integer": lambda x: 7,
    "bool": lambda x: True,
    "numpy bool": lambda x: np.bool_(len(x) > 3),
    "text": lambda x: "text",
    "None": lambda x: None,
    "None or number": lambda x: None if first(x) > 0.5 else 1,
    "integer or float": lambda x: 1 if first(x) > 0.5 else 2.5,
    "numpy integer or float": lambda x: np.int64(1) if first(x) > 0.5 else np.float64(2.5),
    "date": lambda x: DATES[0],
    "duration": lambda x: np.timedelta64(1, "s") if first(x) > 0.5 else np.timedelta64(1, "ms"),
    "list": lambda x: [1, 2],
    "list as long as the input": lambda x: list(x),
    "lists of different lengths": lambda x: [1] * (1 + int(first(x) > 0.5)),
    "tuple": lambda x: (1, "a"),
    "dictionary": lambda x: {"x": 1},
    "array": lambda x: np.arange(2),
    "series": lambda x: pd.Series({"x": 1, "y": 2}),
    "series of numbers and text": lambda x: pd.Series({"x": first(x), "y": "z"}),
    "series of text": lambda x: pd.Series({"x": "a", "y": "b"}),
    "series of text or nothing": lambda x: pd.Series({"x": "a" if first(x) > 0.5 else None, "y": "b"}, dtype=object),
    "series of dates": lambda x: pd.Series({"x": DATES[0], "y": DATES[1]}),
    "series of bools": lambda x: pd.Series({"x": True, "y": first(x) > 0.5}),
    "series with names": lambda x: pd.Series([1.0, 2.0], pd.Index(["x", "y"], name="label"), name="n"),
    "series with changing names": lambda x: pd.Series([1.0], pd.Index(["x"], name="n" if first(x) > 0.5 else "m")),
    "series with repeated labels": lambda x: pd.Series([1, 2], ["x", "x"]),
    "series that forbids repeated labels": lambda x: pd.Series({"x": 1}).set_flags(allows_duplicate_labels=False),
    "series with other labels": lambda x: pd.Series({"x": 1} if first(x) > 0.5 else {"y": 2}),
    "series in another order": lambda x: pd.Series({"x": 1, "y": 2} if first(x) > 0.5 else {"y": 2, "x": 1}),
    "series of another type": lambda x: pd.Series({"x": 1 if first(x) > 0.5 else 1.5}),
    "series or number": lambda x: pd.Series({"x": 1}) if first(x) > 0.5 else 5,
    "series of nullable numbers": lambda x: pd.Series({"x": 1 if first(x) > 0.5 else None, "y": 2}, dtype="Int64"),
    "series of dates with time zone": lambda x: pd.Series(DATES[:2].tz_localize("Asia/Kolkata"), ["x", "y"]),
    "series of periods": lambda x: pd.Series(DATES[:2].to_period("D")),
    "series of categories": lambda x: pd.Series(pd.Categorical(["x", "y"], list("xy" if first(x) > 0.5 else "yx"))),
    "sparse series": lambda x: pd.Series(pd.arrays.SparseArray([0, int(first(x) > 0.5)])),
    "empty series": lambda x: pd.Series(dtype=float),
    "empty series of nullable numbers": lambda x: pd.Series(dtype="Int64"),
    "the input itself": lambda x: x,
    "the changed input": change,
    "the input with one more label": add_label,
    **{
        f"series of {dtype}": lambda x, dtype=dtype, values=values: pd.Series(
            values[1:] if first(x) > 0.5 else values[:3], ["x", "y", "z"], dtype
        )
        for dtype, values in ARROW.items()
    },
}


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("frame", FRAMES)
def test_a_row_or_column_looks_the_same(frame, raw, axis):
    frame = FRAMES[frame]
    same(
        lambda: frame.parallel_apply(look, axis=axis, raw=raw),
        lambda: frame.apply(look, axis=axis, raw=raw),
    )


@pytest.fixture(params=["big tasks", "small tasks"])
def tasks(request, monkeypatch):
    """Results of one task travel together, so they must also be right with many of them in a task."""
    monkeypatch.setattr(_methods, "TASKS_PER_WORKER", 1 if request.param == "big tasks" else 100)


@pytest.mark.usefixtures("tasks")
@pytest.mark.parametrize("result_type", [None, "expand", "reduce", "broadcast"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("result", RESULTS)
def test_frame_results_are_combined_the_same(result, axis, result_type):
    frame, function = FRAMES["floats"], RESULTS[result]
    same(
        lambda: frame.parallel_apply(function, axis=axis, result_type=result_type),
        lambda: frame.apply(function, axis=axis, result_type=result_type),
    )


@pytest.mark.parametrize(
    "result", ["float", "integer", "text", "None or number", "series", "series of numbers and text", "series of text"]
)
def test_the_usual_rows_are_combined_without_walking_through_them_again(result, monkeypatch):
    monkeypatch.setattr(_methods.Call, "replay", None)
    frame, function = FRAMES["mixed"], RESULTS[result]
    same(lambda: frame.parallel_apply(function, axis=1), lambda: frame.apply(function, axis=1))


@pytest.mark.parametrize("frame", ["nullable", "one nullable column", *(name for name in FRAMES if "pyarrow" in name)])
def test_rows_of_newer_types_are_combined_without_walking_through_them_again(frame, monkeypatch):
    monkeypatch.setattr(_methods.Call, "replay", None)
    frame = FRAMES[frame]
    same(lambda: frame.parallel_apply(lambda row: row, axis=1), lambda: frame.apply(lambda row: row, axis=1))


@pytest.mark.usefixtures("tasks")
@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")  # from pandas itself
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("result", RESULTS)
def test_raw_results_are_combined_the_same(result, axis):
    frame, function = FRAMES["floats"], RESULTS[result]
    same(
        lambda: frame.parallel_apply(function, axis=axis, raw=True),
        lambda: frame.apply(function, axis=axis, raw=True),
    )


SERIES = {
    "floats": FRAMES["floats"]["b"],
    "integers": pd.Series(range(40), index=[0, 1] * 20, name="n"),
    "bools": pd.Series([True, False] * 20),
    "text": FRAMES["mixed"]["s"],
    "objects": FRAMES["objects"]["b"],
    "dates": pd.Series(DATES).where(DATES.day > 5),
    "dates with time zone": pd.Series(DATES.tz_localize("Asia/Kolkata")),
    "durations": pd.Series(DATES - DATES[0]),
    "periods": pd.Series(DATES.to_period("M")),
    "intervals": pd.Series(pd.interval_range(0, 40)),
    "categories": pd.Series(pd.Categorical(["x", "y", None, "x"] * 10)),
    "nullable": FRAMES["nullable"]["a"],
    "nullable bools": pd.Series([True, None] * 20, dtype="boolean"),
    "sparse": pd.Series(pd.arrays.SparseArray([0, 0, 0, 1.5] * 10)),
    "one value": pd.Series([3]),
    "no values": pd.Series([], dtype=float),
    **ARROW_SERIES,
}


@pytest.mark.parametrize("na_action", [None, "ignore"])
@pytest.mark.parametrize("series", SERIES)
def test_series_map(series, na_action):
    series = SERIES[series]
    same(
        lambda: series.parallel_map(look, na_action=na_action),
        lambda: series.map(look, na_action=na_action),
    )


@pytest.mark.parametrize("series", SERIES)
def test_series_apply(series):
    series = SERIES[series]
    same(lambda: series.parallel_apply(look), lambda: series.apply(look))


@pytest.mark.usefixtures("tasks")
@pytest.mark.parametrize("result", RESULTS)
def test_series_results_are_combined_the_same(result):
    series, function = pd.Series(RANDOM.random(40)), lambda x: RESULTS[result]([x])
    same(lambda: series.parallel_apply(function), lambda: series.apply(function))
    same(lambda: series.parallel_map(function), lambda: series.map(function))


@pytest.mark.parametrize("na_action", [None, "ignore"])
@pytest.mark.parametrize("frame", FRAMES)
def test_frame_map(frame, na_action):
    frame = FRAMES[frame]
    same(
        lambda: frame.parallel_map(look, na_action=na_action),
        lambda: frame.map(look, na_action=na_action),
    )


def groupings():
    frame = pd.DataFrame(
        {
            "k": ["b", "a", None, "c", "a"] * 8,
            "m": [0, 1, 2, 1] * 10,
            "v": RANDOM.random(40),
            "w": range(40),
            "s": ["x", None] * 20,
            "c": pd.Categorical(["x", "y"] * 20, categories=["x", "never", "y"]),
        }
    )
    frame.attrs["source"] = "test"
    repeated = frame[["k", "v", "w", "m"]].set_axis(["k", "v", "v", "w"], axis=1)
    return {
        "one key": frame.groupby("k"),
        "two keys": frame.groupby(["k", "m"]),
        "a list with one key": frame.groupby(["k"]),
        "unsorted": frame.groupby("k", sort=False),
        "missing keys kept": frame.groupby("k", dropna=False),
        "missing keys kept, unsorted": frame.groupby("k", dropna=False, sort=False),
        "keys as columns": frame.groupby("k", as_index=False),
        "no group labels": frame.groupby("k", group_keys=False),
        "a category nobody uses": frame.groupby("c", observed=False),
        "function": frame.groupby(lambda i: i % 3),
        "array": frame.groupby(np.arange(40) % 4),
        "level": frame.set_index(["k", "m"]).groupby(level="m"),
        "weeks": frame.set_index(DATES).groupby(pd.Grouper(freq="W")),
        "days with gaps": frame.set_index(DATES)[::7].groupby(pd.Grouper(freq="3D")),
        "chosen columns": frame.groupby("k")[["w", "v"]],
        "chosen columns with the key": frame.groupby("k")[["k", "v"]],
        "one chosen column": frame.groupby("k")["v"],
        "text column": frame.groupby("k")["s"],
        "series": frame["v"].groupby(frame["k"]),
        "repeated column names": repeated.groupby("k"),
        "repeated column names in another order": repeated.groupby("k")[["w", "v"]],
        "columns called True and False": frame[["v", "w", "m"]].set_axis([True, False, "m"], axis=1).groupby("m"),
        "numbered columns": pd.DataFrame(RANDOM.integers(0, 4, (40, 4))).groupby(1),
        "named columns": pd.DataFrame(RANDOM.integers(0, 4, (40, 4))).rename_axis(columns="c").groupby(1),
        "two-level columns": FRAMES["two-level labels"].iloc[:, :3].groupby(level="side"),
        "column categories": FRAMES["integers"].set_axis(pd.CategoricalIndex(["x", "y"]), axis=1).groupby([0, 1] * 20),
        "one group": frame.groupby(lambda i: 0),
        "no rows": frame[:0].groupby("k"),
        **{f"pyarrow {name}": FRAMES["pyarrow"].groupby(name, dropna=False) for name in ARROW_SERIES},
    }


GROUPINGS = groupings()


def change_group(group):
    group["v"] = 0
    return group


GROUP_RESULTS = {
    **{name: RESULTS[name] for name in RESULTS if "input" not in name},
    "the group itself": lambda g: g,
    "first rows": lambda g: g.head(2),
    "one more column": lambda g: g.assign(z=1),
    "changed group": change_group,
    "one column": lambda g: g["v"],
    "one column, centered": lambda g: g["v"] - g["v"].mean(),
    "sums": lambda g: g[["v", "w"]].sum(),
    "new labels": lambda g: g.reset_index(drop=True),
    "other columns": lambda g: g[["v"]] if len(g) > 8 else g[["w"]],
    "some groups dropped": lambda g: g if len(g) > 8 else None,
    "name and size": lambda g: (g.name, len(g)),
}


@pytest.mark.parametrize("grouping", GROUPINGS)
def test_a_group_looks_the_same(grouping):
    grouping = GROUPINGS[grouping]
    same(lambda: grouping.parallel_apply(look), lambda: grouping.apply(look))


@pytest.mark.usefixtures("tasks")
@pytest.mark.filterwarnings("ignore:Constructing a DataFrame from a list of sequences")  # from pandas itself
@pytest.mark.parametrize(
    "grouping", ["one key", "two keys", "keys as columns", "no group labels", "unsorted", "one chosen column"]
)
@pytest.mark.parametrize("result", GROUP_RESULTS)
def test_group_results_are_combined_the_same(result, grouping):
    grouping, function = GROUPINGS[grouping], GROUP_RESULTS[result]
    same(lambda: grouping.parallel_apply(function), lambda: grouping.apply(function))


def windows():
    series = pd.Series(RANDOM.random(40), index=DATES, name="v")
    series.iloc[[4, 5, 20]] = [np.nan, np.inf, np.nan]
    frame = pd.DataFrame({"k": ["b", "a", "a", "c"] * 10, "a": series.array, "b": range(40), "when": DATES})
    return {
        "3 rows": series.rolling(3),
        "at least 1": series.rolling(3, min_periods=1),
        "at least 0": series.rolling(3, min_periods=0),
        "centered": series.rolling(5, center=True),
        "closed left": series.rolling(3, closed="left", min_periods=1),
        "closed both": series.rolling(3, closed="both"),
        "closed neither, at least 0": series.rolling(1, closed="neither", min_periods=0),
        "empty windows": series.rolling(0, closed="neither", min_periods=0),
        "every second": series.rolling(3, step=2),
        "3 days": series.rolling("3D"),
        "looking ahead": series.rolling(FixedForwardWindowIndexer(window_size=3), min_periods=1),
        "longer than the data": series.rolling(100),
        "longer than the data, at least 1": series.rolling(100, min_periods=1),
        "growing": series.expanding(),
        "growing, at least 3": series.expanding(3),
        "integers": pd.Series(range(40)).rolling(3),
        "whole frame": frame[["a", "b"]].rolling(3, min_periods=1),
        "whole frame, growing": frame[["a", "b"]].expanding(),
        "days in a column": frame[["a", "when"]].rolling("3D", on="when"),
        "days in a column, one column": frame.rolling("3D", on="when")["a"],
        "groups": frame.groupby("k")["a"].rolling(3, min_periods=1),
        "groups, two columns": frame.groupby("k")[["a", "b"]].rolling(2),
        "groups, days": frame.groupby("k").rolling("3D", on="when")["a"],
        "groups, growing": frame.groupby("k")["a"].expanding(),
        "text": pd.Series(["x"] * 5).rolling(2),
        "no rows": series[:0].rolling(3),
        **{f"pyarrow {name}": series.rolling(3, min_periods=1) for name, series in ARROW_SERIES.items()},
    }


WINDOWS = windows()


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("window", WINDOWS)
def test_a_window_looks_the_same(window, raw):
    window = WINDOWS[window]
    same(lambda: window.parallel_apply(look_number, raw=raw), lambda: window.apply(look_number, raw=raw))


@pytest.mark.parametrize("result", ["float", "numpy float", "integer", "bool", "None", "text", "None or number", "series"])
def test_window_results_are_combined_the_same(result):
    window, function = WINDOWS["3 rows"], RESULTS[result]
    same(lambda: window.parallel_apply(function), lambda: window.apply(function))


def add(x, y, *, z=0):
    return x + y + z


def test_extra_arguments_reach_the_function():
    frame, series = FRAMES["integers"], SERIES["integers"]
    same(lambda: frame.parallel_apply(add, 1, args=(1,), z=2), lambda: frame.apply(add, 1, args=(1,), z=2))
    same(lambda: frame.parallel_map(add, y=1, z=2), lambda: frame.map(add, y=1, z=2))
    same(lambda: series.parallel_apply(add, args=(1,), z=2), lambda: series.apply(add, args=(1,), z=2))
    same(lambda: series.parallel_map(add, y=1), lambda: series.map(add, y=1))
    by_side = frame.groupby([0, 1] * 20)
    same(lambda: by_side.parallel_apply(add, 1, z=2), lambda: by_side.apply(add, 1, z=2))
    window = series.rolling(1)
    same(
        lambda: window.parallel_apply(lambda w, y, z: w.sum() + y + z, args=(1,), kwargs={"z": 2}),
        lambda: window.apply(lambda w, y, z: w.sum() + y + z, args=(1,), kwargs={"z": 2}),
    )


def test_numpy_warnings_are_treated_the_same():
    def number(_, *args):
        return float(zlib.crc32(str(np.geterr()).encode()))

    frame, series = FRAMES["floats"], SERIES["floats"]
    for args in ((), (1,)):
        same(lambda: frame.parallel_apply(number, args=args), lambda: frame.apply(number, args=args))
        same(lambda: series.parallel_apply(number, args=args), lambda: series.apply(number, args=args))
        groups = GROUPINGS["one key"]
        same(lambda: groups.parallel_apply(number, *args), lambda: groups.apply(number, *args))
        window = series.rolling(2)
        same(lambda: window.parallel_apply(number, args=args), lambda: window.apply(number, args=args))


def test_other_ways_to_write_the_same_call():
    frame, by_side = FRAMES["integers"], FRAMES["integers"].groupby([0, 1] * 20)
    for axis in ("index", "rows", "columns"):
        same(lambda: frame.parallel_apply(look, axis), lambda: frame.apply(look, axis))
    same(lambda: frame.parallel_apply(func=look, raw=True), lambda: frame.apply(func=look, raw=True))
    for include_groups in (False, True):
        same(
            lambda: by_side.parallel_apply(look, include_groups=include_groups),
            lambda: by_side.apply(look, include_groups=include_groups),
        )


class MyFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return MyFrame

    @property
    def _constructor_sliced(self):
        return MySeries


class MySeries(pd.Series):
    @property
    def _constructor(self):
        return MySeries


def test_classes_built_on_pandas_stay_themselves():
    frame = MyFrame({"a": range(10), "b": range(10)})
    for axis in (0, 1):
        same(lambda: frame.parallel_apply(look, axis=axis), lambda: frame.apply(look, axis=axis))
        same(lambda: frame.parallel_apply(lambda x: x + 1, axis=axis), lambda: frame.apply(lambda x: x + 1, axis=axis))
    same(lambda: frame.parallel_map(look), lambda: frame.map(look))
    same(lambda: frame["a"].parallel_map(look), lambda: frame["a"].map(look))
    same(lambda: frame.groupby("b").parallel_apply(look), lambda: frame.groupby("b").apply(look))


def test_pandas_options_reach_the_function():
    series = pd.Series(RANDOM.random(40))
    with pd.option_context("display.precision", 2):
        same(lambda: series.parallel_map(lambda x: str(pd.Series([x]))), lambda: series.map(lambda x: str(pd.Series([x]))))
    same(lambda: series.parallel_map(lambda x: str(pd.Series([x]))), lambda: series.map(lambda x: str(pd.Series([x]))))


@pytest.mark.parametrize(
    "setting",
    {
        "no warnings": lambda: warnings.catch_warnings(action="ignore"),
        "warnings are errors": lambda: warnings.catch_warnings(action="error"),
        "no numpy warnings": lambda: np.errstate(divide="ignore"),
        "numpy warnings are errors": lambda: np.errstate(divide="raise"),
    }.items(),
    ids=lambda item: item[0],
)
def test_warning_settings_reach_the_function(setting):
    def divide(x):
        with warnings.catch_warnings(record=True) as seen:
            return 1 / np.float64(x), len(seen)

    numbers = pd.Series(range(-20, 20))
    with setting[1]():
        same(lambda: numbers.parallel_map(divide), lambda: numbers.map(divide))


@pytest.mark.parametrize(
    "thing, name",
    [
        (FRAMES["floats"], "apply"),
        (FRAMES["floats"], "map"),
        (SERIES["floats"], "apply"),
        (SERIES["floats"], "map"),
        (GROUPINGS["one key"], "apply"),
        (WINDOWS["3 rows"], "apply"),
        (WINDOWS["growing"], "apply"),
    ],
)
def test_help_shows_the_pandas_documentation(thing, name):
    ours, theirs = getattr(thing, f"parallel_{name}"), getattr(thing, name)
    assert inspect.getdoc(ours) == inspect.getdoc(theirs)
    assert list(inspect.signature(ours).parameters) == list(inspect.signature(theirs).parameters)


def test_old_name_applymap_still_works():
    frame = FRAMES["integers"]
    same(lambda: frame.parallel_applymap(look), lambda: frame.map(look))


@pytest.mark.parametrize("function", ["sum", ["sum", "mean"], {"a": "sum"}, np.sqrt, np.sum, len, "no such name", 5])
def test_anything_pandas_accepts_works(function):
    frame = FRAMES["integers"]
    same(lambda: frame.parallel_apply(function), lambda: frame.apply(function))
    same(lambda: frame["a"].parallel_apply(function), lambda: frame["a"].apply(function))
    same(
        lambda: frame.groupby([0, 1] * 20).parallel_apply(function), lambda: frame.groupby([0, 1] * 20).apply(function)
    )


def test_other_options_go_straight_to_pandas():
    frame, series = FRAMES["integers"], SERIES["integers"]
    same(lambda: series.parallel_map({1: "one"}), lambda: series.map({1: "one"}))
    same(lambda: series.parallel_map(series[:2]), lambda: series.map(series[:2]))
    same(lambda: series.parallel_apply(look, by_row=False), lambda: series.apply(look, by_row=False))
    same(lambda: frame.parallel_apply(look, by_row=False), lambda: frame.apply(look, by_row=False))
    same(lambda: frame.parallel_apply(look, axis=5), lambda: frame.apply(look, axis=5))
    same(lambda: frame.parallel_apply(look, 1, result_type=5), lambda: frame.apply(look, 1, result_type=5))
    same(lambda: series.rolling(3).parallel_apply(look, raw=5), lambda: series.rolling(3).apply(look, raw=5))
    same(lambda: series.parallel_map(look, na_action="no"), lambda: series.map(look, na_action="no"))


@pytest.mark.parametrize("by", ["rows", "groups"])
def test_a_wide_table_is_not_cut_into_many_pieces(by, monkeypatch):
    """pandas keeps every column of its newer types separately, so many small pieces take longer than the work."""
    pieces, run = [], _pool.run
    monkeypatch.setattr(_pool, "run", lambda *args: pieces.append(len(args[3])) or run(*args))
    numbers = pd.DataFrame(np.ones((40, 2000)))
    for frame in (numbers, numbers.astype("Int64")):
        frame.parallel_apply(len, axis=1) if by == "rows" else frame.groupby(np.arange(40)).parallel_apply(len)
    assert pieces == [32, 4]


@pytest.mark.parametrize("frame", FRAMES)
def test_the_original_is_never_changed(frame):
    frame = frames()[frame]  # a new one, that no other test has used
    before = look(frame)
    for axis in (0, 1):
        outcome(lambda: frame.parallel_apply(change, axis=axis))
    assert look(frame) == before


def process_id(_):
    return os.getpid()


@pytest.mark.parametrize(
    "call",
    {
        "rows": lambda: FRAMES["floats"].parallel_apply(process_id, axis=1),
        "raw rows": lambda: FRAMES["floats"].parallel_apply(process_id, axis=1, raw=True),
        "columns": lambda: FRAMES["floats"].parallel_apply(process_id),
        "cells": lambda: FRAMES["floats"].parallel_map(process_id).stack(),
        "values": lambda: SERIES["floats"].parallel_map(process_id),
        "values with apply": lambda: SERIES["floats"].parallel_apply(process_id),
        "groups": lambda: GROUPINGS["one key"].parallel_apply(process_id),
        "groups of values": lambda: GROUPINGS["one chosen column"].parallel_apply(process_id),
        "windows": lambda: WINDOWS["at least 0"].parallel_apply(process_id),
        "raw windows": lambda: WINDOWS["at least 0"].parallel_apply(process_id, raw=True),
        "growing windows": lambda: WINDOWS["growing"].parallel_apply(process_id).dropna(),
        "windows in groups": lambda: WINDOWS["groups"].parallel_apply(process_id).dropna(),
    }.items(),
    ids=lambda item: item[0],
)
def test_the_function_really_runs_in_other_processes(call):
    processes = set(call[1]())
    assert processes and os.getpid() not in processes
