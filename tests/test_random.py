"""Random tables, options and functions: every parallel call must do exactly what pandas does.

More than usual: RANDOM_SEEDS=1000 python -m pytest tests/test_random.py
"""

import os
import random

import numpy as np
import pandas as pd
import pytest
from helpers import ARROW, look, look_number, same

FUNCTIONS = {
    "look": look,
    "number": lambda x: look_number(x) % 7,
    "the input": lambda x: x,
    "None": lambda x: None,
    "None or number": lambda x: None if look_number(x) % 7 > 3 else 1,
    "text or number": lambda x: "text" if look_number(x) % 7 > 3 else 1,
    "bool": lambda x: look_number(x) % 7 > 3,
    "small types": lambda x: np.int8(3) if look_number(x) % 7 > 3 else np.float32(0.1),
    "missing date": lambda x: pd.NaT if look_number(x) % 7 > 3 else pd.Timestamp("2024"),
    "missing value": lambda x: pd.NA if look_number(x) % 7 > 3 else 1,
    "error": lambda x: 1 / (look_number(x) % 7 - 3),
    "first": lambda x: x.iloc[0],
    "first two": lambda x: x.iloc[:2],
    "sum": lambda x: x.sum(),
    "max": lambda x: x.max(),
    "as text": lambda x: x.astype(str),
    "not missing": lambda x: x.notna(),
    "new labels": lambda x: x.reset_index(drop=True),
    "describe": lambda x: x.describe(),
    "list": list,
    "tuple": tuple,
    "dictionary": lambda x: x.to_dict(),
    "array": np.array,
    "series": lambda x: pd.Series({"x": look_number(x), "y": 1}),
    "series of text": lambda x: pd.Series({"x": "a", "y": str(look_number(x))}),
    "uneven series": lambda x: pd.Series({"x": 1}) if look_number(x) % 7 > 3 else pd.Series({"y": 1.5, "x": 2}),
    "named series": lambda x: pd.Series([look_number(x)], ["r"], name="n"),
    "frame": lambda x: pd.DataFrame({"x": [look_number(x)], "y": 1}),
}


class Maker:
    """Makes random things. The same seed makes the same things."""

    def __init__(self, seed):
        self.pick = random.Random(seed).choice
        self.numbers = np.random.default_rng(seed)

    def some(self, **choices):
        """Some of these options, each with one of its values."""
        return {name: self.pick(values) for name, values in choices.items() if self.pick([True, False])}

    def texts(self, n, letters="xyz"):
        return [self.pick(letters) for _ in range(n)]

    def column(self, n):
        numbers, whole = self.numbers.random(n), self.numbers.integers(0, 5, n)
        missing = self.numbers.random(n) < self.pick([0, 0.2])
        unit, freq = self.pick(["ns", "us", "s"]), self.pick(["D", "h", "W"])
        dates = pd.date_range("2024-01-01", periods=n + 1, freq=freq, unit=unit)[:n]
        odd = [self.pick([1, "a", None, 2.5, (1,), [1], {}]) for _ in range(n)]
        make = self.pick(
            [
                lambda: np.where(missing, np.nan, numbers),
                lambda: numbers.astype("float32"),
                lambda: np.full(n, np.nan),
                lambda: whole,
                lambda: whole.astype("int8"),
                lambda: whole.astype("uint8"),
                lambda: whole > 2,
                lambda: whole + 1j,
                lambda: [None if gone else text for gone, text in zip(missing, self.texts(n))],
                lambda: pd.Series(odd, dtype=object).array,
                lambda: pd.Series(dates).where(~missing).array,
                lambda: dates.tz_localize("Asia/Kolkata"),
                lambda: dates - pd.Timestamp("2024"),
                lambda: dates.to_period("D"),
                lambda: pd.Categorical(self.texts(n), list("wxyz"), ordered=self.pick([True, False])),
                lambda: pd.array(np.where(missing, None, whole), "Int64"),
                lambda: pd.array(np.where(missing, None, whole > 2), "boolean"),
                lambda: pd.array(numbers, "Float32"),
                lambda: pd.array(self.texts(n), "string"),
                lambda: pd.arrays.IntervalArray.from_breaks(range(n + 1)),
                lambda: pd.arrays.SparseArray(np.where(whole > 2, 1.5, 0.0)),
                *[lambda dtype=dtype: pd.array([self.pick(ARROW[dtype]) for _ in range(n)], dtype) for dtype in ARROW],
            ]
        )
        return make()

    def index(self, n):
        make = self.pick(
            [
                lambda: pd.RangeIndex(n),
                lambda: pd.RangeIndex(5, 5 + 3 * n, 3, name="i"),
                lambda: pd.Index(self.numbers.permutation(n)),
                lambda: pd.Index(self.numbers.integers(0, 3, n)),
                lambda: pd.Index([f"row {i}" for i in range(n)], name="i"),
                lambda: pd.CategoricalIndex(self.texts(n)),
                lambda: pd.date_range("2024", periods=n, freq="D", name="day"),
                lambda: pd.MultiIndex.from_arrays([self.numbers.integers(0, 3, n), self.texts(n)], names=["one", "two"]),
            ]
        )
        return make()

    def frame(self):
        rows, columns = self.pick([0, 1, 2, 3, 5, 8, 20, 40, 65]), self.pick([0, 1, 1, 2, 3, 4, 6])
        same_type = self.column(rows) if self.pick([True, False, False, False]) else None
        data = {i: self.column(rows) if same_type is None else same_type for i in range(columns)}
        names = [
            pd.RangeIndex(columns),
            pd.Index(list("abcdef")[:columns]),
            pd.Index(list("abcdef")[:columns], name="c"),
            pd.Index(list("aabbca")[:columns]),
            pd.MultiIndex.from_tuples([(i // 2, i) for i in range(columns)] or [(0, 0)])[:columns],
        ]
        frame = pd.DataFrame(data, index=self.index(rows)).set_axis(self.pick(names), axis=1)
        frame.attrs = self.some(note=[1])
        return frame

    # Each of these returns call(prefix, function), which runs plain pandas or, with "parallel_", our version.

    def rows_or_columns(self):
        frame = self.frame()
        options = self.some(axis=[0, 1, 1], raw=[False, True], result_type=[None, "expand", "reduce", "broadcast"])
        return lambda prefix, function: getattr(frame, prefix + "apply")(function, **options)

    def cells(self):
        frame, options = self.frame(), self.some(na_action=[None, "ignore"])
        return lambda prefix, function: getattr(frame, prefix + "map")(function, **options)

    def values(self):
        n, name = self.pick([0, 1, 2, 7, 40]), self.pick(["map", "apply"])
        series = pd.Series(self.column(n), self.index(n), name=self.pick([None, "s", 0]))
        options = self.some(na_action=[None, "ignore"]) if name == "map" else {}
        return lambda prefix, function: getattr(series, prefix + name)(function, **options)

    def groups(self):
        frame = self.frame()
        keys = [
            self.numbers.integers(0, 4, len(frame)),
            pd.Categorical(self.texts(len(frame)), list("wxyz")),
            lambda label: len(str(label)) % 3,
            *frame.columns,
            list(frame.columns[:2]),
        ]
        flags = dict.fromkeys(("as_index", "sort", "group_keys", "dropna", "observed"), [True, False])
        groups = frame.groupby(**self.pick([{"by": self.pick(keys)}, {"level": 0}]), **self.some(**flags))
        if len(frame.columns) and self.pick([True, False, False]):
            column = self.pick(frame.columns)
            groups = groups[self.pick([column, [column]])]
        return lambda prefix, function: getattr(groups, prefix + "apply")(function)

    def windows(self):
        n = self.pick([0, 1, 2, 7, 40])
        frame = pd.DataFrame(
            {
                "a": np.where(self.numbers.random(n) < 0.2, self.pick([np.nan, np.inf]), self.numbers.random(n)),
                "b": self.numbers.integers(0, 9, n),
                "k": self.numbers.integers(0, 3, n),
            },
            index=pd.date_range("2024", periods=n, freq="D") if self.pick([True, False]) else self.index(n),
        ).astype({"b": self.pick(["int64", "float32", "Int64", "bool", *list(ARROW)[:2]])})
        groups = frame.groupby("k")
        thing = self.pick([frame["a"], frame["b"], frame[["a", "b"]], groups, groups["a"], groups[["a", "b"]]])
        options = self.some(min_periods=[0, 1, 2])
        if self.pick([True, True, False]):
            options |= self.some(center=[True, False], closed=["left", "right", "both", "neither"], step=[None, 1, 2])
            windows = thing.rolling(self.pick([0, 1, 3, 50, "2D", "3D"]), **options)
        else:
            windows = thing.expanding(**options)
        raw = self.pick([True, False])
        return lambda prefix, function: getattr(windows, prefix + "apply")(function, raw=raw)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("seed", range(int(os.environ.get("RANDOM_SEEDS", 20))))
def test_random_calls(seed):
    make = Maker(seed)
    for _ in range(50):
        kind = make.pick([make.rows_or_columns, make.cells, make.values, make.groups, make.windows])
        name = make.pick(["number", "bool", "error"] if kind == make.windows else list(FUNCTIONS))
        try:
            call = kind()
        except (ValueError, TypeError, NotImplementedError):
            continue  # pandas does not allow this combination of options
        same(lambda: call("parallel_", FUNCTIONS[name]), lambda: call("", FUNCTIONS[name]))
