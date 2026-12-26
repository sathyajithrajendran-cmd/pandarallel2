import datetime
import zlib
from decimal import Decimal

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
except ImportError:
    ARROW = {}
else:
    DAYS = [datetime.date(2024, 1, day) for day in (1, 2, 30)]
    ARROW = {  # types of columns that pandas keeps in pyarrow, with some values
        pd.ArrowDtype(pa.int64()): [None, 1, 2, 2**60],
        pd.ArrowDtype(pa.float64()): [None, 0.5, 2.0, float("nan")],
        pd.ArrowDtype(pa.bool_()): [None, True, False, True],
        pd.ArrowDtype(pa.string()): [None, "x", "", "\u00e4"],
        pd.ArrowDtype(pa.binary()): [None, b"x", b"", b"\x00"],
        pd.ArrowDtype(pa.timestamp("us", "Asia/Kolkata")): [None, *map(pd.Timestamp, DAYS)],
        pd.ArrowDtype(pa.date32()): [None, *DAYS],
        pd.ArrowDtype(pa.decimal128(10, 2)): [None, Decimal("1.50"), Decimal("0.00"), Decimal("-2.25")],
        pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string())): [None, "x", "y", "x"],
        pd.ArrowDtype(pa.list_(pa.int64())): [None, [1, 2], [], [3, None]],
        pd.ArrowDtype(pa.struct({"a": pa.int64()})): [None, {"a": 1}, {"a": None}, {"a": 2}],
    }


def look(x):
    """Everything a function can see about its argument, as text."""
    # Not x.array: in pandas 3.1, rows of dates all show the array of the first row.
    if isinstance(x, pd.DataFrame):
        cells = [[look(v) for v in x.iloc[:, i]] for i in range(x.shape[1])]
        name = getattr(x, "name", None)
        return f"{type(x).__name__} {cells} {list(x.dtypes)} {look(x.index)} {look(x.columns)} {name!r} {x.attrs}"
    if isinstance(x, pd.Series):
        return f"{type(x).__name__} {[look(v) for v in x]} {x.dtype!r} {look(x.index)} {x.name!r} {x.attrs}"
    if isinstance(x, pd.Index):
        kind = list(x.dtypes) if isinstance(x, pd.MultiIndex) else x.dtype
        return f"{type(x).__name__} {x.tolist()} {kind!r} {list(x.names)} {getattr(x, 'freq', None)}"
    if isinstance(x, np.ndarray):
        return f"array {x.tolist()} {x.dtype!r} writeable={x.flags.writeable}"
    return f"{type(x).__name__} {x!r}"


def look_number(x):
    """look() for windows, whose functions must return a number."""
    return float(zlib.crc32(look(x).encode()))


def outcome(call):
    try:
        return call()
    except Exception as error:
        return type(error), str(error)


def same(parallel, plain):
    """Assert that both calls return exactly the same thing, or fail in the same way."""
    got, expected = outcome(parallel), outcome(plain)
    # pandas' own assert_frame_equal cannot do this: it says [nan] and [nan] in a cell are different.
    assert look(got) == look(expected)
    assert getattr(got, "flags", None) == getattr(expected, "flags", None)
