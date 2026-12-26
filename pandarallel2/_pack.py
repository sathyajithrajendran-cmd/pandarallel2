"""Results travel much faster as one array than as many small objects."""

from typing import NamedTuple

import numpy as np
import pandas as pd


class SeriesBlock(NamedTuple):
    """Many Series with the same labels and type.

    The values are a table with one row for each Series. The newer types of pandas have no tables: there, the values
    are one long column with one Series after the other.
    """

    values: object
    index: pd.Index
    dtype: object
    names: list

    def fits(self, other):
        return isinstance(other, SeriesBlock) and other.dtype == self.dtype and other.index.identical(self.index)


def pack(results):
    kind = type(results[0]) if results else None
    if any(type(result) is not kind for result in results):
        return results
    if kind is pd.Series:
        index, dtype = results[0].index, results[0].dtype

        def like_the_first(result):
            return (
                result.dtype == dtype
                and result.index.identical(index)
                and not result.attrs
                and result.flags.allows_duplicate_labels
            )

        # Two types with the same categories in another order are "equal", so categories are left alone.
        if not isinstance(dtype, pd.CategoricalDtype) and all(map(like_the_first, results)):
            if isinstance(dtype, np.dtype):
                values = np.stack([result.to_numpy() for result in results])
            else:
                values = pd.concat(results, ignore_index=True).array
            return SeriesBlock(values, index, dtype, [result.name for result in results])
    elif kind and issubclass(kind, (np.number, np.bool_)) and kind is not np.timedelta64:  # each has its own unit
        return np.array(results)
    return results


def unpack(results):
    if isinstance(results, SeriesBlock):
        values, index, dtype, names = results
        if not isinstance(dtype, np.dtype):
            values = [values[i * len(index) : (i + 1) * len(index)] for i in range(len(names))]
        return [pd.Series(row, index, dtype, name) for row, name in zip(values, names)]
    return results


def join(blocks, index):
    """The table with one row for each Series in these blocks."""
    labels, dtype = blocks[0].index, blocks[0].dtype
    if isinstance(dtype, np.dtype):
        return pd.DataFrame(np.concatenate([block.values for block in blocks]), index, labels, dtype).infer_objects()
    values = pd.concat([pd.Series(block.values) for block in blocks], ignore_index=True).array
    return pd.DataFrame({i: values[i :: len(labels)] for i in range(len(labels))}, index).set_axis(labels, axis=1)
