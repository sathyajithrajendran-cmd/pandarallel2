"""Run pandas functions on every CPU core by changing one word: apply becomes parallel_apply."""

import os

import pandas as pd
from pandas.api.typing import DataFrameGroupBy, Expanding, Rolling, SeriesGroupBy

from pandarallel2 import _methods, _pool

__all__ = ["pandarallel"]


class pandarallel:
    @staticmethod
    def initialize(shm_size_mb=None, nb_workers=None, progress_bar=False, verbose=2, use_memory_fs=None):
        """Add the parallel_* methods to pandas. Calling it again changes the settings and restarts the workers.

        nb_workers: how many processes to use. The default is one for each logical CPU core.
        progress_bar: show how far each call is.
        shm_size_mb, verbose, use_memory_fs: settings of the original pandarallel, accepted but not needed.
        """
        if nb_workers is None:
            nb_workers = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        if nb_workers < 1:
            raise ValueError("nb_workers must be at least 1")
        _pool.shutdown()
        _pool.Settings.nb_workers = nb_workers
        _pool.Settings.progress_bar = progress_bar

        for cls, name, method in (
            (pd.DataFrame, "apply", _methods.each_row_or_column),
            (pd.DataFrame, "map", _methods.each_value),
            (pd.Series, "apply", _methods.each_value),
            (pd.Series, "map", _methods.each_value),
            (DataFrameGroupBy, "apply", _methods.each_group),
            (SeriesGroupBy, "apply", _methods.each_group),
            (Rolling, "apply", _methods.each_window),
            (Expanding, "apply", _methods.each_window),
        ):
            setattr(cls, f"parallel_{name}", _methods.in_parallel(cls, name, method))
        pd.DataFrame.parallel_applymap = pd.DataFrame.parallel_map  # the old name
