# Pandarallel 2

[![Tests](https://github.com/sathyajithrajendran-cmd/pandarallel2/actions/workflows/tests.yml/badge.svg)](https://github.com/sathyajithrajendran-cmd/pandarallel2/actions/workflows/tests.yml)

**Make pandas use every CPU core by changing one word.**

pandas runs your function on one CPU core, even if your computer has twelve. Write `parallel_apply` instead of `apply`,
and all of them work:

```python
import pandas as pd
from pandarallel2 import pandarallel

pandarallel.initialize()

df.apply(function, axis=1)           # one core
df.parallel_apply(function, axis=1)  # every core, same result
```

It works in plain scripts and on Windows too: no `if __name__ == "__main__":` is needed, and your function can use the
imports, variables and other functions of your script.

Pandarallel 2 continues [pandarallel](https://github.com/nalepae/pandarallel) by Manu Nalepa, which had its last release
in May 2023. That version, 1.6.5, cannot be imported with pandas 3.1. Pandarallel 2 has the same methods and settings,
and a new engine inside. It is an independent project, not made or endorsed by the original author.

## Install

You need Python 3.11 or newer and pandas 3.0 or newer.

```
pip install pandarallel2
```

If you used pandarallel before, change the import. The methods and settings have the same names:

```python
from pandarallel2 import pandarallel
```

On Linux and macOS there is one difference: the workers of the original start as a copy of your running program. Here
they start fresh, as on Windows. Please read [Good to know] before you switch.

## What you can use

| pandas | Pandarallel 2 |
|---|---|
| `df.apply(f)`, `df.apply(f, axis=1)` | `df.parallel_apply(f)`, `df.parallel_apply(f, axis=1)` |
| `df.map(f)` | `df.parallel_map(f)`, or by its old name `df.parallel_applymap(f)` |
| `df.a.apply(f)`, `df.a.map(f)` | `df.a.parallel_apply(f)`, `df.a.parallel_map(f)` |
| `df.groupby("k").apply(f)` | `df.groupby("k").parallel_apply(f)` |
| `df.a.rolling(5).apply(f)` | `df.a.rolling(5).parallel_apply(f)` |
| `df.a.expanding().apply(f)` | `df.a.expanding().parallel_apply(f)` |
| `df.groupby("k").a.rolling(5).apply(f)` | `df.groupby("k").a.rolling(5).parallel_apply(f)` |

They take the same options as the pandas methods, and work with all column types, also the nullable and pyarrow ones.

## Speed

Measured on a Windows 11 laptop with 6 cores (12 logical ones), Python 3.15 and pandas 3.1.2:

| Job | pandas | Pandarallel 2 | Faster |
|---|---|---|---|
| Formula on 500,000 rows | 4.30 s | 0.93 s | 4.6x |
| 20,000 rows, each gives a Series | 3.44 s | 0.51 s | 6.7x |
| Clean up 400,000 texts | 0.79 s | 0.35 s | 2.2x |
| 5,000 groups | 3.70 s | 0.75 s | 4.9x |
| 200,000 rolling windows | 2.11 s | 0.48 s | 4.4x |
| 500 waits of 10 ms, like small web requests | 5.23 s | 0.45 s | 11.6x |
| `x + 1` on 500,000 numbers | 0.05 s | 0.16 s | 0.3x |

Run [benchmark.py] to measure it on your computer.

Plain pandas is the better choice in two cases:

- The function is very quick, like `x + 1` in the last line. Sending the data then takes longer than the work itself.
- pandas or NumPy can do the job without your own function, like `df.a + df.b`.

The first call takes one or two seconds longer, because it starts the workers.

## Progress bar

`pandarallel.initialize(progress_bar=True)` shows how far each call is:

```
[############                  ]  40% 400/1000
```

## Settings

| `pandarallel.initialize(...)` | |
|---|---|
| `nb_workers` | How many processes to use. The default is one for each logical CPU core. |
| `progress_bar` | `True` shows a progress bar. The default is `False`. |
| `shm_size_mb`, `verbose`, `use_memory_fs` | Settings of the original. They are accepted, but nothing needs them any more. |

## Good to know

Your function runs in other processes, the workers. This has some consequences:

- **Variables that your function changes** only change inside the worker. Return what you need.
- **Modules** are imported again in the workers. If your program changes something inside a module, such as
  `config.limit = 2`, the workers do not see it. Give the value to your function instead:
  `df.parallel_apply(function, axis=1, limit=2)`.
- **Open files, database connections and locks** cannot be sent to another process. Create them inside the function. If
  you forget, the error message says so.
- **Random numbers:** `np.random.seed()` in your program has no effect on the workers. A generator made outside your
  function is copied, so all workers repeat the same numbers. Make it inside the function, for example with
  `np.random.default_rng(row.name)`.
- **Settings:** the workers take over pandas options, warning filters, NumPy error settings, environment variables and
  the current folder. Make other settings, such as logging or decimal precision, inside the function.
- **`print()` in your function** writes to the error output (stderr), so it can never damage the results.
- **Memory:** each worker needs about 60 MB, plus its part of the data. If your function uses a big table from outside,
  every worker gets its own copy of that table.
- **pyarrow columns:** some results of pyarrow depend on how a column lies in memory, and a worker holds only its part.
  So the last digits of a sum can differ from pandas, and in groups, a number from a `map` column that has missing values
  can arrive as `4` instead of `4.0`.
- **Errors** in your function arrive as in pandas, with the worker's traceback attached. If a worker crashes or is
  killed, the error says so.

Some calls run in plain pandas, with the same result but no speed-up: NumPy functions like `np.sqrt`, names like `"sum"`,
other engines (`engine="numba"`), `result_type="broadcast"`, `by_row=False`, sparse columns, groups of tables that have
the same column name twice, and programs packed with PyInstaller.

## How it works

pandas decides what your function sees, and what becomes of its results. Pandarallel 2 does not copy these rules, because
they are full of special cases and change between versions. The workers only run your function. When the results are
there, pandas runs its own method once more, with a stand-in for your function that hands out the finished results.

The workers are fresh Python programs, connected by pipes. They are not copies of your running program, and no shared
memory is used, so a small `/dev/shm` in a Docker container is no problem. They stay ready for the next call, and leave
after five minutes without work.

## Tests

- [test_same_as_pandas.py] runs about 2,000 combinations of data, options and functions in
  pandas and in Pandarallel 2, and compares every value, type, label and error.
- [test_random.py] does the same with random tables, options and functions.
- [test_trouble.py] kills workers, presses Ctrl+C, sends things that cannot be sent, and so on.
  Every call must end with a clear error, and the next call must work.

```
git clone https://github.com/sathyajithrajendran-cmd/pandarallel2
cd pandarallel2
pip install . pytest
pytest
```

`RANDOM_SEEDS=1000 pytest tests/test_random.py` makes 50,000 random calls instead of 1,000.

Apart from the pyarrow cases above, a result that differs from pandas is a bug. Please [open an issue](https://github.com/sathyajithrajendran-cmd/pandarallel2/issues)
with the code that shows it.

## License

[BSD 3-Clause], like the original pandarallel. Thank you, Manu Nalepa and all its contributors.

[benchmark.py]: https://github.com/sathyajithrajendran-cmd/pandarallel2/blob/main/benchmark.py
[test_same_as_pandas.py]: https://github.com/sathyajithrajendran-cmd/pandarallel2/blob/main/tests/test_same_as_pandas.py
[test_random.py]: https://github.com/sathyajithrajendran-cmd/pandarallel2/blob/main/tests/test_random.py
[test_trouble.py]: https://github.com/sathyajithrajendran-cmd/pandarallel2/blob/main/tests/test_trouble.py
[BSD 3-Clause]: https://github.com/sathyajithrajendran-cmd/pandarallel2/blob/main/LICENSE
[Good to know]: https://github.com/sathyajithrajendran-cmd/pandarallel2#good-to-know
