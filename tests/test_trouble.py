"""Whatever goes wrong, a call must end with a clear error, never a freeze, and the next call must work."""

import _thread
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pandarallel2 import _methods, _pool, pandarallel

NUMBERS = pd.Series(range(100))
PROJECT = Path(__file__).parents[1]


def works():
    return NUMBERS.parallel_map(lambda x: x + 1).equals(NUMBERS + 1)


def run_script(folder, code, *, python=(sys.executable,), start_only=False, **options):
    """Run code as a user would: python script.py, with no `if __name__ == "__main__"`."""
    script = folder / "script.py"
    script.write_text(textwrap.dedent(code), encoding="utf8")
    command = [*python, str(script)]
    options = {
        "cwd": folder,
        "env": {**os.environ, "PYTHONPATH": os.pathsep.join([str(PROJECT), *sys.path])},
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        **options,
    }
    return subprocess.Popen(command, **options) if start_only else subprocess.run(command, timeout=100, **options)


# Errors in the user's function


def divide(x):
    return 1 / (x - 50)


def test_an_error_arrives_as_itself_and_shows_the_line():
    with pytest.raises(ZeroDivisionError) as caught:
        NUMBERS.parallel_map(divide)
    assert "return 1 / (x - 50)" in "".join(caught.value.__notes__)
    assert works()


def test_the_first_failing_row_wins_like_in_pandas():
    def fail(x):
        if x >= 7:
            time.sleep(0.02 if x < 20 else 0)
            raise KeyError(x)

    with pytest.raises(KeyError) as caught:
        NUMBERS.parallel_map(fail)
    assert caught.value.args == (7,)


def test_stop_iteration_is_an_error_like_any_other():
    with pytest.raises(StopIteration):
        NUMBERS.parallel_map(lambda x: next(i for i in range(x) if i > 50))
    assert works()


def test_your_own_exception_class_can_be_caught():
    class Mine(Exception):
        pass

    def fail(x):
        raise Mine("details", x)

    with pytest.raises(Mine) as caught:
        NUMBERS.parallel_map(fail)
    assert caught.value.args == ("details", 0)


class NeedsTwo(Exception):
    def __init__(self, one, two):
        super().__init__(f"{one} and {two}")


def test_an_exception_that_cannot_travel_still_explains_itself():
    def fail(x):
        raise NeedsTwo("this", "that")

    with pytest.raises(RuntimeError, match="NeedsTwo: this and that"):
        NUMBERS.parallel_map(fail)

    def fail_with_lock(x):
        error = ValueError("locked")
        error.lock = threading.Lock()
        raise error

    with pytest.raises(RuntimeError, match="ValueError: locked"):
        NUMBERS.parallel_map(fail_with_lock)
    assert works()


def test_sys_exit_in_the_function():
    with pytest.raises(SystemExit):
        NUMBERS.parallel_map(lambda x: sys.exit(3))
    assert works()


def test_a_result_that_cannot_travel():
    with pytest.raises(TypeError, match="generator"):
        NUMBERS.parallel_map(lambda x: (i for i in range(3)))
    assert works()


def test_a_function_that_cannot_travel():
    lock = threading.Lock()
    with pytest.raises(TypeError, match="lock") as caught:
        NUMBERS.parallel_map(lambda x: lock)
    assert "inside the function" in "".join(caught.value.__notes__)
    assert works()


def test_data_that_cannot_travel():
    locks = pd.Series([threading.Lock() for _ in range(10)])
    with pytest.raises(TypeError, match="lock"):
        locks.parallel_map(lambda x: 1)
    assert works()


# Workers that die, hang or misbehave


def test_a_worker_that_dies_is_an_error_not_a_freeze():
    with pytest.raises(RuntimeError, match="worker process died.*exit code 3"):
        NUMBERS.parallel_map(lambda x: os._exit(3) if x == 60 else x)
    assert works()


@pytest.mark.skipif(os.name == "nt", reason="Linux and macOS signal")
def test_a_worker_killed_by_the_system():
    with pytest.raises(RuntimeError, match="memory"):
        NUMBERS.parallel_map(lambda x: os.kill(os.getpid(), signal.SIGKILL))
    assert works()


def test_a_worker_killed_while_nobody_needed_it():
    assert works()
    _pool._idle[-1].process.kill()
    assert works()


def test_ctrl_c_stops_at_once():
    threading.Timer(1, _thread.interrupt_main).start()
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        NUMBERS.parallel_map(lambda x: time.sleep(40))
    assert time.monotonic() - start < 10
    assert works()


def test_a_program_started_by_the_function_does_not_freeze():
    def start_program(x):
        return subprocess.run([sys.executable, "-c", f"print({x})"], capture_output=True, text=True).stdout

    assert list(NUMBERS[:4].parallel_map(start_program)) == ["0\n", "1\n", "2\n", "3\n"]


def test_printing_does_not_break_anything():
    def noisy(x):
        print("hello", x)
        os.write(1, b"straight to file 1\n")
        return x

    assert NUMBERS.parallel_map(noisy).equals(NUMBERS)


def test_big_data_in_both_directions():
    big = pd.DataFrame({"n": range(8), "text": ["x" * 3_000_000] * 8})
    result = big.parallel_apply(lambda row: row["text"] + str(row["n"]), axis=1)
    assert [len(text) for text in result] == [3_000_001] * 8


def test_a_big_table_used_by_the_function():
    table = np.arange(2_000_000)
    assert NUMBERS.parallel_map(lambda x: table[x]).equals(NUMBERS)


def test_a_parallel_call_inside_a_parallel_call():
    def inner(group):
        return set(group.parallel_apply(lambda row: os.getpid(), axis=1)) == {os.getpid()}

    frame = pd.DataFrame({"k": [0, 1, 2, 3] * 5, "v": 1})
    assert frame.groupby("k").parallel_apply(inner).all()


def test_two_threads_at_once():
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(works())) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == [True] * 3


@pytest.mark.skipif(sys.platform != "linux", reason="os.fork is only safe on Linux")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_program_does_not_share_workers():
    assert works()
    child = os.fork()
    if child == 0:
        os._exit(0 if works() else 1)
    assert works()
    assert os.waitpid(child, 0)[1] == 0


# Workers stay up between calls, so they must not serve anything old


def test_an_edited_module_is_loaded_again(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(tmp_path)
    module = tmp_path / "edited_module.py"

    def use(x):
        import edited_module

        return edited_module.answer()

    module.write_text("def answer():\n    return 'old'\n")
    assert set(NUMBERS.parallel_map(use)) == {"old"}
    module.write_text("def answer():\n    return 'edited'\n")
    assert set(NUMBERS.parallel_map(use)) == {"edited"}


def test_only_your_own_modules_are_checked_for_edits(tmp_path, monkeypatch):
    """Checking the installed packages too would mean looking at thousands of files on every call."""
    monkeypatch.setenv("PYTHONUSERBASE", str(tmp_path / "user"))
    done = run_script(
        tmp_path,
        """
        import os, pathlib, site, sys
        import pandas as pd
        from pandarallel2 import pandarallel

        installed = pathlib.Path(site.getusersitepackages())  # `pip install --user` puts packages here
        own = pathlib.Path(f"{installed}-own")
        for folder in (installed, own):
            folder.mkdir(parents=True)
            sys.path.append(str(folder))
        (installed / "package.py").write_text("")
        (own / "module.py").write_text("answer = 'old'")

        def worker(x):
            import module, package
            return os.getpid(), module.answer

        pandarallel.initialize(nb_workers=2)
        numbers = pd.Series(range(100))
        before = set(numbers.parallel_map(worker))
        (installed / "package.py").write_text("# edited")
        assert set(numbers.parallel_map(worker)) <= before, "the workers were started again"
        # Python's cache files miss an edit within the same second that keeps the length of the file.
        (own / "module.py").write_text("answer = 'edited'")
        assert {answer for _, answer in numbers.parallel_map(worker)} == {"edited"}, "the edit was not noticed"
        """,
    )
    assert done.returncode == 0, done.stderr


def test_the_current_folder_is_followed(tmp_path, monkeypatch):
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "file.txt").write_text(name)
        monkeypatch.chdir(folder)
        assert set(NUMBERS.parallel_map(lambda x: Path("file.txt").read_text())) == {name}


def test_files_in_the_current_folder_do_not_disturb_the_start(tmp_path, monkeypatch):
    (tmp_path / "pickle.py").write_text("raise ImportError")
    monkeypatch.chdir(tmp_path)
    pandarallel.initialize(nb_workers=2)
    assert works()


def test_environment_variables_are_followed(monkeypatch):
    for value in ("one", "two"):
        monkeypatch.setenv("SOME_SETTING", value)
        assert set(NUMBERS.parallel_map(lambda x: os.environ["SOME_SETTING"])) == {value}
    monkeypatch.delenv("SOME_SETTING")
    assert set(NUMBERS.parallel_map(lambda x: "SOME_SETTING" in os.environ)) == {False}


def test_workers_nobody_needs_leave(monkeypatch):
    monkeypatch.setattr(_pool, "IDLE_SECONDS", 0.5)
    pandarallel.initialize(nb_workers=2)
    assert works()
    assert _pool._idle
    wait_until(lambda: all(worker.process.poll() is not None for worker in _pool._idle))
    assert works()


def test_workers_are_reused_even_after_an_error():
    assert works()
    before = {worker.process.pid for worker in _pool._idle}
    with pytest.raises(ZeroDivisionError):
        NUMBERS.parallel_map(divide)
    assert works()
    assert {worker.process.pid for worker in _pool._idle} >= before


# Whole programs


def test_a_plain_script_without_a_main_guard(tmp_path):
    (tmp_path / "neighbor.py").write_text("def double(x):\n    return 2 * x\n")
    done = run_script(
        tmp_path,
        """
        import math
        import neighbor
        import pandas as pd
        from pandarallel2 import pandarallel

        pandarallel.initialize(nb_workers=2)
        print("started")
        factor = 10

        class Point:
            def __init__(self, x):
                self.x = x

        def function(row):
            print("from the function")
            return Point(math.floor(neighbor.double(row.a)) * factor)

        points = pd.DataFrame({"a": [1, 2, 3]}).parallel_apply(function, axis=1)
        assert all(isinstance(p, Point) for p in points)
        print([p.x for p in points])
        """,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == "started\n[20, 40, 60]\n"
    assert done.stderr == "from the function\n" * 3


def test_workers_get_the_same_python_options(tmp_path):
    done = run_script(
        tmp_path,
        """
        import sys
        import pandas as pd
        from pandarallel2 import pandarallel

        pandarallel.initialize(nb_workers=2)
        print(set(pd.Series([1, 2]).parallel_map(lambda x: sys.flags.utf8_mode)))
        """,
        python=(sys.executable, "-X", f"utf8={1 - sys.flags.utf8_mode}"),
    )
    assert done.stdout == f"{{{1 - sys.flags.utf8_mode}}}\n", done.stderr


@pytest.mark.skipif(os.name != "nt", reason="Windows programs without a console")
def test_a_program_without_a_console(tmp_path):
    run_script(
        tmp_path,
        """
        import sys
        import pandas as pd
        from pathlib import Path
        from pandarallel2 import pandarallel

        def function(x):
            print("nobody can see this")
            return x + 1

        pandarallel.initialize(nb_workers=2, progress_bar=True)
        Path("answer").write_text(f"{sys.stderr} {list(pd.Series([1, 2]).parallel_map(function))}")
        """,
        python=(Path(sys.executable).with_name("pythonw.exe"),),
        stdout=None,
        stderr=None,
    )
    assert (tmp_path / "answer").read_text() == "None [2, 3]"


BUSY = """
import time
import pandas as pd
from pathlib import Path
from pandarallel2 import pandarallel

pandarallel.initialize(nb_workers=2)

def busy(x):
    while True:
        Path(f"beat{x}").write_text(str(time.time()))
        time.sleep(0.05)

pd.Series([0, 1]).parallel_map(busy)
"""


def wait_until(condition, seconds=50):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.05)


def test_no_worker_is_left_behind_when_the_program_is_killed(tmp_path):
    beats = [tmp_path / "beat0", tmp_path / "beat1"]
    program = run_script(tmp_path, BUSY, start_only=True, stdout=None, stderr=None)
    wait_until(lambda: all(beat.exists() for beat in beats))
    program.kill()
    program.wait()

    def silent():
        before = [beat.stat().st_mtime_ns for beat in beats]
        time.sleep(0.5)
        return [beat.stat().st_mtime_ns for beat in beats] == before

    wait_until(silent)


# Settings


def test_one_worker_means_plain_pandas():
    pandarallel.initialize(nb_workers=1)
    try:
        assert set(NUMBERS.parallel_map(lambda x: os.getpid())) == {os.getpid()}
    finally:
        pandarallel.initialize(nb_workers=2)


def test_a_program_packed_into_one_file_runs_plain_pandas(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)  # starting sys.executable would start that program again
    assert set(NUMBERS.parallel_map(lambda x: os.getpid())) == {os.getpid()}


def test_settings_of_the_original_are_accepted():
    pandarallel.initialize(1, 2, False, 0, False)
    pandarallel.initialize(shm_size_mb=1, nb_workers=2, progress_bar=False, verbose=0, use_memory_fs=False)
    with pytest.raises(TypeError):
        pandarallel.initialize(nb_worker=2)
    with pytest.raises(ValueError):
        pandarallel.initialize(nb_workers=0)


def test_warning_filters_do_not_load_packages_the_function_does_not_need(tmp_path, monkeypatch):
    """Big packages set filters for their own warnings. Loading them in every worker takes time and memory."""
    (tmp_path / "big_package.py").write_text("class BigWarning(UserWarning): pass")
    monkeypatch.syspath_prepend(tmp_path)
    import big_package

    def count_warnings(x):
        with warnings.catch_warnings(record=True) as seen:
            warnings.warn("careful", big_package.BigWarning)
        return len(seen)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", big_package.BigWarning)
        assert set(NUMBERS.parallel_map(lambda x: "big_package" in sys.modules)) == {False}
        assert set(NUMBERS.parallel_map(count_warnings)) == {0}


def test_each_worker_uses_one_math_thread(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert set(NUMBERS.parallel_map(lambda x: os.environ["OMP_NUM_THREADS"])) == {"1"}


def test_progress_bar(capsys):
    pandarallel.initialize(nb_workers=2, progress_bar=True)
    try:
        assert works()
        shown = capsys.readouterr().err
        assert "100/100" in shown and "100%" in shown and shown.endswith("\n")
        with pytest.raises(ZeroDivisionError):
            NUMBERS.parallel_map(divide)
        assert capsys.readouterr().err.endswith("\n")
    finally:
        pandarallel.initialize(nb_workers=2)


def test_progress_bar_moves_during_long_tasks(capsys, monkeypatch):
    monkeypatch.setattr(_methods, "TASKS_PER_WORKER", 1)
    pandarallel.initialize(nb_workers=2, progress_bar=True)
    try:
        NUMBERS[:20].parallel_map(lambda x: time.sleep(0.1))
        assert len(set(capsys.readouterr().err.split("\r"))) > 5
    finally:
        pandarallel.initialize(nb_workers=2)
