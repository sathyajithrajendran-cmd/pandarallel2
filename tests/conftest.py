import pytest

from pandarallel2 import pandarallel

pytest.register_assert_rewrite("helpers")  # so that a failure shows what differs


@pytest.fixture(autouse=True, scope="session")
def two_workers():
    pandarallel.initialize(nb_workers=2)
