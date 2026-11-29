from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True, scope="session")
def isolated_data_directory(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HACKATHON_DATA", str(tmp_path_factory.mktemp("data")))
        patch.setenv("HK_RUN_DIRECTORY", str(tmp_path_factory.mktemp("run")))
        yield
