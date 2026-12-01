"""Shared pytest setup: isolate every test from the developer's personal config and data folder.

- load_config() without an explicit path reads tests/fixtures/test_config.yaml (not the shipped
  config.yaml, and never <project>/data/user_config.yaml).
- The active data_dir/logs_dir point at a fresh temp folder per test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvice.logger import set_logs_dir
from jarvice.paths import SOURCE_ROOT, AppPaths, set_active_paths

TEST_CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "test_config.yaml"


@pytest.fixture(autouse=True)
def jarvice_test_paths(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    data_dir = tmp_path_factory.mktemp("jarvice_user_data")
    paths = AppPaths(
        app_dir=SOURCE_ROOT,
        resource_dir=SOURCE_ROOT,
        data_dir=data_dir,
        logs_dir=data_dir / "logs",
        models_dir=data_dir / "no_bundled_models",
        default_config_path=TEST_CONFIG_PATH,
        frozen=False,
        data_dir_source="pytest temp folder",
    )
    set_active_paths(paths)
    set_logs_dir(None)
    yield paths
    set_active_paths(None)
    set_logs_dir(None)
