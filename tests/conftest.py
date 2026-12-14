"""
Global test configuration and fixtures.

This module provides pytest fixtures for test database setup, storage isolation,
and other common testing utilities.
"""

import os

# Cap CPU threads for the whole test process BEFORE torch is imported anywhere:
# torch otherwise spawns one intra-op thread per core inside every test, and a
# single pytest run then saturates the shared dev box. Override with
# POTIONUI_TEST_THREADS (0 = leave the environment alone).
_test_threads = os.environ.get("POTIONUI_TEST_THREADS", "2")
if _test_threads != "0":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_var, _test_threads)

import pytest
import sqlite3
import tempfile
import threading
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Generator
from unittest.mock import Mock


def pytest_collection_modifyitems(config, items):
    """Gate opt-in test categories behind explicit environment variables.

    `requires_gpu` needs a real CUDA device AND explicit opt-in
    (`POTIONUI_GPU_TESTS=1`) even when one is present - this box's GPU is
    shared, so a plain `pytest tests/` must never touch it. `requires_models`
    needs real model weights on disk AND explicit opt-in
    (`POTIONUI_MODEL_TESTS=1`) - `models/checkpoints` etc. are symlinks into
    the production depot, and no test may read it by default.
    """
    gpu_ok = os.environ.get("POTIONUI_GPU_TESTS") == "1"
    if gpu_ok:
        import torch
        gpu_ok = torch.cuda.is_available()
    models_ok = os.environ.get("POTIONUI_MODEL_TESTS") == "1"

    skip_gpu = pytest.mark.skip(reason="requires_gpu: set POTIONUI_GPU_TESTS=1 on a CUDA host to run")
    skip_models = pytest.mark.skip(reason="requires_models: set POTIONUI_MODEL_TESTS=1 to run against real model files")

    for item in items:
        if "requires_gpu" in item.keywords and not gpu_ok:
            item.add_marker(skip_gpu)
        if "requires_models" in item.keywords and not models_ok:
            item.add_marker(skip_models)


class TestDatabase:
    """Test database that uses in-memory SQLite"""

    def __init__(self):
        self.db_path = ":memory:"
        self._connection = None
        self._guard = threading.RLock()
        self._initialize_connection()

    def _initialize_connection(self):
        """Initialize the database connection"""
        self._connection = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30.0
        )
        self._connection.row_factory = sqlite3.Row

        # For in-memory database, we don't need WAL mode
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 30000")

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        with self._guard:
            connection = self._connection
            if connection is None:
                raise sqlite3.ProgrammingError("test database is closed")
            yield connection

    @contextmanager
    def get_cursor(self) -> Generator[sqlite3.Cursor, None, None]:
        """Get a database cursor with automatic transaction management"""
        with self._guard, self.get_connection() as conn:
            cursor = conn.cursor()
            try:
                yield cursor
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()

    def close(self):
        with self._guard:
            if self._connection:
                self._connection.close()
                self._connection = None

    @classmethod
    def from_template(cls) -> "TestDatabase":
        from tests.fixtures.db_template import load_template_into_connection

        instance = cls.__new__(cls)
        instance.db_path = ":memory:"
        instance._guard = threading.RLock()
        instance._connection = load_template_into_connection()
        return instance


@pytest.fixture(autouse=True)
def _restore_runtime_flags():
    import sys

    flags_module = sys.modules.get("src.platform.settings.runtime_flags")
    saved_values = dict(flags_module.runtime_flag_values()) if flags_module else None
    yield
    flags_module = sys.modules.get("src.platform.settings.runtime_flags")
    if flags_module is not None:
        live = flags_module.runtime_flag_values()
        if saved_values is None:
            flags_module.reset_runtime_flags()
        else:
            live.clear()
            live.update(saved_values)


@pytest.fixture(autouse=True)
def _close_database_pool():
    import sys

    yield
    database_module = sys.modules.get("src.platform.database.database")
    if database_module is not None:
        database_module.Database.close_pool()


@pytest.fixture(autouse=True)
def _plentiful_host_ram(monkeypatch):
    from src.platform.runtime.model_lifecycle import lifecycle
    from src.platform.runtime.native.memory import residency
    from src.platform.runtime.system_memory import SystemMemory

    gb = 1024**3

    def plentiful() -> SystemMemory:
        return SystemMemory(total=int(256 * gb), available=int(200 * gb))

    monkeypatch.setattr(lifecycle, "get_system_memory", plentiful)
    monkeypatch.setattr(residency, "get_system_memory", plentiful)


@pytest.fixture(scope="session", autouse=True)
def ephemeral_credential_key():
    """Give the whole test session a throwaway encryption key.

    Without this, the first test that touches a credential store resolves the
    key from disk - and, finding none, generates one under the real storage
    directory. Handing the session a key through the environment means nothing
    is ever written there. Tests that exercise key resolution itself clear these
    variables for their own scope.
    """
    from src.platform.security.secrets import ENV_KEY, configure_secret_cipher, generate_key

    previous = os.environ.get(ENV_KEY)
    os.environ[ENV_KEY] = generate_key().decode("ascii")
    configure_secret_cipher(None)
    yield
    configure_secret_cipher(None)
    if previous is None:
        os.environ.pop(ENV_KEY, None)
    else:
        os.environ[ENV_KEY] = previous


@pytest.fixture(scope="session")
def test_db_path(tmp_path_factory):
    """
    Create a temporary database path for the test session.

    This fixture provides a temporary directory for SQLite database files
    that will be cleaned up after the test session.

    Returns:
        Path: Temporary database file path
    """
    temp_dir = tmp_path_factory.mktemp("test_db")
    db_path = temp_dir / "test.db"
    return str(db_path)


@pytest.fixture(scope="function")
def test_db():
    """
    Create a fresh in-memory test database for each test.

    This fixture provides an isolated database instance for each test,
    with the full schema loaded from the shared migration template (see
    tests/fixtures/db_template.py) instead of replaying migrations.

    Yields:
        TestDatabase: Fresh database instance with schema
    """
    test_database = TestDatabase.from_template()

    yield test_database

    # Clean up
    test_database.close()


@pytest.fixture(scope="function")
def db(test_db):
    """
    Alias for test_db fixture for convenience.

    Provides a fresh database with auto-cleanup for each test.
    Use this fixture when you need a clean database state.

    Yields:
        TestDatabase: Fresh database instance with schema
    """
    yield test_db


@pytest.fixture(scope="function")
def mock_db():
    """
    Mock the global db instance to use test database.

    This fixture patches the global database instance so that all
    code using the global db will use the test database instead, with the
    full schema loaded from the shared migration template (see
    tests/fixtures/db_template.py) instead of replaying migrations.

    Yields:
        TestDatabase: Test database patched into global scope
    """
    from src.platform.database.testing import use_database

    test_database = TestDatabase.from_template()

    with use_database(test_database):
        yield test_database

    test_database.close()


@pytest.fixture(scope="function")
def test_storage(tmp_path):
    """
    Provide a temporary storage directory for test files.

    Creates a temporary directory structure matching the production layout:
    - storage/generations/
    - storage/tmp/
    - storage/models/

    The directory is automatically cleaned up after the test.

    Args:
        tmp_path: pytest fixture providing temporary directory

    Returns:
        Path: Temporary storage directory path
    """
    storage_dir = tmp_path / "test_storage"
    storage_dir.mkdir()

    # Create subdirectories
    (storage_dir / "generations").mkdir()
    (storage_dir / "tmp").mkdir()
    (storage_dir / "models").mkdir()

    # Set environment variable so FileStore uses test storage
    old_storage_path = os.environ.get('POTIONUI_STORAGE_PATH')
    os.environ['POTIONUI_STORAGE_PATH'] = str(storage_dir)

    yield storage_dir

    # Restore original environment variable
    if old_storage_path is not None:
        os.environ['POTIONUI_STORAGE_PATH'] = old_storage_path
    elif 'POTIONUI_STORAGE_PATH' in os.environ:
        del os.environ['POTIONUI_STORAGE_PATH']

    # Cleanup is automatic via tmp_path


@pytest.fixture(scope="function")
def file_service(test_storage):
    """
    Provide a FileStore instance configured with test storage.

    This fixture creates a FileStore that uses isolated test storage,
    ensuring file operations don't affect production data.

    Args:
        test_storage: Temporary storage directory fixture

    Returns:
        FileStore: Configured service instance
    """
    from src.platform.filesystem.file_store import FileStore

    service = FileStore(base_storage_dir=str(test_storage))
    return service


@pytest.fixture
def mock_settings():
    """
    Mock settings manager fixture for dependency injection.

    Provides a mock object that can be configured to return
    specific settings values for testing.

    Returns:
        Mock: Mock settings manager instance
    """
    return Mock()


# Import all fixtures from fixture modules so they're available to tests
pytest_plugins = [
    'tests.fixtures.preset_fixtures',
    'tests.fixtures.image_fixtures',
    'tests.fixtures.mesh_fixtures',
    'tests.fixtures.audio_fixtures',
    'tests.fixtures.kernel_capabilities',
]