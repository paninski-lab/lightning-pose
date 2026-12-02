"""Test lightning_pose.io.paths."""

from pathlib import Path

import pytest
from omegaconf import DictConfig

from lightning_pose.io.paths import (
    get_context_img_paths,
    resolve_path,
    return_absolute_data_paths,
    return_absolute_path,
)


class TestReturnAbsoluteDataPaths:
    """Test the function return_absolute_data_paths."""

    def test_return_absolute_data_paths_missing_video_dir_ok(self, tmp_path):
        cfg = DictConfig({'data_dir': str(tmp_path), 'video_dir': 'videos'})
        data_dir, video_dir = return_absolute_data_paths(cfg)
        assert data_dir == str(tmp_path)
        assert video_dir == str(tmp_path / 'videos')

    def test_return_absolute_data_paths_null_video_dir(self, tmp_path):
        cfg = DictConfig({'data_dir': str(tmp_path), 'video_dir': None})
        assert return_absolute_data_paths(cfg) == (str(tmp_path), None)

    def test_return_absolute_data_paths_absolute_video_dir(self, tmp_path):
        cfg = DictConfig({'data_dir': str(tmp_path), 'video_dir': str(tmp_path / 'elsewhere')})
        assert return_absolute_data_paths(cfg)[1] == str(tmp_path / 'elsewhere')

    def test_return_absolute_data_paths_missing_data_dir_fails(self, tmp_path):
        cfg = DictConfig({'data_dir': str(tmp_path / 'missing'), 'video_dir': 'videos'})
        with pytest.raises(OSError):
            return_absolute_data_paths(cfg)


class TestResolvePath:
    """Test the function resolve_path."""

    def test_resolve_path_relative_to_root(self, tmp_path):
        (tmp_path / 'labels.csv').touch()
        assert resolve_path('labels.csv', tmp_path) == tmp_path / 'labels.csv'

    def test_resolve_path_absolute(self, tmp_path):
        root = tmp_path / 'root'
        root.mkdir()
        (tmp_path / 'labels.csv').touch()
        assert resolve_path(tmp_path / 'labels.csv', root) == tmp_path / 'labels.csv'

    def test_resolve_path_prefers_root_over_cwd(self, tmp_path, monkeypatch):
        root = tmp_path / 'root'
        root.mkdir()
        (root / 'labels.csv').touch()
        (tmp_path / 'labels.csv').touch()
        monkeypatch.chdir(tmp_path)
        assert resolve_path('labels.csv', root) == root / 'labels.csv'

    def test_resolve_path_falls_back_to_cwd(self, tmp_path, monkeypatch):
        root = tmp_path / 'root'
        root.mkdir()
        (tmp_path / 'labels.csv').touch()
        monkeypatch.chdir(tmp_path)
        assert resolve_path('labels.csv', root) == Path('labels.csv')

    def test_resolve_path_missing_lists_locations(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='labels.csv.*looked in'):
            resolve_path('labels.csv', tmp_path)


class TestReturnAbsolutePath:
    """Test the return_absolute_path function."""

    def test_returns_absolute_path_unchanged(self, tmp_path):
        """Absolute paths that exist are returned as-is."""
        result = return_absolute_path(str(tmp_path))
        assert result == str(tmp_path)

    def test_raises_for_nonexistent_absolute_path(self, tmp_path):
        """Raises OSError when an absolute path does not exist."""
        missing = str(tmp_path / 'does_not_exist')
        with pytest.raises(OSError, match='is not a valid path'):
            return_absolute_path(missing)

    def test_relative_path_resolved_from_cwd(self, tmp_path, monkeypatch):
        """Relative path is resolved n_dirs_back from cwd and returned when it exists."""
        # build a fake cwd that is n_dirs_back=1 below tmp_path
        fake_cwd = tmp_path / 'a'
        fake_cwd.mkdir()
        target = tmp_path / 'data'
        target.mkdir()
        monkeypatch.chdir(fake_cwd)

        result = return_absolute_path('data', n_dirs_back=1)
        assert result == str(target)

    def test_relative_path_raises_when_resolved_path_missing(self, tmp_path, monkeypatch):
        """Raises OSError when the resolved relative path does not exist."""
        fake_cwd = tmp_path / 'a'
        fake_cwd.mkdir()
        monkeypatch.chdir(fake_cwd)

        with pytest.raises(OSError, match='is not a valid path'):
            return_absolute_path('nonexistent_dir', n_dirs_back=1)

    def test_multirun_strips_extra_dir(self, tmp_path, monkeypatch):
        """When the resolved parent directory is named 'multirun', one extra level is removed."""
        # structure: tmp_path/multirun/run1  →  cwd
        # with n_dirs_back=1, naive resolution → tmp_path/multirun
        # but multirun stripping should give → tmp_path
        multirun_dir = tmp_path / 'multirun'
        run_dir = multirun_dir / 'run1'
        run_dir.mkdir(parents=True)
        target = tmp_path / 'data'
        target.mkdir()
        monkeypatch.chdir(run_dir)

        result = return_absolute_path('data', n_dirs_back=1)
        assert result == str(target)


def test_get_context_img_paths():
    assert get_context_img_paths(Path("a/b/c/img_2.png")) == [
        Path("a/b/c/img_0.png"),
        Path("a/b/c/img_1.png"),
        Path("a/b/c/img_2.png"),
        Path("a/b/c/img_3.png"),
        Path("a/b/c/img_4.png"),
    ]

    assert get_context_img_paths(Path("a/b/c/img_0200.png")) == [
        Path("a/b/c/img_0198.png"),
        Path("a/b/c/img_0199.png"),
        Path("a/b/c/img_0200.png"),
        Path("a/b/c/img_0201.png"),
        Path("a/b/c/img_0202.png"),
    ]

    # Test negative indices floored to 0.
    assert get_context_img_paths(Path("a/b/c/img_1.png")) == [
        Path("a/b/c/img_0.png"),
        Path("a/b/c/img_0.png"),
        Path("a/b/c/img_1.png"),
        Path("a/b/c/img_2.png"),
        Path("a/b/c/img_3.png"),
    ]
