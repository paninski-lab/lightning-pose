"""Tests for lightning_pose.io.images."""

import pytest

from lightning_pose.io.images import IMAGE_SUFFIXES, is_image_file, list_image_files


class TestIsImageFile:
    """Test the function is_image_file."""

    @pytest.mark.parametrize('name', ['a.png', 'a.PNG', 'a.jpg', 'a.JPG', 'dir/a.JpEg'])
    def test_is_image_file_true(self, name):
        assert is_image_file(name)

    @pytest.mark.parametrize('name', ['a.mp4', 'a.csv', 'a.tif', 'a', 'png'])
    def test_is_image_file_false(self, name):
        assert not is_image_file(name)

    def test_is_image_file_custom_suffixes(self):
        assert is_image_file('a.tif', suffixes=('.tif',))
        assert not is_image_file('a.png', suffixes=('.tif',))

    def test_image_suffixes_are_lowercase_with_dot(self):
        assert all(s.startswith('.') and s == s.lower() for s in IMAGE_SUFFIXES)


class TestListImageFiles:
    """Test the function list_image_files."""

    def test_list_image_files_directory_sorted_and_filtered(self, tmp_path):
        for name in ['b.png', 'a.JPG', 'c.jpeg', 'd.mp4', 'notes.txt']:
            (tmp_path / name).touch()
        (tmp_path / 'sub.png').mkdir()  # a directory with an image-like name is ignored
        assert list_image_files(tmp_path) == [
            tmp_path / 'a.JPG', tmp_path / 'b.png', tmp_path / 'c.jpeg',
        ]

    def test_list_image_files_single_file(self, tmp_path):
        (tmp_path / 'a.png').touch()
        assert list_image_files(str(tmp_path / 'a.png')) == [tmp_path / 'a.png']

    def test_list_image_files_non_image_file(self, tmp_path):
        (tmp_path / 'a.csv').touch()
        assert list_image_files(tmp_path / 'a.csv') == []

    def test_list_image_files_missing_path(self, tmp_path):
        assert list_image_files(tmp_path / 'missing') == []

    def test_list_image_files_directory_without_images(self, tmp_path):
        (tmp_path / 'a.mp4').touch()
        assert list_image_files(tmp_path) == []

    def test_list_image_files_not_recursive(self, tmp_path):
        (tmp_path / 'sub').mkdir()
        (tmp_path / 'sub' / 'a.png').touch()
        assert list_image_files(tmp_path) == []
