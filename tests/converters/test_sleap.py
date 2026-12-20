"""Test the sleap converter's convert function and its private extraction helpers."""

import io
import json
from pathlib import Path
from typing import cast

import h5py
import numpy as np
import numpy.lib.recfunctions as rfn
import pytest
from PIL import Image

from lightning_pose.converters.sleap import (
    _extract_frames,
    _extract_labels,
    _extract_video_names,
    _get_skeleton_keypoints,
    convert,
)


def _make_pkg_slp(
    path,
    video_filename='vid1.mp4',
    keypoints=('nose', 'tail'),
    include_frames=True,
    include_labels=True,
    json_attrs_as_bytes=False,
    node_order=None,
    skeleton_idxs=(0,),
    include_skeleton_field=True,
):
    """Build a minimal single-video, single-instance .pkg.slp file for testing.

    Args:
        keypoints: keypoint names in the skeleton's node order, i.e. the order of the points.
        node_order: the names in the order of the file's global node list; defaults to
            ``keypoints``.
        skeleton_idxs: skeleton of each instance; every instance has the same two points.
        include_skeleton_field: whether instances say which skeleton they use.
        json_attrs_as_bytes: some SLEAP export versions write ``json`` attributes using a
            fixed-length HDF5 string dtype, which h5py reads back as ``numpy.bytes_`` rather
            than ``str``. Set this to reproduce that shape.
    """
    def _set_json_attr(dataset, obj):
        encoded = json.dumps(obj)
        if json_attrs_as_bytes:
            dataset.attrs.create('json', data=np.bytes_(encoded.encode('utf-8')))
        else:
            dataset.attrs['json'] = encoded

    png_bytes = io.BytesIO()
    Image.new('RGB', (2, 2)).save(png_bytes, format='PNG')
    png_array = np.frombuffer(png_bytes.getvalue(), dtype=np.uint8)

    with h5py.File(path, 'w') as f:
        source_video = f.create_dataset('video0/source_video', data=[0])
        _set_json_attr(source_video, {'backend': {'filename': video_filename}})
        f.create_dataset('video0/frame_numbers', data=np.array([0], dtype='i8'))

        if include_frames:
            video_ds = f.create_dataset(
                'video0/video', shape=(1,), dtype=h5py.special_dtype(vlen=np.uint8),
            )
            video_ds[0] = png_array

        if include_labels:
            frames_dtype = np.dtype([('frame_id', 'i8'), ('video', 'i8'), ('frame_idx', 'i8')])
            f.create_dataset('frames', data=np.array([(0, 0, 0)], dtype=frames_dtype))

            points_dtype = np.dtype(
                [('x', 'f8'), ('y', 'f8'), ('visible', 'bool'), ('complete', 'bool')],
            )
            points = np.array(
                [(10.0, 20.0, True, True), (30.0, 40.0, True, True)], dtype=points_dtype,
            )
            f.create_dataset('points', data=points)

            instances_dtype = np.dtype([
                ('frame_id', 'i8'),
                ('skeleton', 'u4'),
                ('point_id_start', 'i8'),
                ('point_id_end', 'i8'),
            ])
            instances = np.array(
                [(0, skeleton_idx, 0, 2) for skeleton_idx in skeleton_idxs], dtype=instances_dtype,
            )
            if not include_skeleton_field:
                instances = rfn.drop_fields(instances, 'skeleton', usemask=False)
            f.create_dataset('instances', data=instances)

            node_order = list(node_order or keypoints)
            skeleton = {'nodes': [{'id': node_order.index(kp)} for kp in keypoints]}
            metadata = f.create_dataset('metadata', data=[0])
            _set_json_attr(metadata, {
                'nodes': [{'name': kp} for kp in node_order],
                'skeletons': [skeleton] * (max(skeleton_idxs) + 1),
            })


class TestExtractVideoNames:
    """Test the function _extract_video_names."""

    def test_extracts_source_video_filename(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file)
        assert _extract_video_names(slp_file) == {'video0': 'vid1.mp4'}

    def test_no_videos_returns_empty_dict(self, tmp_path):
        slp_file = tmp_path / 'empty.pkg.slp'
        with h5py.File(slp_file, 'w'):
            pass
        assert _extract_video_names(slp_file) == {}


class TestExtractFrames:
    """Test the function _extract_frames."""

    def test_writes_frame_images(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file)
        lp_dir = tmp_path / 'lp_dir'

        _extract_frames(slp_file, lp_dir)

        assert (lp_dir / 'labeled-data' / 'vid1' / 'img00000000.png').exists()

    def test_no_video_groups_raises(self, tmp_path):
        slp_file = tmp_path / 'empty.pkg.slp'
        with h5py.File(slp_file, 'w'):
            pass

        with pytest.raises(RuntimeError, match='could not find image data'):
            _extract_frames(slp_file, tmp_path / 'lp_dir')

    def test_no_embedded_pixels_writes_nothing(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, include_frames=False, include_labels=False)
        lp_dir = tmp_path / 'lp_dir'

        _extract_frames(slp_file, lp_dir)

        assert list((lp_dir / 'labeled-data' / 'vid1').iterdir()) == []


class TestGetSkeletonKeypoints:
    """Test the function _get_skeleton_keypoints."""

    def test_uses_skeleton_order_not_global_order(self):
        metadata = {
            'nodes': [{'name': 'B'}, {'name': 'A'}],
            'skeletons': [{'nodes': [{'id': 1}, {'id': 0}]}],
        }
        assert _get_skeleton_keypoints(metadata, 0) == ['A', 'B']

    def test_matching_orders(self):
        metadata = {
            'nodes': [{'name': 'A'}, {'name': 'B'}],
            'skeletons': [{'nodes': [{'id': 0}, {'id': 1}]}],
        }
        assert _get_skeleton_keypoints(metadata, 0) == ['A', 'B']

    def test_uses_requested_skeleton_and_its_subset_of_nodes(self):
        metadata = {
            'nodes': [{'name': 'A'}, {'name': 'B'}, {'name': 'C'}],
            'skeletons': [{'nodes': [{'id': 0}]}, {'nodes': [{'id': 2}, {'id': 1}]}],
        }
        assert _get_skeleton_keypoints(metadata, 1) == ['C', 'B']


class TestExtractLabels:
    """Test the function _extract_labels."""

    @pytest.mark.parametrize('frame_numbers', [(0, 705), (0,), ()])
    def test_matches_labels_by_frame_number(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        frame_numbers: tuple[int, ...],
    ) -> None:
        """Frame 705 was labeled before frame 0 and may have no embedded image."""
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, keypoints=('nose',), skeleton_idxs=(0, 0), include_frames=False)
        with h5py.File(slp_file, 'a') as f:
            del f['video0/frame_numbers']
            f.create_dataset('video0/frame_numbers', data=frame_numbers)
            frames_dtype = cast(h5py.Dataset, f['frames']).dtype
            del f['frames']
            f.create_dataset('frames', data=np.array([(0, 0, 705), (1, 0, 0)], dtype=frames_dtype))
            # one point per instance, in labeling order
            cast(h5py.Dataset, f['instances'])[:] = [(0, 0, 0, 1), (1, 0, 1, 2)]

        df = _extract_labels(slp_file)

        if not frame_numbers:
            assert df is None
            assert caplog.messages == ['vid1.mp4: instances skipped for missing images: 2']
            return

        assert df is not None
        assert df.loc['labeled-data/vid1/img00000000.png'].tolist() == [30.0, 40.0]
        if 705 in frame_numbers:
            assert df.loc['labeled-data/vid1/img00000705.png'].tolist() == [10.0, 20.0]
        else:
            assert len(df) == 1
            assert caplog.messages == ['vid1.mp4: instances skipped for missing images: 1']

    def test_extracts_keypoints(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, include_frames=False)

        df = _extract_labels(slp_file)

        assert df is not None
        assert list(df.index) == ['labeled-data/vid1/img00000000.png']
        assert df.loc[
            'labeled-data/vid1/img00000000.png', ('lightning_tracker', 'nose', 'x')
        ] == 10.0
        assert df.loc[
            'labeled-data/vid1/img00000000.png', ('lightning_tracker', 'tail', 'y')
        ] == 40.0

    def test_extracts_keypoints_with_bytes_json_attrs(self, tmp_path):
        # regression test: some SLEAP export versions store the `json` attribute using a
        # fixed-length HDF5 string dtype, which h5py reads back as numpy.bytes_ rather than
        # str; str() on that value returns its repr (e.g. "b'{...}'") instead of decoding it
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, include_frames=False, json_attrs_as_bytes=True)

        df = _extract_labels(slp_file)

        assert df is not None
        assert list(df.index) == ['labeled-data/vid1/img00000000.png']
        assert df.loc[
            'labeled-data/vid1/img00000000.png', ('lightning_tracker', 'nose', 'x')
        ] == 10.0

    @pytest.mark.parametrize('node_order', [('nose', 'tail'), ('tail', 'nose')])
    def test_names_follow_skeleton_order(self, tmp_path, node_order):
        # regression test: names were taken from the global node list, so a file whose skeleton
        # orders its nodes differently had its keypoints saved under each other's names
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, include_frames=False, node_order=node_order)

        df = _extract_labels(slp_file)

        assert df is not None
        row = df.loc['labeled-data/vid1/img00000000.png', 'lightning_tracker']
        assert row['nose'].tolist() == [10.0, 20.0]
        assert row['tail'].tolist() == [30.0, 40.0]

    def test_multiple_skeletons_raises(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, include_frames=False, skeleton_idxs=(0, 1))

        with pytest.raises(ValueError, match='2 different skeletons'):
            _extract_labels(slp_file)

    @pytest.mark.parametrize('node_order', [('nose', 'tail'), ('tail', 'nose')])
    def test_no_skeleton_field_single_skeleton(self, tmp_path, node_order):
        # regression test: instances without a skeleton field were all skipped with a warning
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(
            slp_file, include_frames=False, node_order=node_order, include_skeleton_field=False,
        )

        df = _extract_labels(slp_file)

        assert df is not None
        assert list(df.index) == ['labeled-data/vid1/img00000000.png']
        row = df.loc['labeled-data/vid1/img00000000.png', 'lightning_tracker']
        assert row['nose'].tolist() == [10.0, 20.0]
        assert row['tail'].tolist() == [30.0, 40.0]

    def test_no_skeleton_field_multiple_skeletons_raises(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(
            slp_file, include_frames=False, skeleton_idxs=(0, 1), include_skeleton_field=False,
        )

        with pytest.raises(ValueError, match='no skeleton field and the file defines 2 skeletons'):
            _extract_labels(slp_file)

    def test_no_instances_returns_none(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file, include_frames=False, include_labels=False)
        frames_dtype = np.dtype([('frame_id', 'i8'), ('video', 'i8'), ('frame_idx', 'i8')])
        points_dtype = np.dtype(
            [('x', 'f8'), ('y', 'f8'), ('visible', 'bool'), ('complete', 'bool')],
        )
        instances_dtype = np.dtype(
            [('frame_id', 'i8'), ('point_id_start', 'i8'), ('point_id_end', 'i8')],
        )
        with h5py.File(slp_file, 'a') as f:
            f.create_dataset('frames', data=np.zeros(0, dtype=frames_dtype))
            f.create_dataset('points', data=np.zeros(0, dtype=points_dtype))
            f.create_dataset('instances', data=np.zeros(0, dtype=instances_dtype))

        assert _extract_labels(slp_file) is None


class TestConvert:
    """Test the function convert."""

    def test_convert_writes_frames_and_labels(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file)
        lp_dir = tmp_path / 'lp_dir'

        convert(slp_file, lp_dir)

        assert (lp_dir / 'labeled-data' / 'vid1' / 'img00000000.png').exists()
        assert (lp_dir / 'CollectedData.csv').exists()

    def test_missing_slp_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            convert(tmp_path / 'does_not_exist.pkg.slp', tmp_path / 'lp_dir')

    def test_same_slp_file_and_lp_dir_raises(self, tmp_path):
        slp_file = tmp_path / 'project.pkg.slp'
        _make_pkg_slp(slp_file)
        with pytest.raises(ValueError, match='cannot be the same'):
            convert(slp_file, slp_file)
