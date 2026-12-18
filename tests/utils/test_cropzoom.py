import copy
import filecmp
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
from moviepy import ImageSequenceClip, VideoClip, VideoFileClip
from omegaconf import OmegaConf
from PIL import Image

from lightning_pose.utils.cropzoom import (
    _compute_bbox_df,
    _crop_image,
    _crop_video_moviepy,
    _fill_invalid_bboxes,
    crop_labeled_frames,
    crop_video,
    generate_bbox,
    smooth_bbox,
)

from ..fetch_test_data import fetch_test_data_if_needed


class TestCropImage:
    """Test the _crop_image function."""

    def _make_image(self, tmp_path: Path, size: tuple[int, int] = (100, 80)) -> Path:
        """Save a solid-color RGB image and return its path."""
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :] = [10, 20, 30]
        img_path = tmp_path / 'source.png'
        Image.fromarray(arr).save(img_path)
        return img_path

    def test_saves_cropped_image(self, tmp_path):
        """Cropped image is written to the specified output path."""
        img_path = self._make_image(tmp_path)
        out_path = tmp_path / 'out' / 'cropped.png'
        _crop_image(img_path, (10, 10, 50, 40), out_path)
        assert out_path.exists()

    def test_output_has_correct_size(self, tmp_path):
        """Saved image dimensions match the bounding box."""
        img_path = self._make_image(tmp_path)
        bbox = (10, 5, 60, 45)  # width=50, height=40
        out_path = tmp_path / 'cropped.png'
        _crop_image(img_path, bbox, out_path)
        result = Image.open(out_path)
        assert result.size == (50, 40)

    def test_creates_parent_directories(self, tmp_path):
        """Parent directories of the output path are created automatically."""
        img_path = self._make_image(tmp_path)
        out_path = tmp_path / 'a' / 'b' / 'c' / 'cropped.png'
        _crop_image(img_path, (0, 0, 10, 10), out_path)
        assert out_path.exists()

    def test_pixel_values_preserved(self, tmp_path):
        """Pixels in the cropped region match the original image."""
        img_path = self._make_image(tmp_path, size=(100, 100))
        bbox = (20, 30, 70, 80)
        out_path = tmp_path / 'cropped.png'
        _crop_image(img_path, bbox, out_path)
        original = np.array(Image.open(img_path).crop(bbox))
        cropped = np.array(Image.open(out_path))
        assert np.array_equal(original, cropped)


class TestComputeBboxDf:
    """Test the _compute_bbox_df function."""

    @pytest.fixture
    def pred_df(self) -> pd.DataFrame:
        """Minimal two-keypoint, three-frame prediction DataFrame."""
        columns = pd.MultiIndex.from_tuples(
            [
                ('scorer', 'kp0', 'x'),
                ('scorer', 'kp0', 'y'),
                ('scorer', 'kp0', 'likelihood'),
                ('scorer', 'kp1', 'x'),
                ('scorer', 'kp1', 'y'),
                ('scorer', 'kp1', 'likelihood'),
            ],
            names=['scorer', 'bodyparts', 'coords'],
        )
        data = [
            [10.0, 20.0, 0.9, 30.0, 40.0, 0.8],
            [15.0, 25.0, 0.9, 35.0, 45.0, 0.8],
            [20.0, 30.0, 0.9, 40.0, 50.0, 0.8],
        ]
        return pd.DataFrame(data, columns=columns)

    def test_raises_when_both_modes_provided(self, pred_df):
        """Raises ValueError when crop_ratio and crop_height/width are both given."""
        with pytest.raises(ValueError, match='not both'):
            _compute_bbox_df(pred_df, [], crop_ratio=2.0, crop_height=100, crop_width=100)

    def test_raises_when_neither_mode_provided(self, pred_df):
        """Raises ValueError when neither crop_ratio nor crop_height/width are given."""
        with pytest.raises(ValueError, match='must be provided'):
            _compute_bbox_df(pred_df, [])


class TestComputeBboxDfConfidence:
    """Test the confidence and non-finite handling of _compute_bbox_df."""

    @pytest.fixture
    def pred_df(self) -> pd.DataFrame:
        """Three keypoints; frame 0 is clean, frame 1 has one NaN, frame 2 has low likelihood."""
        columns = pd.MultiIndex.from_tuples(
            [('s', kp, c) for kp in ('a', 'b', 'c') for c in ('x', 'y', 'likelihood')],
            names=['scorer', 'bodyparts', 'coords'],
        )
        nan = np.nan
        data = [
            [0.0, 0.0, 0.9, 10.0, 10.0, 0.9, 20.0, 20.0, 0.9],
            [0.0, 0.0, 0.9, 10.0, 10.0, 0.9, nan, nan, 0.9],
            [0.0, 0.0, 0.9, 10.0, 10.0, 0.9, 500.0, 500.0, 0.1],
        ]
        return pd.DataFrame(data, columns=columns, index=pd.Index(['f0', 'f1', 'f2']))

    def test_nan_anchor_is_ignored_at_default_threshold(self, pred_df):
        """A NaN anchor is dropped even with no threshold, rather than giving a garbage box."""
        bbox_df = _compute_bbox_df(pred_df, [], crop_ratio=1.0)
        # frame 1 uses a and b only: span 10, centre 5
        assert bbox_df.loc['f1'].tolist() == [0, 0, 10, 10]
        assert bbox_df.dtypes.eq(np.int64).all()

    def test_low_likelihood_used_at_default_threshold(self, pred_df):
        """With threshold 0 a low-likelihood anchor still counts."""
        bbox_df = _compute_bbox_df(pred_df, [], crop_ratio=1.0)
        assert bbox_df.loc['f2', 'h'] == 500

    def test_threshold_drops_low_likelihood_anchor(self, pred_df):
        """With a threshold the low-likelihood anchor no longer sets the box."""
        bbox_df = _compute_bbox_df(pred_df, [], crop_ratio=1.0, confidence_thresh=0.5)
        assert bbox_df.loc['f2'].tolist() == [0, 0, 10, 10]

    def test_too_few_usable_anchors_gives_nan_row(self, pred_df):
        """A frame left with one usable anchor is NaN for the fallback step."""
        pred_df.loc['f2', ('s', 'b', 'likelihood')] = 0.1
        bbox_df = _compute_bbox_df(pred_df, [], crop_ratio=1.0, confidence_thresh=0.5)
        assert bbox_df.loc['f2'].isna().all()
        assert not bbox_df.loc['f0'].isna().any()

    def test_threshold_without_likelihood_raises(self, pred_df):
        """A positive threshold needs likelihood columns."""
        no_lik = pred_df.drop(columns='likelihood', level='coords')
        with pytest.raises(ValueError, match='likelihood'):
            _compute_bbox_df(no_lik, [], crop_ratio=1.0, confidence_thresh=0.5)

    def test_matches_keypoint_bbox_stage(self, pred_df):
        """Offline boxes equal those of KeypointBboxStage for frames with usable anchors."""
        import torch

        from lightning_pose.pipelines.stages import KeypointBboxStage

        thresh = 0.5
        bbox_df = _compute_bbox_df(pred_df, [], crop_ratio=1.5, confidence_thresh=thresh)
        xy = [pred_df.xs(c, axis=1, level='coords').to_numpy() for c in ('x', 'y')]
        kp = torch.from_numpy(np.stack(xy, axis=2))
        conf = torch.from_numpy(pred_df.xs('likelihood', axis=1, level='coords').to_numpy())
        stage = KeypointBboxStage(['a', 'b', 'c'], crop_ratio=1.5, confidence_thresh=thresh)
        expected = stage(kp, conf, 1000, 1000).numpy()
        np.testing.assert_array_equal(bbox_df.to_numpy(), expected)


class TestGenerateBboxVideoFallback:
    """Test generate_bbox on a real video against KeypointBboxStage."""

    def test_matches_keypoint_bbox_stage_with_invalid_frames(self, tmp_path):
        """Fallback boxes match the stage, with invalid frames at the start and middle."""
        import torch

        from lightning_pose.pipelines.stages import KeypointBboxStage

        height, width, n_frames = 48, 64, 8
        video = tmp_path / 'v.mp4'
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter.fourcc(*'mp4v'), 10, (width, height),
        )
        for _ in range(n_frames):
            writer.write(np.zeros((height, width, 3), dtype=np.uint8))
        writer.release()

        rng = np.random.default_rng(0)
        xy = rng.uniform(10, 40, size=(n_frames, 2, 2))  # frames, keypoints, xy
        conf = np.full((n_frames, 2), 0.9)
        conf[[0, 1, 4], 1] = 0.1  # second anchor unusable in frames 0, 1 and 4
        columns = pd.MultiIndex.from_tuples(
            [('s', k, c) for k in ('a', 'b') for c in ('x', 'y', 'likelihood')],
            names=['scorer', 'bodyparts', 'coords'],
        )
        data = np.concatenate([xy, conf[:, :, None]], axis=2).reshape(n_frames, -1)
        preds_file = tmp_path / 'predictions.csv'
        pd.DataFrame(data, columns=columns).to_csv(preds_file)

        thresh = 0.5
        out_file = tmp_path / 'bbox.csv'
        generate_bbox(
            input_preds_file=preds_file,
            detector_cfg=OmegaConf.create({'crop_ratio': 1.5, 'anchor_keypoints': ['a', 'b']}),
            output_bbox_file=out_file,
            confidence_thresh=thresh,
            video_file=video,
        )
        got = pd.read_csv(out_file, index_col=0).to_numpy()

        stage = KeypointBboxStage(['a', 'b'], crop_ratio=1.5, confidence_thresh=thresh)
        expected = stage(
            torch.from_numpy(xy), torch.from_numpy(conf), height, width,
        ).numpy()
        np.testing.assert_array_equal(got, expected)
        assert got[0].tolist() == [0, 0, height, width]  # leading invalid frame: full frame
        assert got[4].tolist() == got[3].tolist()  # middle invalid frame: previous box


class TestFillInvalidBboxes:
    """Test the _fill_invalid_bboxes function."""

    @pytest.fixture
    def bbox_df(self) -> pd.DataFrame:
        """Four frames; the first and third are invalid."""
        return pd.DataFrame(
            [[np.nan] * 4, [1, 2, 10, 10], [np.nan] * 4, [3, 4, 12, 12]],
            index=pd.Index(['a.png', 'b.png', 'c.png', 'd.png']),
            columns=pd.Index(['x', 'y', 'h', 'w']),
        )

    def test_no_invalid_frames_needs_no_source(self):
        """A complete frame is returned as ints without video_file or data_dir."""
        df = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=pd.Index(['x', 'y', 'h', 'w']))
        out = _fill_invalid_bboxes(df)
        assert out.dtypes.eq(np.int64).all()

    def test_missing_source_raises(self, bbox_df):
        """Invalid frames without video_file or data_dir cannot be filled."""
        with pytest.raises(ValueError, match='video_file or data_dir'):
            _fill_invalid_bboxes(bbox_df)

    def test_labeled_frames_get_full_frame(self, bbox_df, tmp_path):
        """Invalid labeled frames get the full-frame box of their own image."""
        Image.fromarray(np.zeros((30, 40, 3), dtype=np.uint8)).save(tmp_path / 'a.png')
        Image.fromarray(np.zeros((50, 60, 3), dtype=np.uint8)).save(tmp_path / 'c.png')
        out = _fill_invalid_bboxes(bbox_df, data_dir=tmp_path)
        assert out.loc['a.png'].tolist() == [0, 0, 30, 40]
        assert out.loc['c.png'].tolist() == [0, 0, 50, 60]
        assert out.loc['b.png'].tolist() == [1, 2, 10, 10]

    def test_labeled_frames_warning_lists_image_paths(self, bbox_df, tmp_path, caplog):
        """The warning names the images that got a full-frame box."""
        for name in ('a.png', 'c.png'):
            Image.fromarray(np.zeros((30, 40, 3), dtype=np.uint8)).save(tmp_path / name)
        with caplog.at_level('WARNING'):
            _fill_invalid_bboxes(bbox_df, data_dir=tmp_path)
        assert 'a.png' in caplog.text and 'c.png' in caplog.text
        assert 'b.png' not in caplog.text

    def test_video_frames_reuse_previous_box(self, bbox_df, tmp_path):
        """Invalid video frames reuse the previous box; leading ones get the full frame."""
        video = tmp_path / 'v.mp4'
        with patch('lightning_pose.utils.cropzoom._video_frame_size', return_value=(30, 40)):
            out = _fill_invalid_bboxes(bbox_df, video_file=video)
        assert out.loc['a.png'].tolist() == [0, 0, 30, 40]
        assert out.loc['c.png'].tolist() == [1, 2, 10, 10]
        assert out.dtypes.eq(np.int64).all()


# TODO: Move to utils.
def compare_directories(dir1: Path, dir2: Path) -> int | dict:
    """
    Compares files in two directories recursively.

    Args:
      dir1: Path to the first directory.
      dir2: Path to the second directory.

    Returns:
      Number of matched files if the directories are identical, or
      a dictionary with the following keys if the directories are different:
        'mismatch': List of files that differ between the directories.
        'errors': List of files that couldn't be compared (e.g., due to permissions).
        'left_only': List of files that exist only in the first directory.
        'right_only': List of files that exist only in the second directory.
    """
    num_matches = 0
    empty_results = {
        "mismatch": [],
        "errors": [],
        "left_only": [],
        "right_only": [],
    }
    results = copy.deepcopy(empty_results)

    dircmp_result = filecmp.dircmp(dir1, dir2)

    # Compare common files
    for common_file in dircmp_result.common_files:
        # fails on mp4s because metadata is different, no quick fix
        if common_file.find('.mp4') > -1:
            continue
        # PNG byte output can differ across platforms (zlib compression level / metadata);
        # compare pixel arrays instead of raw bytes
        if common_file.endswith('.png'):
            arr1 = np.array(Image.open(dir1 / common_file))
            arr2 = np.array(Image.open(dir2 / common_file))
            match = arr1.shape == arr2.shape and np.array_equal(arr1, arr2)
        else:
            match = filecmp.cmp(dir1 / common_file, dir2 / common_file, shallow=False)
        if match:
            num_matches += 1
        else:
            results["mismatch"].append(common_file)

    # Recursively compare subdirectories
    for sub_dir in dircmp_result.common_dirs:
        sub_results = compare_directories(dir1 / sub_dir, dir2 / sub_dir)
        if isinstance(sub_results, int):
            num_matches += sub_results
        else:
            results["mismatch"].extend(sub_results["mismatch"])
            results["errors"].extend(sub_results["errors"])
            results["left_only"].extend(sub_results["left_only"])
            results["right_only"].extend(sub_results["right_only"])

    # Add files unique to each directory and any errors
    results["errors"].extend(dircmp_result.common_funny)
    results["left_only"].extend(dircmp_result.left_only)
    results["right_only"].extend(dircmp_result.right_only)

    if results == empty_results:
        return num_matches
    return results


class TestGenerateBbox:
    """Test the generate_bbox function."""

    @pytest.fixture
    def setup(self, tmp_path, request):
        fetch_test_data_if_needed(request.path.parent, 'test_cropzoom_data')
        tmp_model_dir = tmp_path / 'test_model'
        shutil.copytree(
            request.path.parent / 'test_cropzoom_data' / 'test_model_output',
            tmp_model_dir,
        )
        return tmp_model_dir, request.path.parent / 'test_cropzoom_data'

    def test_generate_bbox_crop_ratio(self, setup):
        """generate_bbox with crop_ratio writes a valid bbox CSV."""
        tmp_model_dir, _ = setup
        detector_cfg = OmegaConf.create({
            'crop_ratio': 1.5,
            'anchor_keypoints': ['A_head', 'D_tailtip'],
        })
        output_bbox_file = tmp_model_dir / 'bbox.csv'
        generate_bbox(
            input_preds_file=tmp_model_dir / 'predictions.csv',
            detector_cfg=detector_cfg,
            output_bbox_file=output_bbox_file,
        )
        assert output_bbox_file.exists()
        bbox_df = pd.read_csv(output_bbox_file, index_col=0)
        assert list(bbox_df.columns) == ['x', 'y', 'h', 'w']

    def test_generate_bbox_crop_size(self, setup):
        """generate_bbox with crop_size produces constant h/w values."""
        tmp_model_dir, _ = setup
        crop_size = 100
        detector_cfg = OmegaConf.create({
            'crop_height': crop_size,
            'crop_width': crop_size,
            'anchor_keypoints': ['A_head', 'D_tailtip'],
        })
        output_bbox_file = tmp_model_dir / 'bbox.csv'
        generate_bbox(
            input_preds_file=tmp_model_dir / 'predictions.csv',
            detector_cfg=detector_cfg,
            output_bbox_file=output_bbox_file,
        )
        bbox_df = pd.read_csv(output_bbox_file, index_col=0)
        assert bool((bbox_df['h'] == crop_size).all())
        assert bool((bbox_df['w'] == crop_size).all())

    def test_generate_bbox_creates_parent_dirs(self, setup):
        """generate_bbox creates missing parent directories."""
        tmp_model_dir, _ = setup
        detector_cfg = OmegaConf.create({
            'crop_ratio': 2.0,
            'anchor_keypoints': [],
        })
        output_bbox_file = tmp_model_dir / 'new_dir' / 'bbox.csv'
        generate_bbox(
            input_preds_file=tmp_model_dir / 'predictions.csv',
            detector_cfg=detector_cfg,
            output_bbox_file=output_bbox_file,
        )
        assert output_bbox_file.exists()


class TestCropLabeledFrames:
    """Test the crop_labeled_frames function."""

    @pytest.fixture
    def setup(self, tmp_path, request):
        fetch_test_data_if_needed(request.path.parent, 'test_cropzoom_data')
        tmp_model_dir = tmp_path / 'test_model'
        shutil.copytree(
            request.path.parent / 'test_cropzoom_data' / 'test_model_output',
            tmp_model_dir,
        )
        return tmp_model_dir, request.path.parent / 'test_cropzoom_data'

    def test_crop_labeled_frames_crop_ratio(self, setup):
        """crop_labeled_frames output matches expected directory (crop_ratio mode)."""
        tmp_model_dir, test_data_dir = setup
        root_dir = test_data_dir / 'test_data'
        detector_cfg = OmegaConf.create({
            'crop_ratio': 1.5,
            'anchor_keypoints': ['A_head', 'D_tailtip'],
        })
        bbox_file = tmp_model_dir / 'cropped_images' / 'bbox.csv'
        generate_bbox(
            input_preds_file=tmp_model_dir / 'predictions.csv',
            detector_cfg=detector_cfg,
            output_bbox_file=bbox_file,
        )
        crop_labeled_frames(
            input_data_dir=root_dir,
            input_csv_file=root_dir / 'CollectedData.csv',
            input_bbox_file=bbox_file,
            output_data_dir=tmp_model_dir / 'cropped_images',
            output_csv_file=tmp_model_dir / 'cropped_images' / 'cropped_labels.csv',
        )
        comparison = compare_directories(
            tmp_model_dir / 'cropped_images',
            test_data_dir / 'expected_model_output' / 'cropped_images',
        )
        assert comparison == 24  # 24 files compared successfully

    def test_crop_labeled_frames_crop_size(self, setup):
        """crop_labeled_frames with crop_size: h/w in bbox match requested size."""
        tmp_model_dir, test_data_dir = setup
        root_dir = test_data_dir / 'test_data'
        crop_size = 100
        detector_cfg = OmegaConf.create({
            'crop_height': crop_size,
            'crop_width': crop_size,
            'anchor_keypoints': ['A_head', 'D_tailtip'],
        })
        bbox_file = tmp_model_dir / 'cropped_images' / 'bbox.csv'
        generate_bbox(
            input_preds_file=tmp_model_dir / 'predictions.csv',
            detector_cfg=detector_cfg,
            output_bbox_file=bbox_file,
        )
        crop_labeled_frames(
            input_data_dir=root_dir,
            input_csv_file=root_dir / 'CollectedData.csv',
            input_bbox_file=bbox_file,
            output_data_dir=tmp_model_dir / 'cropped_images',
            output_csv_file=tmp_model_dir / 'cropped_images' / 'cropped_labels.csv',
        )
        bbox_df = pd.read_csv(bbox_file, index_col=0)
        assert bool((bbox_df['h'] == crop_size).all())
        assert bool((bbox_df['w'] == crop_size).all())


class TestCropVideo:
    """Test the crop_video function."""

    @pytest.fixture
    def setup(self, tmp_path, request):
        fetch_test_data_if_needed(request.path.parent, 'test_cropzoom_data')
        tmp_model_dir = tmp_path / 'test_model'
        shutil.copytree(
            request.path.parent / 'test_cropzoom_data' / 'test_model_output',
            tmp_model_dir,
        )
        video_dir = request.path.parent / 'test_cropzoom_data' / 'test_data' / 'videos'
        return tmp_model_dir, request.path.parent / 'test_cropzoom_data', video_dir

    def test_crop_video_crop_ratio(self, setup):
        """crop_video bbox CSVs match expected output (crop_ratio mode)."""
        tmp_model_dir, test_data_dir, video_dir = setup
        detector_cfg = OmegaConf.create({
            'crop_ratio': 1.5,
            'anchor_keypoints': ['A_head', 'D_tailtip'],
        })
        for video_path in video_dir.iterdir():
            bbox_file = tmp_model_dir / 'cropped_videos' / (video_path.stem + '_bbox.csv')
            generate_bbox(
                input_preds_file=tmp_model_dir / 'video_preds' / (video_path.stem + '.csv'),
                detector_cfg=detector_cfg,
                output_bbox_file=bbox_file,
            )
            crop_video(
                input_video_file=video_path,
                input_bbox_file=bbox_file,
                output_file=tmp_model_dir / 'cropped_videos' / video_path.name,
            )
        comparison = compare_directories(
            tmp_model_dir / 'cropped_videos',
            test_data_dir / 'expected_model_output' / 'cropped_videos',
        )
        assert comparison == 2  # 2 bbox CSVs compared successfully (mp4s skipped)

    def test_crop_video_crop_size(self, setup):
        """crop_video with crop_size: h/w in bbox match requested size."""
        tmp_model_dir, test_data_dir, video_dir = setup
        crop_size = 100
        detector_cfg = OmegaConf.create({
            'crop_height': crop_size,
            'crop_width': crop_size,
            'anchor_keypoints': ['A_head', 'D_tailtip'],
        })
        for video_path in video_dir.iterdir():
            bbox_file = tmp_model_dir / 'cropped_videos' / (video_path.stem + '_bbox.csv')
            generate_bbox(
                input_preds_file=tmp_model_dir / 'video_preds' / (video_path.stem + '.csv'),
                detector_cfg=detector_cfg,
                output_bbox_file=bbox_file,
            )
            crop_video(
                input_video_file=video_path,
                input_bbox_file=bbox_file,
                output_file=tmp_model_dir / 'cropped_videos' / video_path.name,
            )
            bbox_df = pd.read_csv(bbox_file, index_col=0)
            assert bool((bbox_df['h'] == crop_size).all())
            assert bool((bbox_df['w'] == crop_size).all())


class TestCropVideoBboxValidation:
    """Test that crop_video validates bbox CSV row count against video frame count."""

    def _make_bbox_csv(self, path: Path, n_rows: int) -> Path:
        """Write a minimal bbox CSV with ``n_rows`` rows."""
        pd.DataFrame({
            'x': [10] * n_rows,
            'y': [10] * n_rows,
            'h': [50] * n_rows,
            'w': [50] * n_rows,
        }).to_csv(path)
        return path

    @pytest.mark.parametrize('n_rows', [30, 100])
    def test_crop_video_raises_on_row_count_mismatch(self, tmp_path, n_rows):
        """Raises ValueError when bbox CSV has fewer or more rows than video frames."""
        bbox_file = self._make_bbox_csv(tmp_path / 'vid_bbox.csv', n_rows=n_rows)
        with patch('lightning_pose.utils.cropzoom.count_frames', return_value=50):
            with pytest.raises(
                ValueError, match=f'bbox CSV has {n_rows} rows but video has 50 frames',
            ):
                crop_video(
                    input_video_file=tmp_path / 'dummy.mp4',
                    input_bbox_file=bbox_file,
                    output_file=tmp_path / 'out.mp4',
                )


class TestCropVideoMoviepy:
    """Test the function _crop_video_moviepy on real videos."""

    HEIGHT = 32
    WIDTH = 256
    CROP_WIDTH = 16
    # frames and rows are encoded modulo PERIOD, in steps large enough to survive color conversion
    PERIOD = 24
    STEP = 10

    def _write_video(self, path: Path, n_frames: int, fps: int) -> None:
        """Write a video whose pixels encode where (top half) and when (bottom half) they are.

        The top half is a static gradient with value ``x`` in column ``x``; the bottom half of
        frame ``i`` is uniform with value ``STEP * (i % PERIOD)``.
        """
        frames = []
        for idx in range(n_frames):
            frame = np.empty((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)
            frame[:self.HEIGHT // 2] = np.arange(self.WIDTH, dtype=np.uint8)[None, :, None]
            frame[self.HEIGHT // 2:] = self.STEP * (idx % self.PERIOD)
            frames.append(frame)
        ImageSequenceClip(frames, fps=fps).write_videofile(
            str(path), codec='libx264', ffmpeg_params=['-crf', '0'], logger=None,
        )

    def _read_video(self, path: Path) -> list[np.ndarray]:
        """Decode every frame of a video."""
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return frames

    @pytest.mark.parametrize(
        ('n_frames', 'fps', 'sign'),
        [
            (94, 250, 1),  # 0.376s, which moviepy reads as 0.38s = 95 frames
            (93, 250, -1),  # 0.372s, which moviepy reads as 0.37s = 92 frames
            (100, 250, 0),  # 0.4s exactly
            (50, 30, 0),  # rounding to 0.01s never changes the frame count
            (60, 25, 0),  # int(t * fps) is one too low at frames 29, 57 and 58
        ],
    )
    def test_output_matches_bbox_rows_and_frames(self, tmp_path, n_frames, fps, sign):
        """Output has one frame per bbox row, and frame i is video frame i cropped with row i."""
        video_file = tmp_path / 'vid.mp4'
        self._write_video(video_file, n_frames, fps)
        # the cases above exercise moviepy's rounding in both directions
        clip = VideoFileClip(str(video_file))
        assert np.sign(round(clip.duration * clip.fps) - n_frames) == sign
        clip.close()
        idxs_expected = np.arange(n_frames) % self.PERIOD
        bbox_df = pd.DataFrame({
            'x': self.STEP * idxs_expected,
            'y': 0,
            'h': self.HEIGHT,
            'w': self.CROP_WIDTH,
        })

        output_file = tmp_path / 'out.mp4'
        # encode losslessly: the default settings blur small frames into their neighbors
        write_videofile = VideoClip.write_videofile
        with patch.object(
            VideoClip,
            'write_videofile',
            lambda clip, filename, **kwargs: write_videofile(
                clip, filename, ffmpeg_params=['-crf', '0'], logger=None, **kwargs,
            ),
        ):
            _crop_video_moviepy(video_file, bbox_df, output_file)

        frames = self._read_video(output_file)
        assert len(frames) == n_frames
        # average away from the boundary between the two halves
        offset = (self.CROP_WIDTH - 1) / 2
        idxs_bbox = [(f[2:12].mean() - offset) / self.STEP for f in frames]
        idxs_frame = [f[20:30].mean() / self.STEP for f in frames]
        np.testing.assert_array_equal(np.round(idxs_bbox), idxs_expected)
        np.testing.assert_array_equal(np.round(idxs_frame), idxs_expected)


class TestSmoothBbox:
    """Test the smooth_bbox function."""

    def _make_bbox_file(self, path: Path, n_frames: int = 10) -> None:
        """Write a simple bbox CSV at ``path``."""
        pd.DataFrame({
            'x': range(n_frames),
            'y': range(n_frames),
            'h': [50] * n_frames,
            'w': [50] * n_frames,
        }).to_csv(path)

    def test_creates_output_files(self, tmp_path):
        """Smoothed bbox files are written for every input file."""
        input_dir = tmp_path / 'raw'
        input_dir.mkdir()
        for i in range(3):
            self._make_bbox_file(input_dir / f'vid{i}_bbox.csv')
        output_dir = tmp_path / 'smooth'
        smooth_bbox(input_dir, output_dir, method='median', window=3)
        for i in range(3):
            assert (output_dir / f'vid{i}_bbox.csv').exists()

    def test_writes_metadata(self, tmp_path):
        """metadata.json records method, window, and source."""
        input_dir = tmp_path / 'raw'
        input_dir.mkdir()
        self._make_bbox_file(input_dir / 'vid_bbox.csv')
        output_dir = tmp_path / 'smooth'
        smooth_bbox(input_dir, output_dir, method='median', window=7)
        meta = json.loads((output_dir / 'metadata.json').read_text())
        assert meta['method'] == 'median'
        assert meta['window'] == 7
        assert str(input_dir.resolve()) == meta['source']

    def test_output_has_integer_values(self, tmp_path):
        """Smoothed values are cast to integers."""
        input_dir = tmp_path / 'raw'
        input_dir.mkdir()
        self._make_bbox_file(input_dir / 'vid_bbox.csv', n_frames=9)
        output_dir = tmp_path / 'smooth'
        smooth_bbox(input_dir, output_dir, method='median', window=3)
        result = pd.read_csv(output_dir / 'vid_bbox.csv', index_col=0)
        for col in result.columns:
            assert result[col].dtype == int

    def test_raises_on_unknown_method(self, tmp_path):
        """Raises ValueError for an unsupported smoothing method."""
        input_dir = tmp_path / 'raw'
        input_dir.mkdir()
        output_dir = tmp_path / 'smooth'
        with pytest.raises(ValueError, match='unsupported method'):
            smooth_bbox(input_dir, output_dir, method='foo', window=5)

    def test_raises_when_no_bbox_files(self, tmp_path):
        """Raises ValueError when no *_bbox.csv files are found."""
        input_dir = tmp_path / 'empty'
        input_dir.mkdir()
        output_dir = tmp_path / 'smooth'
        with pytest.raises(ValueError, match=r'no \*_bbox\.csv files found'):
            smooth_bbox(input_dir, output_dir, method='median', window=5)
