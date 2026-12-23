import copy
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf, open_dict

from lightning_pose.api import Model
from lightning_pose.api.model import _build_datamodule_pred, _metrics_need_datamodule
from lightning_pose.api.model_config import ModelConfig
from lightning_pose.models import HeatmapTracker, HeatmapTrackerMHCRNN
from tests.api.model_helpers import _setup_test_model
from tests.fetch_test_data import fetch_test_data_if_needed


class TestCroppedCsvFilePath:
    """Test the Model.cropped_csv_file_path method."""

    def test_cropped_csv_file_path_under_image_preds_dir(self, tmp_path):
        model = Model.__new__(Model)
        model.model_dir = model.output_dir = tmp_path
        result = model.cropped_csv_file_path('/data/project/CollectedData.csv')
        assert result == (
            model.image_preds_dir() / 'CollectedData.csv' / 'cropped_CollectedData.csv'
        )
        assert result.parts[-3:] == (
            'image_preds', 'CollectedData.csv', 'cropped_CollectedData.csv',
        )


class TestImagePredsDirFor:
    """Test the Model.image_preds_dir_for method."""

    def test_image_preds_dir_for_uses_directory_and_file_names(self, tmp_path):
        model = Model.__new__(Model)
        model.model_dir = model.output_dir = tmp_path
        assert model.image_preds_dir_for(tmp_path / 'frames') == (
            model.image_preds_dir() / 'frames'
        )
        assert model.image_preds_dir_for(tmp_path / 'frames' / 'a.png') == (
            model.image_preds_dir() / 'a.png'
        )

    def test_image_preds_dir_for_resolves_relative_paths(self, tmp_path, monkeypatch):
        (tmp_path / 'frames' / 'sub').mkdir(parents=True)
        monkeypatch.chdir(tmp_path / 'frames' / 'sub')
        model = Model.__new__(Model)
        model.model_dir = model.output_dir = tmp_path
        assert model.image_preds_dir_for(Path('..')) == model.image_preds_dir() / 'frames'


class TestPredictOnLabelCsv:
    """Test the predict_on_label_csv method."""

    pytestmark = pytest.mark.gpu

    def test_predict_on_label_csv_singleview(self, tmp_path, request, toy_data_dir):
        """Singleview model writes predictions and per-metric error CSVs."""
        model = _setup_test_model(tmp_path, request)

        model.predict_on_label_csv(Path(toy_data_dir) / 'CollectedData.csv')

        assert (model.image_preds_dir() / 'CollectedData.csv' / 'predictions.csv').is_file()
        assert (
            model.image_preds_dir() / 'CollectedData.csv' / 'predictions_pixel_error.csv'
        ).is_file()
        assert (
            model.image_preds_dir()
            / 'CollectedData.csv'
            / 'predictions_pca_singleview_error.csv'
        ).is_file()

    def test_predict_on_label_csv_with_multiview_model(self, tmp_path, request, toy_mdata_dir):
        """Multiview model can predict on a single-view CSV."""
        model = _setup_test_model(tmp_path, request, multiview=True)

        model.predict_on_label_csv(Path(toy_mdata_dir) / 'top.csv')

        assert (model.image_preds_dir() / 'top.csv' / 'predictions.csv').is_file()
        assert (model.image_preds_dir() / 'top.csv' / 'predictions_pixel_error.csv').is_file()

    def test_predict_on_label_csv_multiview(self, tmp_path, request, toy_mdata_dir):
        """predict_on_label_csv_multiview writes predictions for all views."""
        model = _setup_test_model(tmp_path, request, multiview=True)

        model.predict_on_label_csv_multiview(
            [
                Path(toy_mdata_dir) / 'top.csv',
                Path(toy_mdata_dir) / 'bot.csv',
            ]
        )

        assert (model.image_preds_dir() / 'top.csv' / 'predictions.csv').is_file()
        assert (model.image_preds_dir() / 'top.csv' / 'predictions_pixel_error.csv').is_file()
        assert (model.image_preds_dir() / 'bot.csv' / 'predictions.csv').is_file()
        assert (model.image_preds_dir() / 'bot.csv' / 'predictions_pixel_error.csv').is_file()

    def test_predict_on_label_csv_struct_mode_missing_bbox_file(
        self, tmp_path, request, toy_data_dir
    ):
        """Reproduces a real crash report: the test fixture's config.yaml predates the
        data.bbox_file key (added for the bbox/cropzoom feature). Model.from_dir2 with
        hydra_overrides set (even an empty list, as `litpose predict --overrides` with no
        values produces) puts the loaded cfg in struct mode via hydra.compose. Merging in
        cfg_overrides, which always sets data.bbox_file, then raised ConfigAttributeError
        before predict_on_label_csv's OmegaConf.merge was wrapped in open_dict.
        """
        dataset_name = 'test_model_mirror_mouse'
        fetch_test_data_if_needed(request.path.parent, dataset_name)
        tmp_model_dir = tmp_path / dataset_name
        shutil.copytree(request.path.parent / dataset_name, tmp_model_dir)
        assert 'bbox_file' not in Model.from_dir(tmp_model_dir).cfg.data

        model = Model.from_dir2(tmp_model_dir, hydra_overrides=[])
        assert OmegaConf.is_struct(model.cfg)

        model.predict_on_label_csv(Path(toy_data_dir) / 'CollectedData.csv')

        assert (model.image_preds_dir() / 'CollectedData.csv' / 'predictions.csv').is_file()


class TestPredictOnVideoFile:
    """Test the predict_on_video_file method."""

    @pytest.mark.gpu
    def test_predict_on_video_file_singleview(self, tmp_path, request, toy_data_dir):
        """Singleview model writes prediction CSVs and optionally a labeled video."""
        model = _setup_test_model(tmp_path, request)

        model.predict_on_video_file(Path(toy_data_dir) / 'videos' / 'test_vid.mp4')

        assert (model.video_preds_dir() / 'test_vid.csv').is_file()
        assert (model.video_preds_dir() / 'test_vid_temporal_norm.csv').is_file()
        assert (model.video_preds_dir() / 'test_vid_pca_singleview_error.csv').is_file()
        assert not model.labeled_videos_dir().exists()

        model.predict_on_video_file(
            Path(toy_data_dir) / 'videos' / 'test_vid.mp4',
            generate_labeled_video=True,
        )
        assert (model.labeled_videos_dir() / 'test_vid_labeled.mp4').is_file()

    @pytest.mark.gpu
    def test_predict_on_video_file_with_multiview_model(self, tmp_path, request, toy_mdata_dir):
        """Multiview model can predict on a single video file."""
        model = _setup_test_model(tmp_path, request, multiview=True)

        model.predict_on_video_file(
            Path(toy_mdata_dir) / 'videos' / 'test_vid_top.mp4',
            generate_labeled_video=True,
        )

        assert (model.video_preds_dir() / 'test_vid_top.csv').is_file()
        assert (model.video_preds_dir() / 'test_vid_top_temporal_norm.csv').is_file()
        assert (model.labeled_videos_dir() / 'test_vid_top_labeled.mp4').is_file()

    def test_predict_on_video_file_bbox_file_forwarded(self, tmp_path):
        """bbox_file is forwarded to predict_video when provided."""
        model = Model(tmp_path, MagicMock())
        bbox_file = tmp_path / 'vid_bbox.csv'

        with (
            patch.object(model, '_load'),
            patch(
                'lightning_pose.api.model.predict_video', return_value=pd.DataFrame(),
            ) as mock_pv,
        ):
            model.predict_on_video_file(
                video_file=tmp_path / 'vid.mp4',
                compute_metrics=False,
                bbox_file=bbox_file,
            )

        assert mock_pv.call_args.kwargs['bbox_file'] == bbox_file

    @pytest.mark.parametrize('with_bbox_file', [True, False])
    def test_predict_on_video_file_labeled_video_bbox_overlay(self, tmp_path, with_bbox_file):
        """The labeled video gets the bbox_file contents as bbox_df, or None without one."""
        model = Model(tmp_path, MagicMock())
        bbox_df = pd.DataFrame({'x': [1, 2], 'y': [3, 4], 'h': [5, 6], 'w': [7, 8]})
        bbox_file = tmp_path / 'vid_bbox.csv'
        bbox_df.to_csv(bbox_file)

        with (
            patch.object(model, '_load'),
            patch('lightning_pose.api.model.predict_video', return_value=pd.DataFrame()),
            patch('lightning_pose.api.model.generate_labeled_video_fn') as mock_fn,
        ):
            model.predict_on_video_file(
                video_file=tmp_path / 'vid.mp4',
                compute_metrics=False,
                generate_labeled_video=True,
                bbox_file=bbox_file if with_bbox_file else None,
            )

        passed = mock_fn.call_args.kwargs['bbox_df']
        if with_bbox_file:
            pd.testing.assert_frame_equal(passed, bbox_df)
        else:
            assert passed is None

    @pytest.mark.gpu
    def test_predict_on_video_file_multiview(self, tmp_path, request, toy_mdata_dir):
        """predict_on_video_file_multiview writes predictions and labeled videos for all views."""
        model = _setup_test_model(tmp_path, request, multiview=True)

        model.predict_on_video_file_multiview(
            [
                Path(toy_mdata_dir) / 'videos' / 'test_vid_top.mp4',
                Path(toy_mdata_dir) / 'videos' / 'test_vid_bot.mp4',
            ],
            generate_labeled_video=True,
        )

        assert (model.video_preds_dir() / 'test_vid_top.csv').is_file()
        assert (model.video_preds_dir() / 'test_vid_top.csv').is_file()
        assert (model.video_preds_dir() / 'test_vid_top_temporal_norm.csv').is_file()
        assert (model.video_preds_dir() / 'test_vid_bot_temporal_norm.csv').is_file()
        assert (model.labeled_videos_dir() / 'test_vid_top_labeled.mp4').is_file()
        assert (model.labeled_videos_dir() / 'test_vid_bot_labeled.mp4').is_file()

    def test_predict_on_video_file_multiview_bbox_files_in_view_order(self, tmp_path):
        """bbox files stay paired with their videos when the videos are given out of order."""
        cfg = OmegaConf.create({'data': {'view_names': ['top', 'bot']}})
        config = MagicMock()
        config.is_multi_view.return_value = True
        config.cfg = cfg
        model = Model(tmp_path, config)
        videos = [tmp_path / 'a_bot.mp4', tmp_path / 'a_top.mp4']
        bbox_files = [tmp_path / 'a_bot_bbox.csv', tmp_path / 'a_top_bbox.csv']

        with (
            patch.object(model, '_load'),
            patch(
                'lightning_pose.api.model.predict_video',
                return_value=[pd.DataFrame(), pd.DataFrame()],
            ) as mock_pv,
            patch('lightning_pose.api.model._build_datamodule_pred'),
        ):
            model.predict_on_video_file_multiview(
                videos,
                output_dir=tmp_path / 'out',
                compute_metrics=False,
                bbox_file_per_view=bbox_files,
            )

        kwargs = mock_pv.call_args.kwargs
        assert [str(v) for v in kwargs['video_file']] == [str(videos[1]), str(videos[0])]
        assert [str(b) for b in kwargs['bbox_file']] == [
            str(bbox_files[1]), str(bbox_files[0]),
        ]

    def test_predict_on_video_file_multiview_wrong_bbox_count(self, tmp_path):
        """Raises ValueError when the number of bbox files doesn't match the view count."""
        config = MagicMock()
        config.is_multi_view.return_value = True
        config.cfg = OmegaConf.create({'data': {'view_names': ['top', 'bot']}})
        model = Model(tmp_path, config)
        with patch.object(model, '_load'):
            with pytest.raises(ValueError, match='expected.*bbox files'):
                model.predict_on_video_file_multiview(
                    [tmp_path / 'a_top.mp4', tmp_path / 'a_bot.mp4'],
                    bbox_file_per_view=[tmp_path / 'one.csv'],
                )


class TestPredictOnImages:
    """Test the predict_on_images method."""

    def test_predict_on_images_rejects_multiview(self, tmp_path, cfg_multiview):
        model = Model(tmp_path, ModelConfig(cfg_multiview))
        with pytest.raises(ValueError, match='single-view'):
            model.predict_on_images(tmp_path)

    def test_predict_on_images_requires_images(self, tmp_path, cfg):
        (tmp_path / 'notes.txt').touch()
        model = Model(tmp_path, ModelConfig(cfg))
        with pytest.raises(ValueError, match='no images found'):
            model.predict_on_images(tmp_path)
        with pytest.raises(ValueError, match='no images found'):
            model.predict_on_images(tmp_path / 'missing')

    def test_predict_on_images_context_model_needs_frame_numbers(self, tmp_path, cfg):
        cfg = copy.deepcopy(cfg)
        cfg.model.model_type = 'heatmap_mhcrnn'
        for name in ['mouse.png', 'img01.png']:
            (tmp_path / name).touch()
        model = Model(tmp_path, ModelConfig(cfg))
        with pytest.raises(ValueError, match='frame number.*mouse.png'):
            model.predict_on_images(tmp_path)

    def test_predict_on_images_label_columns(self, tmp_path, cfg):
        columns = Model(tmp_path, ModelConfig(cfg))._label_columns()
        names = list(cfg.data.keypoint_names)
        assert len(columns) == 2 * len(names)
        assert list(columns[:2]) == [('scorer', names[0], 'x'), ('scorer', names[0], 'y')]

    @pytest.mark.gpu
    @pytest.mark.parametrize('single_file', [False, True])
    def test_predict_on_images(self, tmp_path, request, toy_data_dir, single_file):
        """Images without labels or videos are predicted, one row per image in sorted order."""
        model = _setup_test_model(tmp_path, request)
        images = tmp_path / 'images'
        images.mkdir()
        for name in ['img10.png', 'img02.png', 'img01.png']:
            shutil.copy(Path(toy_data_dir) / 'labeled-data' / name, images / name)
        (images / 'notes.txt').touch()
        path = images / 'img10.png' if single_file else images

        result = model.predict_on_images(path)

        expected_names = ['img10.png'] if single_file else ['img01.png', 'img02.png', 'img10.png']
        assert result.predictions.index.tolist() == expected_names
        assert result.metrics is None
        assert result.predictions.notna().to_numpy().all()
        csv_file = model.image_preds_dir() / path.name / 'predictions.csv'
        saved = pd.read_csv(csv_file, header=[0, 1, 2], index_col=0)
        assert saved.index.tolist() == expected_names
        assert [p.name for p in csv_file.parent.iterdir()] == ['predictions.csv']


class TestPredictFrame:
    """Test the predict_frame method."""

    @pytest.mark.gpu
    def test_predict_frame_basic(self, tmp_path, request):
        """predict_frame returns keypoints and confidences for a synthetic RGB frame."""
        model = _setup_test_model(tmp_path, request)

        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = model.predict_frame(frame)

        assert 'keypoints' in result
        assert 'confidence' in result

        kp = result['keypoints']
        conf = result['confidence']

        assert kp.dtype == np.float32
        assert conf.dtype == np.float32
        assert kp.ndim == 2
        assert kp.shape[1] == 2
        assert conf.shape[0] == kp.shape[0]
        assert kp.shape[0] > 0  # at least one keypoint
        assert np.all(conf >= 0)
        assert np.all(conf <= 1)
        # tolerance for subpixel overshoot at frame boundary
        assert np.all(kp[:, 0] <= 256 + 1)
        assert np.all(kp[:, 1] <= 256 + 1)

    @pytest.mark.gpu
    def test_predict_frame_fp16_precision(self, tmp_path, request):
        """predict_frame actually enters torch.autocast(dtype=torch.float16) for fp16.

        Spies on torch.autocast (wraps the real implementation, so the forward
        pass still runs normally) to confirm the context manager is engaged with
        the correct dtype -- not just that the fp16 code path runs without error.
        """
        model = _setup_test_model(tmp_path, request, precision='fp16')

        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        with patch('torch.autocast', wraps=torch.autocast) as mock_autocast:
            result = model.predict_frame(frame)

        mock_autocast.assert_called_once()
        assert mock_autocast.call_args.kwargs['dtype'] == torch.float16

        assert 'keypoints' in result
        assert 'confidence' in result
        assert result['keypoints'].dtype == np.float32
        assert result['confidence'].dtype == np.float32
        assert result['keypoints'].shape[0] > 0

    @pytest.mark.gpu
    def test_predict_frame_fp32_precision_skips_autocast(self, tmp_path, request):
        """predict_frame does NOT enter torch.autocast for the default fp32 precision."""
        model = _setup_test_model(tmp_path, request)  # default precision="fp32"

        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        with patch('torch.autocast', wraps=torch.autocast) as mock_autocast:
            model.predict_frame(frame)

        mock_autocast.assert_not_called()

    @pytest.mark.gpu
    def test_predict_frame_with_bbox(self, tmp_path, request):
        """predict_frame with bbox remaps keypoints to original frame coordinates."""
        model = _setup_test_model(tmp_path, request)

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox = (100, 50, 200, 150)  # (x, y, w, h)
        result = model.predict_frame(frame, bbox=bbox)

        kp = result['keypoints']
        conf = result['confidence']

        assert kp.dtype == np.float32
        assert conf.dtype == np.float32
        assert kp.ndim == 2
        assert kp.shape[1] == 2
        assert conf.shape[0] == kp.shape[0]
        assert np.all(conf >= 0)
        assert np.all(conf <= 1)
        assert np.all(kp[:, 0] >= 0)
        assert np.all(kp[:, 1] >= 0)
        assert np.all(kp[:, 0] <= 640 + 1)
        assert np.all(kp[:, 1] <= 480 + 1)

    @pytest.mark.gpu
    def test_predict_frame_bbox_clipping(self, tmp_path, request):
        """Bbox extending past the frame edge is clipped silently; keypoints stay valid."""
        model = _setup_test_model(tmp_path, request)

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # extends 60px past right edge: requested width 200, actual crop width 140
        bbox = (500, 100, 200, 150)
        result = model.predict_frame(frame, bbox=bbox)

        kp = result['keypoints']
        conf = result['confidence']

        assert kp.dtype == np.float32
        assert conf.dtype == np.float32
        assert kp.ndim == 2
        assert kp.shape[1] == 2
        assert conf.shape[0] == kp.shape[0]
        assert np.all(conf >= 0)
        assert np.all(conf <= 1)
        assert np.all(kp[:, 0] >= 0)
        assert np.all(kp[:, 1] >= 0)
        assert np.all(kp[:, 0] <= 640 + 1)
        assert np.all(kp[:, 1] <= 480 + 1)

    def test_predict_frame_bf16_cpu(self, tmp_path):
        """predict_frame converts bf16 outputs to numpy, which has no bfloat16."""
        cfg = OmegaConf.create({'data': {'image_resize_dims': {'height': 128, 'width': 128}}})
        model = Model(tmp_path, ModelConfig(cfg), precision='bf16')
        model.model = HeatmapTracker(num_keypoints=2, backbone='resnet18', pretrained=False)

        result = model.predict_frame(np.zeros((128, 128, 3), dtype=np.uint8))

        assert result['keypoints'].shape == (2, 2)
        assert result['keypoints'].dtype == np.float32
        assert result['confidence'].dtype == np.float32

    @pytest.mark.parametrize('precision', ['fp32', 'bf16'])
    def test_predict_frame_context_model(self, tmp_path, precision):
        """The single- and multi-frame predictions are merged without in-place updates.

        ``predict_frame`` runs under ``torch.inference_mode``, whose tensors cannot be modified
        in place once it ends, so merging by assignment raises.
        """
        cfg = OmegaConf.create({'data': {'image_resize_dims': {'height': 128, 'width': 128}}})
        model = Model(tmp_path, ModelConfig(cfg), precision=precision)
        model.model = HeatmapTrackerMHCRNN(num_keypoints=3, backbone='resnet18', pretrained=False)
        frames = np.random.default_rng(0).integers(0, 255, (5, 128, 128, 3), dtype=np.uint8)

        result = model.predict_frame(frames)

        assert result['keypoints'].shape == (3, 2)
        assert result['confidence'].shape == (3,)
        assert result['keypoints'].dtype == result['confidence'].dtype == np.float32

    def test_predict_frame_context_model_picks_more_confident_prediction(self, tmp_path):
        """Per keypoint, the multi-frame prediction wins only when it is more confident."""
        cfg = OmegaConf.create({'data': {'image_resize_dims': {'height': 128, 'width': 128}}})
        model = Model(tmp_path, ModelConfig(cfg))
        tracker = MagicMock(do_context=True, num_keypoints=3, device=torch.device('cpu'))
        model.model = tracker
        with torch.inference_mode():
            tracker.get_loss_inputs_labeled.return_value = {
                # rows are the single-frame and multi-frame predictions; keypoint k is at (k, k)
                'keypoints_pred': torch.tensor(
                    [[0., 0., 1., 1., 2., 2.], [10., 10., 11., 11., 12., 12.]]
                ),
                'confidences': torch.tensor([[0.9, 0.2, 0.5], [0.1, 0.8, 0.5]]),
            }

        result = model.predict_frame(np.zeros((5, 128, 128, 3), dtype=np.uint8))

        np.testing.assert_array_equal(result['keypoints'], [[0, 0], [11, 11], [2, 2]])
        np.testing.assert_allclose(result['confidence'], [0.9, 0.8, 0.5])


class TestModelErrors:
    """Test that Model public methods raise informative errors on bad inputs."""

    pytestmark = pytest.mark.gpu

    @pytest.fixture()
    def singleview_model(self, tmp_path, request):
        """Singleview model, not yet loaded."""
        return _setup_test_model(tmp_path, request, multiview=False)

    @pytest.fixture()
    def multiview_model(self, tmp_path, request):
        """Multiview model, not yet loaded."""
        return _setup_test_model(tmp_path, request, multiview=True)

    def test_predict_frame_errors(self, singleview_model):
        """predict_frame raises on bad inputs and when the model failed to load."""
        model = singleview_model

        # RuntimeError when _load() is a no-op and model.model stays None
        with patch.object(model, '_load'):
            with pytest.raises(RuntimeError, match='model failed to load'):
                model.predict_frame(np.zeros((256, 256, 3), dtype=np.uint8))

        # wrong dtype (float32 instead of uint8)
        float_frame = np.random.rand(256, 256, 3).astype(np.float32)
        with pytest.raises(ValueError, match='must be uint8'):
            model.predict_frame(float_frame)

        # wrong shape (grayscale -- missing channel dim)
        gray_frame = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        with pytest.raises(ValueError, match=r'must be \(H, W, 3\)'):
            model.predict_frame(gray_frame)

        # wrong shape (RGBA -- 4 channels)
        rgba_frame = np.random.randint(0, 255, (256, 256, 4), dtype=np.uint8)
        with pytest.raises(ValueError, match=r'must be \(H, W, 3\)'):
            model.predict_frame(rgba_frame)

        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

        # negative bbox origin
        with pytest.raises(ValueError, match='non-negative'):
            model.predict_frame(frame, bbox=(-10, 0, 50, 50))

        # zero-width bbox
        with pytest.raises(ValueError, match='must be positive'):
            model.predict_frame(frame, bbox=(10, 10, 0, 50))

        # bbox completely off-frame (empty crop)
        with pytest.raises(ValueError, match='empty crop'):
            model.predict_frame(frame, bbox=(1000, 1000, 50, 50))

    def test_predict_on_label_csv_multiview_requires_multiview_model(self, singleview_model):
        """Raises ValueError when called on a single-view model."""
        with pytest.raises(ValueError, match='requires a multi-view model'):
            singleview_model.predict_on_label_csv_multiview(['a.csv', 'b.csv'])

    def test_predict_on_label_csv_multiview_wrong_csv_count(self, multiview_model):
        """Raises ValueError when the number of csv files doesn't match the view count."""
        with patch.object(multiview_model, '_load'):
            with pytest.raises(ValueError, match='expected.*csv files'):
                multiview_model.predict_on_label_csv_multiview(['only_one.csv'])

    def test_predict_on_video_file_multiview_requires_multiview_model(self, singleview_model):
        """Raises ValueError when called on a single-view model."""
        with pytest.raises(ValueError, match='requires a multi-view model'):
            singleview_model.predict_on_video_file_multiview(['a.mp4', 'b.mp4'])

    def test_predict_on_video_file_multiview_wrong_video_count(self, multiview_model):
        """Raises ValueError when the number of video files doesn't match the view count."""
        with patch.object(multiview_model, '_load'):
            with pytest.raises(ValueError, match='expected.*video files'):
                multiview_model.predict_on_video_file_multiview(['only_one.mp4'])


class TestOutputDir:
    """Test where a Model writes its outputs."""

    @staticmethod
    def _model(tmp_path, output_dir=None):
        return Model(tmp_path / 'model', MagicMock(), output_dir=output_dir)

    def test_defaults_to_model_dir(self, tmp_path):
        model = self._model(tmp_path)
        assert model.output_dir == model.model_dir
        assert model.video_preds_dir() == model.model_dir / 'video_preds'

    def test_given_output_dir_is_used_for_every_output(self, tmp_path):
        model = self._model(tmp_path, output_dir=tmp_path / 'out')
        for path in (
            model.image_preds_dir(), model.video_preds_dir(), model.labeled_videos_dir(),
            model.cropped_data_dir(), model.cropped_videos_dir(),
            model.exports_onnx_dir(), model.exports_trt_dir(),
        ):
            assert (tmp_path / 'out') in path.parents


class TestFromPretrained:
    """Test Model.from_pretrained."""

    @staticmethod
    def _patched(tmp_path):
        """hub.download and Model.from_dir2 replaced, so nothing is downloaded or built."""
        model = Model(tmp_path / 'cache', MagicMock())
        return (
            patch('lightning_pose.models.hub.download', return_value=tmp_path / 'cache'),
            patch.object(Model, 'from_dir2', return_value=model),
            model,
        )

    def test_downloads_by_name_and_passes_output_dir(self, tmp_path):
        download, from_dir2, _ = self._patched(tmp_path)
        with download as dl, from_dir2 as build:
            Model.from_pretrained('mightymouse', output_dir=tmp_path / 'out')
        dl.assert_called_once_with('mightymouse')
        assert build.call_args.args[0] == tmp_path / 'cache'
        assert build.call_args.kwargs['output_dir'] == tmp_path / 'out' / 'mightymouse-v14-base'

    def test_output_dir_uses_canonical_name_for_pinned_and_alias(self, tmp_path):
        for name in ['mightymouse-v14-small', 'mightymouse-small']:
            download, from_dir2, _ = self._patched(tmp_path)
            with download, from_dir2 as build:
                Model.from_pretrained(name, output_dir=tmp_path / 'out')
            expected = tmp_path / 'out' / 'mightymouse-v14-small'
            assert build.call_args.kwargs['output_dir'] == expected

    def test_no_warning_with_output_dir(self, tmp_path, recwarn):
        download, from_dir2, _ = self._patched(tmp_path)
        with download, from_dir2:
            Model.from_pretrained('mightymouse', output_dir=tmp_path / 'out')
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]

    def test_warns_without_output_dir(self, tmp_path):
        download, from_dir2, _ = self._patched(tmp_path)
        with download, from_dir2, pytest.warns(UserWarning, match='no output_dir given'):
            model = Model.from_pretrained('mightymouse')
        assert model.output_dir is None

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match='unknown model'):
            Model.from_pretrained('not-a-model', output_dir='out')

    def test_writing_without_output_dir_raises(self, tmp_path):
        download, from_dir2, _ = self._patched(tmp_path)
        with download, from_dir2, pytest.warns(UserWarning):
            model = Model.from_pretrained('mightymouse')
        with pytest.raises(RuntimeError, match='no output_dir'):
            model.video_preds_dir()
        with patch.object(model, '_load'), pytest.raises(RuntimeError, match='no output_dir'):
            model.predict_on_video_file(tmp_path / 'vid.mp4')

    def test_call_level_output_dir_lets_it_write(self, tmp_path):
        download, from_dir2, _ = self._patched(tmp_path)
        with download, from_dir2, pytest.warns(UserWarning):
            model = Model.from_pretrained('mightymouse')
        with (
            patch.object(model, '_load'),
            patch('lightning_pose.api.model.predict_video', return_value=pd.DataFrame()) as pv,
        ):
            model.predict_on_video_file(
                tmp_path / 'vid.mp4', output_dir=tmp_path / 'out', compute_metrics=False,
            )
        assert pv.call_args.kwargs['output_pred_file'].parent == tmp_path / 'out'


class TestMetricsNeedDatamodule:
    """Test the _metrics_need_datamodule helper."""

    def test_plain_model_needs_none(self):
        cfg = OmegaConf.create({'data': {'columns_for_singleview_pca': None}})
        assert _metrics_need_datamodule(cfg) is False

    def test_missing_keys_need_none(self):
        assert _metrics_need_datamodule(OmegaConf.create({'data': {}})) is False

    def test_empty_lists_need_none(self):
        cfg = OmegaConf.create(
            {'data': {'columns_for_singleview_pca': [], 'mirrored_column_matches': []}}
        )
        assert _metrics_need_datamodule(cfg) is False

    def test_singleview_pca_columns_need_one(self):
        cfg = OmegaConf.create({'data': {'columns_for_singleview_pca': [0, 1]}})
        assert _metrics_need_datamodule(cfg) is True

    def test_mirrored_columns_need_one(self):
        cfg = OmegaConf.create({'data': {'mirrored_column_matches': [[0, 1]]}})
        assert _metrics_need_datamodule(cfg) is True


class TestBuildDatamodulePred:
    """Test the _build_datamodule_pred helper."""

    pytestmark = pytest.mark.gpu

    def test_build_datamodule_pred_imgaug_reset_to_default(self, cfg):
        """imgaug pipeline is resize-only regardless of the training config."""
        cfg_copy = copy.deepcopy(cfg)
        cfg_copy.training.imgaug = 'dlc'
        data_module = _build_datamodule_pred(cfg_copy)
        # pipeline always has exactly one element: the final resize transform
        assert data_module.dataset.imgaug_transform is not None
        assert len(data_module.dataset.imgaug_transform) == 1

    def test_build_datamodule_pred_imgaug_hflip_cleared(self, cfg):
        """imgaug_hflip is False on the prediction dataset even when True in the config."""
        cfg_copy = copy.deepcopy(cfg)
        cfg_copy.training.imgaug_hflip = True
        data_module = _build_datamodule_pred(cfg_copy)
        assert data_module.dataset.imgaug_hflip is False  # type: ignore[attr-defined]

    def test_build_datamodule_pred_training_only_flags_cleared(self, cfg):
        """sampling_temperature and per-dataset zoom are cleared for prediction."""
        cfg_copy = copy.deepcopy(cfg)
        OmegaConf.set_struct(cfg_copy, True)
        with open_dict(cfg_copy.training):
            cfg_copy.training.sampling_temperature = 2
            # without data.dataset_names this raises in get_dataset unless it is cleared
            cfg_copy.training.imgaug_per_dataset_zoom = {'a': 0.5}
        data_module = _build_datamodule_pred(cfg_copy)
        assert data_module.sampling_temperature is None
        assert data_module.train_sampler is None
        assert data_module.dataset.corpus is None

    def test_build_datamodule_pred_does_not_mutate_cfg(self, cfg):
        """the original config object is not modified."""
        cfg_copy = copy.deepcopy(cfg)
        cfg_copy.training.imgaug = 'dlc'
        cfg_copy.training.imgaug_hflip = True
        _build_datamodule_pred(cfg_copy)
        assert cfg_copy.training.imgaug == 'dlc'
        assert cfg_copy.training.imgaug_hflip is True

    def test_build_datamodule_pred_struct_mode_missing_imgaug_hflip(self, cfg):
        """Reproduces a real crash: an older model's config.yaml predates the
        training.imgaug_hflip key (config_mirror-mouse-example.yaml, loaded by the `cfg`
        fixture, is one such config), and the loaded cfg is struct-mode (e.g. because it
        was composed via Model.from_dir2's hydra_overrides). Without open_dict, setting
        cfg_pred.training.imgaug_hflip raised ConfigAttributeError.
        """
        cfg_copy = copy.deepcopy(cfg)
        assert 'imgaug_hflip' not in cfg_copy.training
        OmegaConf.set_struct(cfg_copy, True)
        data_module = _build_datamodule_pred(cfg_copy)
        assert data_module.dataset.imgaug_hflip is False  # type: ignore[attr-defined]


class TestSemiSupervisedCpuPrediction:
    """Semi-supervised checkpoints can run prediction on CPU without CUDA or DALI."""

    def test_build_datamodule_pred_clears_semi_supervised_losses_on_cpu(
        self, cfg, monkeypatch
    ):
        """_build_datamodule_pred builds a BaseDataModule even when CUDA is unavailable."""
        from lightning_pose.data.datamodules import BaseDataModule, UnlabeledDataModule

        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        cfg_semi = copy.deepcopy(cfg)
        cfg_semi.model.losses_to_use = ['pca_singleview']
        cfg_semi.data.video_dir = '/nonexistent/unlabeled/videos'

        data_module = _build_datamodule_pred(cfg_semi)

        assert isinstance(data_module, BaseDataModule)
        assert not isinstance(data_module, UnlabeledDataModule)
        assert list(cfg_semi.model.losses_to_use) == ['pca_singleview']

    def test_predict_on_label_csv_and_safetensors_load_on_cpu(
        self, cfg, tmp_path, toy_data_dir, monkeypatch
    ):
        """Semi-supervised checkpoints predict on label CSVs and load safetensors on CPU."""
        import pytorch_lightning as pl

        from lightning_pose.losses.factory import LossFactory
        from lightning_pose.models import checkpoint as ckpt_utils
        from lightning_pose.models.heatmap_tracker import SemiSupervisedHeatmapTracker

        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        cfg_semi = copy.deepcopy(cfg)
        cfg_semi.data.data_dir = str(Path(toy_data_dir).resolve())
        cfg_semi.data.video_dir = str(tmp_path / 'missing_videos')
        cfg_semi.model.losses_to_use = ['pca_singleview']
        cfg_semi.model.backbone = 'resnet18'
        cfg_semi.model.backbone_pretrained = False

        loss_factory = LossFactory(losses_params_dict={}, data_module=None)
        net = SemiSupervisedHeatmapTracker(
            num_keypoints=cfg_semi.data.num_keypoints,
            loss_factory=loss_factory,
            loss_factory_unsupervised=loss_factory,
            backbone='resnet18',
            pretrained=False,
            downsample_factor=cfg_semi.data.get('downsample_factor', 2),
            torch_seed=0,
        )
        model_dir = tmp_path / 'semi_model'
        ckpt_dir = (
            model_dir / 'tb_logs' / cfg_semi.model.model_name / 'version_0' / 'checkpoints'
        )
        ckpt_dir.mkdir(parents=True)
        ckpt_path = ckpt_dir / 'epoch=0-step=1.ckpt'
        torch.save(
            {
                'state_dict': net.state_dict(),
                'hyper_parameters': dict(net.hparams),
                'pytorch-lightning_version': pl.__version__,
            },
            ckpt_path,
        )
        OmegaConf.save(cfg_semi, model_dir / 'config.yaml')

        model = Model.from_dir(model_dir)
        result = model.predict_on_label_csv(Path(toy_data_dir) / 'CollectedData.csv')

        assert (model.image_preds_dir() / 'CollectedData.csv' / 'predictions.csv').is_file()
        assert (
            model.image_preds_dir() / 'CollectedData.csv' / 'predictions_pca_singleview_error.csv'
        ).is_file()
        assert result.metrics is not None

        st_dir = tmp_path / 'semi_safetensors'
        ckpt_utils.export_safetensors(ckpt_path, model_dir / 'config.yaml', st_dir)
        model_st = Model.from_dir(st_dir)
        model_st._load()
        assert model_st.model is not None
