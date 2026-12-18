"""Tests for ModelConfig.validate() and its sub-validation methods."""

from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import DictConfig, OmegaConf

from lightning_pose.api.model_config import (
    TRAINING_ONLY_OPTIONS,
    ModelConfig,
    cfg_for_prediction,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _singleview_cfg_dict() -> dict:
    """Return a minimal valid single-view config dict."""
    return {
        'data': {
            'num_keypoints': 3,
            'keypoint_names': ['kp1', 'kp2', 'kp3'],
            'image_resize_dims': {'height': 256, 'width': 256},
            'csv_file': 'CollectedData.csv',
        },
        'training': {
            'train_prob': 0.8,
            'val_prob': 0.1,
            'check_val_every_n_epoch': 5,
            'ckpt_every_n_epochs': None,
            'unfreezing_epoch': 20,
            'min_epochs': 300,
            'max_epochs': 300,
            'imgaug': 'dlc',
            'lr_scheduler_params': {
                'multisteplr': {
                    'milestones': [150, 200, 250],
                    'gamma': 0.5,
                },
            },
        },
        'model': {'model_type': 'heatmap'},
        'losses': {},
    }


def _multiview_cfg_dict() -> dict:
    """Return a minimal valid multi-view config dict."""
    return {
        'data': {
            'num_keypoints': 3,
            'keypoint_names': ['kp1', 'kp2', 'kp3'],
            'image_resize_dims': {'height': 256, 'width': 256},
            'csv_file': ['CollectedData_cam0.csv', 'CollectedData_cam1.csv'],
            'view_names': ['cam0', 'cam1'],
        },
        'training': {
            'train_prob': 0.8,
            'val_prob': 0.1,
            'check_val_every_n_epoch': 5,
            'ckpt_every_n_epochs': None,
            'unfreezing_epoch': 20,
            'min_epochs': 300,
            'max_epochs': 300,
            'imgaug': 'dlc',
            'imgaug_3d': True,
            'lr_scheduler_params': {
                'multisteplr': {
                    'milestones': [150, 200, 250],
                    'gamma': 0.5,
                },
            },
        },
        'model': {'model_type': 'heatmap_multiview_transformer'},
        'losses': {
            'supervised_reprojection_heatmap_mse': {'log_weight': None},
        },
    }


def _mc(d: dict) -> ModelConfig:
    """Wrap a plain dict in a ModelConfig."""
    return ModelConfig(OmegaConf.create(d))


# ---------------------------------------------------------------------------
# is_multi_view / is_single_view
# ---------------------------------------------------------------------------

class TestIsMultiView:
    """Test ModelConfig.is_multi_view and is_single_view."""

    def test_is_multi_view_no_view_names(self):
        """Absent view_names → single-view."""
        mc = _mc(_singleview_cfg_dict())
        assert not mc.is_multi_view()
        assert mc.is_single_view()

    def test_is_multi_view_two_views(self):
        """Two view_names → multi-view."""
        mc = _mc(_multiview_cfg_dict())
        assert mc.is_multi_view()
        assert not mc.is_single_view()

    def test_is_multi_view_single_entry_raises(self):
        """Exactly one view_name → ValueError."""
        cfg = _singleview_cfg_dict()
        cfg['data']['view_names'] = ['only_one']
        with pytest.raises(ValueError, match='should not be specified if there is only one view'):
            _mc(cfg).is_multi_view()


# ---------------------------------------------------------------------------
# test_video_files_singleview
# ---------------------------------------------------------------------------

class TestTestVideoFilesSingleview:
    """Test ModelConfig.test_video_files_singleview."""

    def test_test_video_files_singleview_on_multiview_raises(self):
        """AssertionError when called on a multi-view model."""
        with pytest.raises(AssertionError):
            _mc(_multiview_cfg_dict()).test_video_files_singleview()

    def test_test_video_files_singleview_returns_paths(self):
        """Returns list of Paths produced by normalize_video_paths."""
        cfg = _singleview_cfg_dict()
        cfg['eval'] = {'test_videos_directory': '/fake/videos'}
        with (
            patch(
                'lightning_pose.api.model_config.return_absolute_path',
                return_value='/fake/videos',
            ),
            patch(
                'lightning_pose.api.model_config.normalize_video_paths',
                return_value=['/fake/videos/a.mp4', '/fake/videos/b.mp4'],
            ),
        ):
            result = _mc(cfg).test_video_files_singleview()
        assert result == [Path('/fake/videos/a.mp4'), Path('/fake/videos/b.mp4')]


# ---------------------------------------------------------------------------
# test_video_files_multiview
# ---------------------------------------------------------------------------

class TestTestVideoFilesMultiview:
    """Test ModelConfig.test_video_files_multiview."""

    def test_test_video_files_multiview_on_singleview_raises(self):
        """AssertionError when called on a single-view model."""
        with pytest.raises(AssertionError):
            _mc(_singleview_cfg_dict()).test_video_files_multiview()

    def test_test_video_files_multiview_returns_grouped_paths(self, tmp_path):
        """Returns per-session path groups ordered by view."""
        cfg = _multiview_cfg_dict()
        cfg['eval'] = {'test_videos_directory': str(tmp_path)}
        view_names = list(cfg['data']['view_names'])
        for session in ['s0', 's1']:
            for view in view_names:
                (tmp_path / f'{session}_{view}.mp4').touch()
        result = _mc(cfg).test_video_files_multiview()
        assert result == [
            [tmp_path / f'{session}_{view}.mp4' for view in view_names]
            for session in ['s0', 's1']
        ]

    def test_test_video_files_multiview_missing_directory_raises(self, tmp_path):
        cfg = _multiview_cfg_dict()
        cfg['eval'] = {'test_videos_directory': str(tmp_path / 'missing')}
        with pytest.raises(FileNotFoundError, match='multiview test-video prediction'):
            _mc(cfg).test_video_files_multiview()


# ---------------------------------------------------------------------------
# _validate_data
# ---------------------------------------------------------------------------

class TestValidateData:
    """Test ModelConfig._validate_data."""

    def test_validate_data_valid_singleview(self):
        # Arrange / Act / Assert
        _mc(_singleview_cfg_dict())._validate_data()

    def test_validate_data_valid_multiview(self):
        _mc(_multiview_cfg_dict())._validate_data()

    def test_validate_data_num_keypoints_none(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['num_keypoints'] = None
        with pytest.raises(AssertionError, match='num_keypoints must be set'):
            _mc(cfg)._validate_data()

    def test_validate_data_num_keypoints_zero(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['num_keypoints'] = 0
        with pytest.raises(AssertionError, match='num_keypoints must be positive'):
            _mc(cfg)._validate_data()

    def test_validate_data_keypoint_names_length_mismatch(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['keypoint_names'] = ['kp1', 'kp2']  # 2, but num_keypoints=3
        with pytest.raises(AssertionError, match='len\\(data.keypoint_names\\)'):
            _mc(cfg)._validate_data()

    def test_validate_data_keypoint_names_none_skipped(self):
        # None keypoint_names should not trigger the length check.
        cfg = _singleview_cfg_dict()
        cfg['data']['keypoint_names'] = None
        _mc(cfg)._validate_data()

    def test_validate_data_multiview_view_names_csv_mismatch(self):
        cfg = _multiview_cfg_dict()
        cfg['data']['csv_file'] = ['CollectedData_cam0.csv']  # 1, but view_names has 2
        with pytest.raises(AssertionError, match='len\\(data.view_names\\)'):
            _mc(cfg)._validate_data()

    def test_validate_data_height_not_multiple_of_128(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['image_resize_dims']['height'] = 200
        with pytest.raises(AssertionError, match='height.*multiple of 128'):
            _mc(cfg)._validate_data()

    def test_validate_data_width_not_multiple_of_128(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['image_resize_dims']['width'] = 100
        with pytest.raises(AssertionError, match='width.*multiple of 128'):
            _mc(cfg)._validate_data()

    def test_validate_data_resize_dims_none_skipped(self):
        # Null resize dims are valid (model uses native image size).
        cfg = _singleview_cfg_dict()
        cfg['data']['image_resize_dims'] = {'height': None, 'width': None}
        _mc(cfg)._validate_data()


# ---------------------------------------------------------------------------
# _validate_training
# ---------------------------------------------------------------------------

class TestValidateTraining:
    """Test ModelConfig._validate_training."""

    def test_validate_training_valid_epoch_based(self):
        _mc(_singleview_cfg_dict())._validate_training()

    def test_validate_training_valid_step_based(self):
        cfg = _singleview_cfg_dict()
        t = cfg['training']
        del t['unfreezing_epoch']
        del t['min_epochs']
        del t['max_epochs']
        t['unfreezing_step'] = 600
        t['min_steps'] = 9000
        t['max_steps'] = 9000
        t['lr_scheduler_params'] = {
            'multisteplr': {'milestone_steps': [4500, 6000, 7500], 'gamma': 0.5},
        }
        _mc(cfg)._validate_training()

    def test_validate_training_train_val_prob_exceed_one(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['train_prob'] = 0.9
        cfg['training']['val_prob'] = 0.2
        with pytest.raises(AssertionError, match='train_prob.*val_prob'):
            _mc(cfg)._validate_training()

    def test_validate_training_ckpt_not_divisible_by_check_val(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['ckpt_every_n_epochs'] = 7   # not divisible by check_val=5
        with pytest.raises(AssertionError, match='ckpt_every_n_epochs.*divisible'):
            _mc(cfg)._validate_training()

    def test_validate_training_ckpt_none_skipped(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['ckpt_every_n_epochs'] = None
        _mc(cfg)._validate_training()

    def test_validate_training_milestone_exceeds_max_epochs(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['lr_scheduler_params']['multisteplr']['milestones'] = [150, 200, 350]
        with pytest.raises(AssertionError, match='milestones.*max_epochs'):
            _mc(cfg)._validate_training()

    def test_validate_training_milestone_steps_exceeds_max_steps(self):
        cfg = _singleview_cfg_dict()
        t = cfg['training']
        del t['unfreezing_epoch']
        del t['min_epochs']
        del t['max_epochs']
        t['unfreezing_step'] = 600
        t['min_steps'] = 9000
        t['max_steps'] = 9000
        t['lr_scheduler_params'] = {
            'multisteplr': {'milestone_steps': [4500, 6000, 10000], 'gamma': 0.5},
        }
        with pytest.raises(AssertionError, match='milestone_steps.*max_steps'):
            _mc(cfg)._validate_training()

    def test_validate_training_mixed_step_epoch_fields(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['min_steps'] = 9000  # mixed with min_epochs
        with pytest.raises(ValueError, match='min_epochs'):
            _mc(cfg)._validate_training()


# ---------------------------------------------------------------------------
# _validate_model
# ---------------------------------------------------------------------------

class TestValidateStepsVsEpochs:
    """Test ModelConfig._validate_steps_vs_epochs."""

    @staticmethod
    def _step_cfg() -> dict:
        cfg = _singleview_cfg_dict()
        t = cfg['training']
        for key in ('unfreezing_epoch', 'min_epochs', 'max_epochs'):
            del t[key]
        t.update({'unfreezing_step': 600, 'min_steps': 9000, 'max_steps': 9000})
        t['lr_scheduler_params'] = {'multisteplr': {'milestone_steps': [4500], 'gamma': 0.5}}
        return cfg

    def test_validate_steps_vs_epochs_epoch_based_valid(self):
        _mc(_singleview_cfg_dict())._validate_steps_vs_epochs()

    def test_validate_steps_vs_epochs_step_based_valid(self):
        _mc(self._step_cfg())._validate_steps_vs_epochs()

    def test_validate_steps_vs_epochs_step_config_with_epoch_field(self):
        cfg = self._step_cfg()
        cfg['training']['min_epochs'] = 300
        cfg['training']['unfreezing_epoch'] = 20
        with pytest.raises(ValueError) as exc:
            _mc(cfg)._validate_steps_vs_epochs()
        msg = str(exc.value)
        assert 'remove training.min_epochs, training.unfreezing_epoch' in msg
        assert 'step-based' in msg
        assert 'add' not in msg

    def test_validate_steps_vs_epochs_step_config_missing_unfreezing_step(self):
        cfg = self._step_cfg()
        del cfg['training']['unfreezing_step']
        with pytest.raises(ValueError, match='add training.unfreezing_step'):
            _mc(cfg)._validate_steps_vs_epochs()

    def test_validate_steps_vs_epochs_step_config_missing_max_steps(self):
        cfg = self._step_cfg()
        del cfg['training']['max_steps']
        with pytest.raises(ValueError, match='add training.max_steps'):
            _mc(cfg)._validate_steps_vs_epochs()

    def test_validate_steps_vs_epochs_epoch_config_with_step_field(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['unfreezing_step'] = 600
        with pytest.raises(ValueError, match='remove training.unfreezing_step'):
            _mc(cfg)._validate_steps_vs_epochs()

    def test_validate_steps_vs_epochs_epoch_config_missing_field(self):
        cfg = _singleview_cfg_dict()
        del cfg['training']['unfreezing_epoch']
        with pytest.raises(ValueError, match='add training.unfreezing_epoch'):
            _mc(cfg)._validate_steps_vs_epochs()

    def test_validate_steps_vs_epochs_milestones_mismatch(self):
        cfg = self._step_cfg()
        cfg['training']['lr_scheduler_params']['multisteplr'] = {'milestones': [10]}
        with pytest.raises(ValueError) as exc:
            _mc(cfg)._validate_steps_vs_epochs()
        msg = str(exc.value)
        assert 'remove training.lr_scheduler_params.multisteplr.milestones' in msg
        assert 'add training.lr_scheduler_params.multisteplr.milestone_steps' in msg


class TestValidateSamplingTemperature:
    """Test ModelConfig._validate_sampling_temperature."""

    @staticmethod
    def _step_cfg(temperature: float | str | None) -> dict:
        cfg = _singleview_cfg_dict()
        t = cfg['training']
        for key in ('unfreezing_epoch', 'min_epochs', 'max_epochs'):
            del t[key]
        t.update({'unfreezing_step': 600, 'min_steps': 9000, 'max_steps': 9000})
        t['lr_scheduler_params'] = {'multisteplr': {'milestone_steps': [4500], 'gamma': 0.5}}
        t['sampling_temperature'] = temperature
        cfg['data']['dataset_names'] = ['a', 'b']
        return cfg

    @pytest.mark.parametrize('temperature', [None, 1, 2, 'inf'])
    def test_validate_sampling_temperature_valid(self, temperature):
        _mc(self._step_cfg(temperature))._validate_sampling_temperature()

    def test_validate_sampling_temperature_below_one(self):
        with pytest.raises(AssertionError, match='null, 1, or > 1'):
            _mc(self._step_cfg(0.5))._validate_sampling_temperature()

    def test_validate_sampling_temperature_needs_dataset_names(self):
        cfg = self._step_cfg(2)
        cfg['data']['dataset_names'] = None
        with pytest.raises(AssertionError, match='requires data.dataset_names'):
            _mc(cfg)._validate_sampling_temperature()

    def test_validate_sampling_temperature_needs_step_schedule(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['dataset_names'] = ['a', 'b']
        cfg['training']['sampling_temperature'] = 2
        with pytest.raises(AssertionError, match='step-based'):
            _mc(cfg)._validate_sampling_temperature()

    def test_validate_sampling_temperature_off_needs_nothing(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['sampling_temperature'] = 1
        _mc(cfg)._validate_sampling_temperature()


class TestValidateUnfreezingRamp:
    """Test ModelConfig._validate_unfreezing_ramp."""

    @staticmethod
    def _step_cfg(ramp: str | None, ramp_steps: int | None) -> dict:
        cfg = _singleview_cfg_dict()
        t = cfg['training']
        for key in ('unfreezing_epoch', 'min_epochs', 'max_epochs'):
            del t[key]
        t.update({'unfreezing_step': 600, 'min_steps': 9000, 'max_steps': 9000})
        t['lr_scheduler_params'] = {'multisteplr': {'milestone_steps': [4500], 'gamma': 0.5}}
        if ramp is not None:
            t['unfreezing_ramp'] = ramp
        if ramp_steps is not None:
            t['unfreezing_ramp_steps'] = ramp_steps
        return cfg

    @pytest.mark.parametrize(
        'ramp,ramp_steps', [(None, None), ('geometric', None), ('linear', 500)],
    )
    def test_validate_unfreezing_ramp_valid(self, ramp, ramp_steps):
        _mc(self._step_cfg(ramp, ramp_steps))._validate_unfreezing_ramp()

    def test_validate_unfreezing_ramp_unknown(self):
        with pytest.raises(AssertionError, match="'geometric' or 'linear'"):
            _mc(self._step_cfg('cosine', None))._validate_unfreezing_ramp()

    def test_validate_unfreezing_ramp_linear_needs_steps(self):
        with pytest.raises(AssertionError, match='positive'):
            _mc(self._step_cfg('linear', None))._validate_unfreezing_ramp()

    def test_validate_unfreezing_ramp_linear_needs_step_schedule(self):
        cfg = _singleview_cfg_dict()  # epoch-based
        cfg['training'].update({'unfreezing_ramp': 'linear', 'unfreezing_ramp_steps': 500})
        with pytest.raises(AssertionError, match='step-based'):
            _mc(cfg)._validate_unfreezing_ramp()

    def test_validate_unfreezing_ramp_geometric_rejects_steps(self):
        with pytest.raises(AssertionError, match='only used with'):
            _mc(self._step_cfg(None, 500))._validate_unfreezing_ramp()


class TestValidateModel:
    """Test ModelConfig._validate_model."""

    def test_validate_model_valid_singleview(self):
        _mc(_singleview_cfg_dict())._validate_model()

    def test_validate_model_valid_multiview(self):
        _mc(_multiview_cfg_dict())._validate_model()

    def test_validate_model_invalid_model_type(self):
        cfg = _singleview_cfg_dict()
        cfg['model']['model_type'] = 'invalid_type'
        with pytest.raises(AssertionError, match="model.model_type 'invalid_type' is not one of"):
            _mc(cfg)._validate_model()

    def test_validate_model_multiview_wrong_model_type(self):
        cfg = _multiview_cfg_dict()
        cfg['model']['model_type'] = 'heatmap'
        with pytest.warns(UserWarning, match='heatmap_multiview_transformer'):
            _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_wrong_model_type_raises(self):
        """AssertionError (not just a warning) when a camera-dependent loss is active but
        model_type isn't heatmap_multiview_transformer -- only that model class populates the
        3D keys these losses need; otherwise training crashes later with a confusing TypeError
        from deep inside LossFactory instead of a clear message."""
        cfg = _multiview_cfg_dict()
        cfg['model']['model_type'] = 'heatmap'
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        with pytest.raises(
            AssertionError, match="model.model_type must be 'heatmap_multiview_transformer'"
        ):
            _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_wrong_imgaug(self):
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        cfg['training']['imgaug'] = 'default'
        with pytest.raises(AssertionError, match="training.imgaug must be 'dlc'"):
            _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_imgaug_3d_false(self):
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        cfg['training']['imgaug_3d'] = False
        with pytest.raises(AssertionError, match='imgaug_3d must be true'):
            _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_no_camera_params_raises(self, tmp_path):
        """AssertionError raised when the loss is active but no camera params can resolve
        (neither camera_params_file nor an auto-discoverable calibration.toml/calibrations/
        dir exist) -- otherwise the loss would silently never get added at train time."""
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        cfg['data']['data_dir'] = str(tmp_path)
        with pytest.raises(AssertionError, match='no camera parameters were found'):
            _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_camera_params_file_passes(self, tmp_path):
        """No error when data.camera_params_file is set, even without a calibration.toml."""
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        cfg['data']['data_dir'] = str(tmp_path)
        cfg['data']['camera_params_file'] = str(tmp_path / 'camera_params.csv')
        _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_auto_discovered_calibration_passes(
        self, tmp_path,
    ):
        """No error when camera_params_file is unset but a calibration.toml is auto-discovered
        at data.data_dir."""
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        cfg['data']['data_dir'] = str(tmp_path)
        (tmp_path / 'calibration.toml').write_text('')
        _mc(cfg)._validate_model()

    def test_validate_model_reprojection_loss_null_log_weight_skips_augmentation_check(self):
        # log_weight=None means the loss is inactive; augmentation check should not fire.
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = None
        cfg['training']['imgaug'] = 'default'
        cfg['training']['imgaug_3d'] = False
        _mc(cfg)._validate_model()

    def test_validate_model_no_reprojection_loss_section_skips_augmentation_check(self):
        # Missing losses section entirely should not trigger the augmentation check.
        cfg = _multiview_cfg_dict()
        del cfg['losses']['supervised_reprojection_heatmap_mse']
        cfg['training']['imgaug_3d'] = False
        _mc(cfg)._validate_model()

    def test_validate_model_pairwise_projections_wrong_imgaug(self):
        """supervised_pairwise_projections gets the same validation as the reprojection loss."""
        cfg = _multiview_cfg_dict()
        del cfg['losses']['supervised_reprojection_heatmap_mse']
        cfg['losses']['supervised_pairwise_projections'] = {'log_weight': 3.0}
        cfg['training']['imgaug'] = 'default'
        with pytest.raises(AssertionError, match="training.imgaug must be 'dlc'"):
            _mc(cfg)._validate_model()

    def test_validate_model_pairwise_projections_imgaug_3d_false(self):
        cfg = _multiview_cfg_dict()
        del cfg['losses']['supervised_reprojection_heatmap_mse']
        cfg['losses']['supervised_pairwise_projections'] = {'log_weight': 3.0}
        cfg['training']['imgaug_3d'] = False
        with pytest.raises(AssertionError, match='imgaug_3d must be true'):
            _mc(cfg)._validate_model()

    def test_validate_model_pairwise_projections_no_camera_params_raises(self, tmp_path):
        cfg = _multiview_cfg_dict()
        del cfg['losses']['supervised_reprojection_heatmap_mse']
        cfg['losses']['supervised_pairwise_projections'] = {'log_weight': 3.0}
        cfg['data']['data_dir'] = str(tmp_path)
        with pytest.raises(AssertionError, match='no camera parameters were found'):
            _mc(cfg)._validate_model()

    def test_validate_model_pairwise_projections_auto_discovered_calibration_passes(
        self, tmp_path,
    ):
        cfg = _multiview_cfg_dict()
        del cfg['losses']['supervised_reprojection_heatmap_mse']
        cfg['losses']['supervised_pairwise_projections'] = {'log_weight': 3.0}
        cfg['data']['data_dir'] = str(tmp_path)
        (tmp_path / 'calibration.toml').write_text('')
        _mc(cfg)._validate_model()

    def test_validate_model_both_camera_dependent_losses_validated_independently(
        self, tmp_path,
    ):
        """Both losses active: a failure in either one's requirements is caught."""
        cfg = _multiview_cfg_dict()
        cfg['losses']['supervised_reprojection_heatmap_mse']['log_weight'] = 3.0
        cfg['losses']['supervised_pairwise_projections'] = {'log_weight': 3.0}
        cfg['data']['data_dir'] = str(tmp_path)
        with pytest.raises(AssertionError, match='no camera parameters were found'):
            _mc(cfg)._validate_model()


# ---------------------------------------------------------------------------
# _validate_losses
# ---------------------------------------------------------------------------

class TestValidateLosses:
    """Test ModelConfig._validate_losses."""

    def test_validate_losses_no_losses_to_use(self):
        """Absent losses_to_use → passes without inspecting cfg.losses."""
        _mc(_singleview_cfg_dict())._validate_losses()

    def test_validate_losses_empty_list(self):
        """Empty losses_to_use list → passes."""
        cfg = _singleview_cfg_dict()
        cfg['model']['losses_to_use'] = []
        _mc(cfg)._validate_losses()

    def test_validate_losses_valid_float_log_weight(self):
        """A loss with a float log_weight passes."""
        cfg = _singleview_cfg_dict()
        cfg['model']['losses_to_use'] = ['temporal_norm']
        cfg['losses']['temporal_norm'] = {'log_weight': 0.5}
        _mc(cfg)._validate_losses()

    def test_validate_losses_null_log_weight_skipped(self):
        """log_weight=null means the loss is inactive; no assertion fires."""
        cfg = _singleview_cfg_dict()
        cfg['model']['losses_to_use'] = ['temporal_norm']
        cfg['losses']['temporal_norm'] = {'log_weight': None}
        _mc(cfg)._validate_losses()

    def test_validate_losses_missing_loss_cfg_skipped(self):
        """A loss in losses_to_use with no entry in cfg.losses is skipped."""
        cfg = _singleview_cfg_dict()
        cfg['model']['losses_to_use'] = ['temporal_norm']
        # 'temporal_norm' is absent from cfg['losses']
        _mc(cfg)._validate_losses()

    def test_validate_losses_string_log_weight_raises(self):
        """A string log_weight raises AssertionError."""
        cfg = _singleview_cfg_dict()
        cfg['model']['losses_to_use'] = ['temporal_norm']
        cfg['losses']['temporal_norm'] = {'log_weight': '0.5'}
        with pytest.raises(AssertionError, match='log_weight must be numeric'):
            _mc(cfg)._validate_losses()


# ---------------------------------------------------------------------------
# validate (top-level)
# ---------------------------------------------------------------------------

class TestValidate:
    """Test ModelConfig.validate end-to-end."""

    def test_validate_valid_singleview(self):
        _mc(_singleview_cfg_dict()).validate()

    def test_validate_valid_multiview(self):
        _mc(_multiview_cfg_dict()).validate()

    def test_validate_propagates_data_error(self):
        cfg = _singleview_cfg_dict()
        cfg['data']['num_keypoints'] = None
        with pytest.raises(AssertionError, match='num_keypoints must be set'):
            _mc(cfg).validate()

    def test_validate_propagates_training_error(self):
        cfg = _singleview_cfg_dict()
        cfg['training']['train_prob'] = 0.9
        cfg['training']['val_prob'] = 0.2
        with pytest.raises(AssertionError, match='train_prob'):
            _mc(cfg).validate()

    def test_validate_propagates_model_error(self):
        cfg = _singleview_cfg_dict()
        cfg['model']['model_type'] = 'bad'
        with pytest.raises(AssertionError, match="model.model_type 'bad'"):
            _mc(cfg).validate()

    def test_validate_propagates_losses_error(self):
        cfg = _singleview_cfg_dict()
        cfg['model']['losses_to_use'] = ['temporal_norm']
        cfg['losses']['temporal_norm'] = {'log_weight': 'bad'}
        with pytest.raises(AssertionError, match='log_weight must be numeric'):
            _mc(cfg).validate()


class TestCfgForPrediction:
    """Test the function cfg_for_prediction."""

    @staticmethod
    def _cfg(**training) -> DictConfig:
        cfg = _singleview_cfg_dict()
        cfg['training'].update(training)
        out = OmegaConf.create(cfg)
        assert isinstance(out, DictConfig)
        return out

    def test_cfg_for_prediction_switches_off_every_training_only_option(self):
        cfg = self._cfg(
            imgaug_hflip=True, imgaug_per_dataset_zoom={'a': 0.5}, sampling_temperature=2,
        )
        cfg_pred = cfg_for_prediction(cfg)
        for key, value in TRAINING_ONLY_OPTIONS.items():
            assert cfg_pred.training[key] == value

    def test_cfg_for_prediction_does_not_mutate_input(self):
        cfg = self._cfg(imgaug_hflip=True)
        cfg_for_prediction(cfg)
        assert cfg.training.imgaug == 'dlc'
        assert cfg.training.imgaug_hflip is True

    def test_cfg_for_prediction_struct_mode_with_missing_keys(self):
        # configs saved by older versions lack the newer training-only keys
        cfg = self._cfg()
        assert 'imgaug_hflip' not in cfg.training
        OmegaConf.set_struct(cfg, True)
        cfg_pred = cfg_for_prediction(cfg)
        assert cfg_pred.training.imgaug_hflip is False

    def test_cfg_for_prediction_idempotent(self):
        once = cfg_for_prediction(self._cfg(sampling_temperature=2))
        assert cfg_for_prediction(once) == once

    def test_cfg_for_prediction_new_csv_clears_dataset_names(self):
        cfg = self._cfg()
        cfg.data.dataset_names = ['a', 'b']
        assert cfg_for_prediction(cfg).data.dataset_names == ['a', 'b']
        assert cfg_for_prediction(cfg, new_csv=True).data.dataset_names is None

    def test_cfg_for_prediction_new_csv_struct_mode_missing_key(self):
        cfg = self._cfg()
        OmegaConf.set_struct(cfg, True)
        assert cfg_for_prediction(cfg, new_csv=True).data.dataset_names is None
