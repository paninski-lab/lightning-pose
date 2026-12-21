"""Wrapper around an OmegaConf config with convenience methods for common config queries."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any, get_args

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from lightning_pose.data.datasets import has_calibration_files
from lightning_pose.io.paths import return_absolute_path
from lightning_pose.io.videos import (
    group_videos_by_session,
    list_video_files,
    normalize_video_paths,
    require_videos,
)
from lightning_pose.models import ALLOWED_MODEL_TYPES

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []

# training-only options and the value that switches each off for prediction. Every option that
# changes how training data is augmented or ordered belongs here; if it is missing, labeled-frame
# prediction silently runs with it and evaluation metrics are wrong.
TRAINING_ONLY_OPTIONS: dict[str, Any] = {
    'imgaug': 'default',  # resize only
    'imgaug_hflip': False,
    'imgaug_per_dataset_zoom': None,
    'sampling_temperature': None,  # prediction iterates the data in order
}


def cfg_for_prediction(
    cfg: DictConfig | ListConfig,
    new_csv: bool = False,
) -> DictConfig | ListConfig:
    """Return a copy of ``cfg`` with everything that only matters for training switched off.

    Single place to reset training-only state before building a prediction data module (see
    :data:`TRAINING_ONLY_OPTIONS`). Idempotent, and the input is not modified.

    Args:
        cfg: model config, possibly in struct mode and possibly saved by an older version that
            lacks the training-only keys (they are added, hence ``open_dict``).
        new_csv: True when predicting on a label CSV other than the training CSV. Such a CSV
            need not follow the ``labeled-data/<dataset>/<session>/<frame>`` layout that
            ``data.dataset_names`` ids are parsed from, so multi-dataset identity is cleared.

    Returns:
        the prediction config.
    """
    cfg_pred = copy.deepcopy(cfg)
    with open_dict(cfg_pred):
        for key, value in TRAINING_ONLY_OPTIONS.items():
            cfg_pred.training[key] = value
        # unsupervised losses only apply during training and need CUDA + DALI;
        # clear them so prediction always builds a supervised BaseDataModule
        if isinstance(cfg_pred, DictConfig) and cfg_pred.get('model') is not None:
            cfg_pred.model.losses_to_use = []
        if new_csv:
            cfg_pred.data.dataset_names = None
    return cfg_pred


class ModelConfig:
    """Wraps an OmegaConf config and exposes convenience methods.

    Prefer constructing via `from_yaml_file` when loading a saved model, or by passing
    a `DictConfig` directly when composing configs programmatically with Hydra.

    Attributes:
        cfg: The underlying OmegaConf config object. Access raw config values here.

    Examples:
        >>> config = ModelConfig.from_yaml_file("outputs/2024-01-01/12-00-00/config.yaml")
        >>> config.is_multi_view()
        False
        >>> config.cfg.model.backbone
        'resnet50_animal_ap10k'
    """

    @staticmethod
    def from_yaml_file(filepath: str | Path) -> ModelConfig:
        """Load a config from a YAML file on disk.

        Args:
            filepath: path to a ``config.yaml`` file, typically found in a model output directory.

        Returns:
            ModelConfig wrapping the loaded config.
        """
        return ModelConfig(OmegaConf.load(filepath))

    def __init__(self, cfg: DictConfig | ListConfig) -> None:
        """Initialize from an existing OmegaConf config.

        Automatically normalizes the legacy ``cfg.data.keypoints`` field to
        ``cfg.data.keypoint_names`` for backwards compatibility with models saved by the LP App.

        Args:
            cfg: OmegaConf config, typically produced by Hydra or `OmegaConf.load`.
        """
        # patch keypoint_names with keypoints in case the user
        # is predicting on an LP App's model.
        # https://github.com/paninski-lab/lightning-pose/issues/268
        if 'keypoints' in cfg.data and 'keypoint_names' not in cfg.data:
            with open_dict(cfg.data):
                cfg.data.keypoint_names = cfg.data.keypoints
                del cfg.data.keypoints
        self.cfg = cfg

    def is_single_view(self) -> bool:
        """Return True if the model was trained on a single camera view.

        Returns:
            True when ``cfg.data.view_names`` is absent or unset.
        """
        return not self.is_multi_view()

    def is_multi_view(self) -> bool:
        """Return True if the model was trained on multiple camera views.

        Returns:
            True when ``cfg.data.view_names`` is set and contains more than one entry.

        Raises:
            ValueError: if ``view_names`` is set but contains only one entry, which is
                invalid — single-view models should omit ``view_names`` entirely.
        """
        if self.cfg.data.get('view_names') is None:
            return False
        if len(self.cfg.data.view_names) == 1:
            raise ValueError('view_names should not be specified if there is only one view.')
        return True

    def test_video_files_singleview(self) -> list[Path]:
        """Return the list of test video files for a single-view model.

        Resolves paths relative to ``cfg.eval.test_videos_directory``.

        Returns:
            list of absolute paths to video files.

        Raises:
            AssertionError: if called on a multi-view model.
        """
        assert self.is_single_view(), 'Use test_video_files_multiview for multi-view'
        files = normalize_video_paths(return_absolute_path(self.cfg.eval.test_videos_directory))
        return [Path(f) for f in files]

    def test_video_files_multiview(self) -> list[list[Path]]:
        """Return the list of test video files grouped by session for a multi-view model.

        Each inner list contains one video file per view, all from the same recording session,
        in the same order as ``cfg.data.view_names``.

        Returns:
            list of per-session video file groups, where each group is a list of paths
            ordered by view.

        Raises:
            AssertionError: if called on a single-view model.
            FileNotFoundError: if ``cfg.eval.test_videos_directory`` is missing or has no videos.
        """
        assert self.is_multi_view()
        video_dir = Path(self.cfg.eval.test_videos_directory)
        require_videos(video_dir, purpose='multiview test-video prediction')
        return group_videos_by_session(
            list_video_files(video_dir),
            list(self.cfg.data.view_names),
        )

    def validate(self) -> None:
        """Run all config validation checks.

        Raises:
            AssertionError: if any validation check fails.
        """
        self._validate_data()
        self._validate_training()
        self._validate_model()
        self._validate_losses()

    def _validate_data(self) -> None:
        """Validate the ``data`` config section.

        Checks:
        - ``num_keypoints`` is set and positive.
        - ``keypoint_names``, if set, has length equal to ``num_keypoints``.
        - For multi-view models, ``view_names`` and ``csv_file`` have the same length.
        - ``image_resize_dims`` height and width, if set, are multiples of 128.

        Raises:
            AssertionError: if any check fails.
        """
        assert self.cfg.data.num_keypoints is not None, \
            'data.num_keypoints must be set'
        assert self.cfg.data.num_keypoints > 0, \
            f'data.num_keypoints must be positive, got {self.cfg.data.num_keypoints}'

        if self.cfg.data.keypoint_names is not None:
            n_names = len(self.cfg.data.keypoint_names)
            n_kp = self.cfg.data.num_keypoints
            assert n_names == n_kp, (
                f'len(data.keypoint_names) ({n_names}) must equal '
                f'data.num_keypoints ({n_kp})'
            )

        if self.is_multi_view():
            n_views = len(self.cfg.data.view_names)
            n_csv = len(self.cfg.data.csv_file)
            assert n_views == n_csv, (
                f'len(data.view_names) ({n_views}) must equal '
                f'len(data.csv_file) ({n_csv})'
            )

        for dim in ('height', 'width'):
            val = self.cfg.data.image_resize_dims.get(dim)
            if val is not None:
                assert val % 128 == 0, (
                    f'data.image_resize_dims.{dim} ({val}) must be a multiple of 128'
                )

    def _validate_training(self) -> None:
        """Validate the ``training`` config section.

        Checks:
        - ``train_prob + val_prob`` does not exceed 1.0.
        - ``ckpt_every_n_epochs``, if set, is divisible by ``check_val_every_n_epoch``.
        - LR scheduler milestones do not exceed ``max_epochs`` (or ``max_steps``).
        - Step- and epoch-based fields are not mixed (delegates to
          :meth:`_validate_steps_vs_epochs`).
        - Temperature sampling is configured consistently (delegates to
          :meth:`_validate_sampling_temperature`).
        - The backbone unfreezing ramp is configured consistently (delegates to
          :meth:`_validate_unfreezing_ramp`).

        Raises:
            AssertionError: if any check fails.
            ValueError: if step- and epoch-based fields are mixed or missing.
        """
        train_prob = self.cfg.training.train_prob
        val_prob = self.cfg.training.val_prob
        assert train_prob + val_prob <= 1.0, (
            f'training.train_prob ({train_prob}) + training.val_prob ({val_prob}) '
            f'must be <= 1.0'
        )

        ckpt = self.cfg.training.get('ckpt_every_n_epochs')
        if ckpt is not None:
            check_val = self.cfg.training.check_val_every_n_epoch
            assert ckpt % check_val == 0, (
                f'training.ckpt_every_n_epochs ({ckpt}) must be divisible by '
                f'training.check_val_every_n_epoch ({check_val})'
            )

        multisteplr = self.cfg.training.lr_scheduler_params.get('multisteplr')
        if multisteplr is not None:
            if 'milestones' in multisteplr:
                max_val = self.cfg.training.max_epochs
                assert all(m <= max_val for m in multisteplr.milestones), (
                    f'all training.lr_scheduler_params.multisteplr.milestones must be '
                    f'<= training.max_epochs ({max_val})'
                )
            elif 'milestone_steps' in multisteplr:
                max_val = self.cfg.training.max_steps
                assert all(m <= max_val for m in multisteplr.milestone_steps), (
                    f'all training.lr_scheduler_params.multisteplr.milestone_steps must be '
                    f'<= training.max_steps ({max_val})'
                )

        self._validate_steps_vs_epochs()
        self._validate_sampling_temperature()
        self._validate_unfreezing_ramp()

    def _validate_unfreezing_ramp(self) -> None:
        """Validate ``training.unfreezing_ramp`` and ``training.unfreezing_ramp_steps``.

        The default ``geometric`` ramp takes no length. The ``linear`` ramp needs a positive
        ``unfreezing_ramp_steps`` and a step-based schedule (``unfreezing_step``).

        Raises:
            AssertionError: if any requirement is not met.
        """
        ramp = self.cfg.training.get('unfreezing_ramp', 'geometric')
        ramp_steps = self.cfg.training.get('unfreezing_ramp_steps')
        assert ramp in ('geometric', 'linear'), (
            f"training.unfreezing_ramp must be 'geometric' or 'linear', got '{ramp}'"
        )
        if ramp == 'linear':
            assert 'unfreezing_step' in self.cfg.training, (
                "training.unfreezing_ramp='linear' requires a step-based schedule "
                '(training.unfreezing_step)'
            )
            assert ramp_steps is not None and ramp_steps > 0, (
                "training.unfreezing_ramp='linear' requires a positive "
                'training.unfreezing_ramp_steps'
            )
        else:
            assert ramp_steps is None, (
                "training.unfreezing_ramp_steps is only used with unfreezing_ramp='linear'"
            )

    def _validate_sampling_temperature(self) -> None:
        """Validate ``training.sampling_temperature`` (multi-dataset temperature sampling).

        Temperature sampling (a value other than ``null`` or 1) needs per-example dataset ids
        (``data.dataset_names``) and a single-view model. Its epochs vary in length, so the
        schedule must be step-based.

        Raises:
            AssertionError: if any requirement is not met.
        """
        temperature = self.cfg.training.get('sampling_temperature')
        if temperature is None or float(temperature) == 1:
            return
        assert float(temperature) > 1, (
            f'training.sampling_temperature must be null, 1, or > 1, got {temperature}'
        )
        assert self.cfg.data.get('dataset_names'), (
            'training.sampling_temperature requires data.dataset_names'
        )
        assert not self.is_multi_view(), (
            'training.sampling_temperature is not supported for multiview models'
        )
        assert 'max_steps' in self.cfg.training, (
            'training.sampling_temperature changes the epoch length, so the schedule must be '
            'step-based (min_steps, max_steps, unfreezing_step, milestone_steps)'
        )

    def _validate_camera_dependent_loss(self, loss_name: str) -> None:
        """Validate a single camera-dependent multi-view loss, if active.

        Both ``supervised_reprojection_heatmap_mse`` and ``supervised_pairwise_projections``
        require the same setup: ``model.model_type == "heatmap_multiview_transformer"`` (only
        that class's ``get_loss_inputs_labeled`` populates the 3D/reprojected keypoints these
        losses need -- any other model type raises a confusing ``TypeError`` from deep inside
        :class:`~lightning_pose.losses.factory.LossFactory` instead), a 3D-safe augmentation
        pipeline (``training.imgaug == "dlc"``, which gets silently promoted to ``dlc-mv`` —
        see :func:`lightning_pose.data.factory.get_imgaug_transform`), ``training.imgaug_3d``
        set to ``true``, and resolvable camera parameters. Without all of these, the loss
        either never gets added (see :func:`lightning_pose.losses.factory.get_loss_factories`)
        or is trained against geometrically-inconsistent per-view augmentations.

        Args:
            loss_name: config key under ``losses``, e.g. ``"supervised_reprojection_heatmap_mse"``.

        Raises:
            AssertionError: if the loss is active and any requirement is not met.
        """
        loss_cfg = self.cfg.losses.get(loss_name)
        if loss_cfg is None or loss_cfg.get('log_weight') is None:
            return

        assert self.cfg.model.model_type == 'heatmap_multiview_transformer', (
            f"model.model_type must be 'heatmap_multiview_transformer' when losses.{loss_name} "
            "is active -- only that model class populates the 3D keypoints this loss requires"
        )
        assert self.cfg.training.imgaug == 'dlc', (
            f"training.imgaug must be 'dlc' when losses.{loss_name} is active"
        )
        assert self.cfg.training.get('imgaug_3d') is True, (
            f'training.imgaug_3d must be true when losses.{loss_name} is active'
        )
        has_cam_params = bool(
            self.cfg.data.get('camera_params_file')
            or has_calibration_files(self.cfg.data.data_dir)
        )
        assert has_cam_params, (
            f'losses.{loss_name} is active but no camera parameters were found: set '
            'data.camera_params_file, or provide a calibration.toml (or '
            'calibrations/<session>.toml) at data.data_dir for auto-discovery. Without '
            'camera parameters this loss is silently never added at train time.'
        )

    def _validate_model(self) -> None:
        """Validate the ``model`` config section.

        Checks:
        - ``model_type`` is a recognized value.
        - Multi-view models use ``heatmap_multiview_transformer``.
        - When ``losses.supervised_reprojection_heatmap_mse`` or
          ``losses.supervised_pairwise_projections`` is active, see
          :meth:`_validate_camera_dependent_loss`.

        Raises:
            AssertionError: if any check fails.
        """
        allowed = set(get_args(ALLOWED_MODEL_TYPES))
        model_type = self.cfg.model.model_type
        assert model_type in allowed, (
            f"model.model_type '{model_type}' is not one of {sorted(allowed)}"
        )

        if self.is_multi_view():
            # too strict; doesn't allow single-view models to be trained on multi-view data
            # assert model_type == 'heatmap_multiview_transformer', (
            #     f"multi-view models require model.model_type = 'heatmap_multiview_transformer', "
            #     f"got '{model_type}'"
            # )
            if model_type != 'heatmap_multiview_transformer':
                warnings.warn(
                    "multi-view models require "
                    f"model.model_type = 'heatmap_multiview_transformer', got '{model_type}'",
                    stacklevel=2,
                )

            self._validate_camera_dependent_loss('supervised_reprojection_heatmap_mse')
            self._validate_camera_dependent_loss('supervised_pairwise_projections')

    def _validate_losses(self) -> None:
        """Validate the ``losses`` config section.

        Checks:
        - For each loss listed in ``model.losses_to_use``, if a ``log_weight`` is
          configured it must be a numeric value (int or float); a string or other type
          would silently produce wrong training behavior.

        Raises:
            AssertionError: if any check fails.
        """
        losses_to_use = self.cfg.model.get('losses_to_use') or []
        for loss_name in losses_to_use:
            if not loss_name:
                continue
            loss_cfg = self.cfg.losses.get(loss_name)
            if loss_cfg is None:
                continue
            log_weight = loss_cfg.get('log_weight')
            if log_weight is not None:
                assert isinstance(log_weight, (int, float)), (
                    f'losses.{loss_name}.log_weight must be numeric (int or float), '
                    f'got {type(log_weight).__name__}: {log_weight!r}'
                )

    def _validate_steps_vs_epochs(self) -> None:
        """Ensure the training schedule uses either steps or epochs, not a mix of both.

        The config must use one of two mutually exclusive modes:
        - epoch-based: ``min_epochs``, ``max_epochs``, ``unfreezing_epoch``, ``milestones``
        - step-based: ``min_steps``, ``max_steps``, ``unfreezing_step``, ``milestone_steps``

        The mode is step-based if ``min_steps`` or ``max_steps`` is set, else epoch-based. Every
        problem is reported in one error, naming the keys to remove and the keys to add.

        Raises:
            ValueError: if the fields of the other mode are present, or fields of the mode in
                use are missing.
        """
        training = self.cfg.training
        multisteplr = training.get('lr_scheduler_params', {}).get('multisteplr')
        lr_prefix = 'training.lr_scheduler_params.multisteplr'

        # (key path, container, key)
        step_keys = [
            ('training.min_steps', training, 'min_steps'),
            ('training.max_steps', training, 'max_steps'),
            ('training.unfreezing_step', training, 'unfreezing_step'),
        ]
        epoch_keys = [
            ('training.min_epochs', training, 'min_epochs'),
            ('training.max_epochs', training, 'max_epochs'),
            ('training.unfreezing_epoch', training, 'unfreezing_epoch'),
        ]
        if multisteplr is not None:
            step_keys.append((f'{lr_prefix}.milestone_steps', multisteplr, 'milestone_steps'))
            epoch_keys.append((f'{lr_prefix}.milestones', multisteplr, 'milestones'))

        is_step_based = 'min_steps' in training or 'max_steps' in training
        keys_used, keys_other = (step_keys, epoch_keys) if is_step_based else (
            (epoch_keys, step_keys)
        )
        mode, mode_other = ('step', 'epoch') if is_step_based else ('epoch', 'step')

        to_remove = [path for path, node, key in keys_other if key in node]
        to_add = [path for path, node, key in keys_used if key not in node]
        if not to_remove and not to_add:
            return

        if is_step_based:
            reason = 'training.min_steps or training.max_steps is set, so training is step-based'
        else:
            reason = (
                'neither training.min_steps nor training.max_steps is set, so training is '
                'epoch-based'
            )
        problems = []
        if to_remove:
            keys = ', '.join(to_remove)
            problems.append(f'remove {keys} (these are {mode_other}-based)')
        if to_add:
            keys = ', '.join(to_add)
            problems.append(f'add {keys} (these are {mode}-based)')
        problems_str = '; '.join(problems)
        raise ValueError(
            f'invalid training schedule: {reason}; {problems_str}. '
            f'Use either steps or epochs, not both.'
        )
