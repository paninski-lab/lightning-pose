"""Tests for models/factory.py — get_model and get_model_class."""

import copy
import json
import logging
from typing import Any

import pytest
import torch

from lightning_pose.data import get_data_module
from lightning_pose.losses import get_loss_factories
from lightning_pose.losses.factory import LossFactory
from lightning_pose.losses.losses import HeatmapMSELoss, RegressionMSELoss, TemporalLoss
from lightning_pose.models import HeatmapTracker, RegressionTracker, get_model
from lightning_pose.models.factory import (
    _loss_required_keys,
    _tracker_output_keys,
    _validate_loss_model_compatibility,
    get_model_class,
)
from lightning_pose.models.heads import HeatmapHead, HeatmapNonlinearHead
from lightning_pose.models.teacher import AnchorTeacher


class TestGetModel:
    """Test the get_model function."""

    def _make_regression_cfg(self, cfg):
        """Return a minimal supervised regression cfg that avoids network downloads."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'regression'
        cfg_tmp.model.backbone = 'resnet18'
        cfg_tmp.model.backbone_pretrained = False
        return cfg_tmp

    def _build_model(self, cfg_tmp, base_dataset):
        """Create a regression model from cfg and base_dataset."""
        data_module = get_data_module(cfg_tmp, dataset=base_dataset, video_dir=None)
        loss_factories = get_loss_factories(cfg_tmp, data_module=data_module)
        return get_model(cfg_tmp, data_module=data_module, loss_factories=loss_factories)

    def test_get_model_semi_supervised_raises_without_cuda(self, cfg, mocker):
        """get_model must call require_cuda_for_semi_supervised -- unit-tested in
        tests/utils/test_device.py -- before doing any other construction work, so
        data_module/loss_factories are never touched when this raises."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = ['temporal']
        mocker.patch('lightning_pose.utils.device.torch.cuda.is_available', return_value=False)
        with pytest.raises(RuntimeError, match='requires an NVIDIA GPU with CUDA'):
            get_model(cfg_tmp, data_module=None, loss_factories={})

    def test_get_model_loads_checkpoint_from_ckpt_file(self, cfg, base_dataset, tmp_path):
        """Loads weights from a .ckpt path directly into the model."""
        cfg_tmp = self._make_regression_cfg(cfg)
        model = self._build_model(cfg_tmp, base_dataset)

        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': model.state_dict()}, ckpt_path)

        cfg_tmp.model.checkpoint = ckpt_path
        loaded = self._build_model(cfg_tmp, base_dataset)

        for (k1, v1), (k2, v2) in zip(
            model.state_dict().items(), loaded.state_dict().items(), strict=True,
        ):
            assert k1 == k2
            assert torch.allclose(v1, v2)

    def test_get_model_loads_checkpoint_from_directory(self, cfg, base_dataset, tmp_path):
        """Globs for .ckpt inside a directory when checkpoint is a directory path."""
        cfg_tmp = self._make_regression_cfg(cfg)
        model = self._build_model(cfg_tmp, base_dataset)

        ckpt_dir = tmp_path / 'checkpoints'
        ckpt_dir.mkdir()
        torch.save({'state_dict': model.state_dict()}, ckpt_dir / 'best.ckpt')

        cfg_tmp.model.checkpoint = str(ckpt_dir)
        loaded = self._build_model(cfg_tmp, base_dataset)

        for (k1, v1), (k2, v2) in zip(
            model.state_dict().items(), loaded.state_dict().items(), strict=True,
        ):
            assert k1 == k2
            assert torch.allclose(v1, v2)

    def test_get_model_checkpoint_loads_backbone_only_on_head_mismatch(
        self, cfg, base_dataset, tmp_path, caplog,
    ):
        """Falls back to backbone-only weights, with a warning, on a head shape mismatch."""
        cfg_tmp = self._make_regression_cfg(cfg)
        model = self._build_model(cfg_tmp, base_dataset)

        state_dict = model.state_dict()
        # corrupt one non-backbone key with a wrong shape to trigger RuntimeError
        non_backbone_key = next(k for k in state_dict if 'backbone' not in k)
        state_dict[non_backbone_key] = torch.zeros(1)

        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': state_dict}, ckpt_path)
        cfg_tmp.model.checkpoint = ckpt_path

        # should succeed: RuntimeError triggers backbone-only fallback, with a warning
        with caplog.at_level(logging.WARNING, logger='lightning_pose.models.factory'):
            loaded = self._build_model(cfg_tmp, base_dataset)
        assert 'BACKBONE weights only' in caplog.text
        assert non_backbone_key in caplog.text

        # backbone weights loaded from checkpoint must match
        for k, v in model.state_dict().items():
            if 'backbone' in k:
                assert torch.allclose(loaded.state_dict()[k], v), f'backbone mismatch at {k}'


class TestGetModelAnchor:
    """Test how get_model attaches the anchor teacher (model.anchor)."""

    @staticmethod
    def _cfg(cfg, **anchor):
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'heatmap'
        cfg_tmp.model.backbone = 'resnet18'
        cfg_tmp.model.backbone_pretrained = False
        if anchor:
            cfg_tmp.model.anchor = anchor
        return cfg_tmp

    @staticmethod
    def _build(cfg_tmp, base_dataset):
        data_module = get_data_module(cfg_tmp, dataset=base_dataset, video_dir=None)
        loss_factories = get_loss_factories(cfg_tmp, data_module=data_module)
        return get_model(cfg_tmp, data_module=data_module, loss_factories=loss_factories)

    def test_get_model_without_anchor_has_no_teacher(self, cfg, base_dataset):
        model = self._build(self._cfg(cfg), base_dataset)
        assert AnchorTeacher.of(model) is None

    def test_get_model_anchor_requires_checkpoint(self, cfg, base_dataset):
        with pytest.raises(ValueError, match='requires model.checkpoint'):
            self._build(self._cfg(cfg, weight=1.0), base_dataset)

    def test_get_model_anchor_attaches_frozen_copy(self, cfg, base_dataset, tmp_path):
        cfg_tmp = self._cfg(cfg)
        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': self._build(cfg_tmp, base_dataset).state_dict()}, ckpt_path)

        cfg_tmp = self._cfg(cfg, weight=1.0)
        cfg_tmp.model.checkpoint = ckpt_path
        model = self._build(cfg_tmp, base_dataset)
        teacher = AnchorTeacher.of(model)
        assert teacher is not None
        # the teacher has the loaded weights, is frozen, and is not part of the student
        assert teacher.module is not model
        assert all(not p.requires_grad for p in teacher.module.parameters())
        assert not any(name.startswith('_anchor') for name in model.state_dict())
        assert any(p.requires_grad for p in model.parameters())
        for (k1, v1), (k2, v2) in zip(
            model.state_dict().items(), teacher.module.state_dict().items(), strict=True,
        ):
            assert k1 == k2
            assert torch.allclose(v1, v2)

    def test_get_model_anchor_raises_on_head_mismatch(self, cfg, base_dataset, tmp_path):
        """A checkpoint whose head does not match must not fall back to backbone-only."""
        cfg_tmp = self._cfg(cfg)
        state_dict = self._build(cfg_tmp, base_dataset).state_dict()
        head_key = next(k for k in state_dict if 'backbone' not in k)
        state_dict[head_key] = torch.zeros(1)
        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': state_dict}, ckpt_path)

        cfg_tmp = self._cfg(cfg, weight=1.0)
        cfg_tmp.model.checkpoint = ckpt_path
        with pytest.raises(RuntimeError, match='model.anchor requires the full checkpoint'):
            self._build(cfg_tmp, base_dataset)

    def test_get_model_anchor_raises_on_missing_head_keys(self, cfg, base_dataset, tmp_path):
        """strict=False skips absent keys silently; with an anchor that must be an error."""
        state_dict = self._build(self._cfg(cfg), base_dataset).state_dict()
        head_key = next(k for k in state_dict if 'backbone' not in k)
        del state_dict[head_key]
        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': state_dict}, ckpt_path)

        cfg_tmp = self._cfg(cfg, weight=1.0)
        cfg_tmp.model.checkpoint = ckpt_path
        with pytest.raises(RuntimeError, match='weights are not in it'):
            self._build(cfg_tmp, base_dataset)

    def test_get_model_warns_on_partial_checkpoint(self, cfg, base_dataset, tmp_path, caplog):
        """Without an anchor, absent keys are tolerated but must be reported."""
        state_dict = self._build(self._cfg(cfg), base_dataset).state_dict()
        head_key = next(k for k in state_dict if 'backbone' not in k)
        del state_dict[head_key]
        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': state_dict}, ckpt_path)

        cfg_tmp = self._cfg(cfg)
        cfg_tmp.model.checkpoint = ckpt_path
        with caplog.at_level(logging.WARNING, logger='lightning_pose.models.factory'):
            self._build(cfg_tmp, base_dataset)
        assert 'only partly matches' in caplog.text
        assert head_key in caplog.text

    def test_anchor_loss_reaches_student_through_training_step(
        self, cfg, heatmap_dataset, tmp_path,
    ):
        """End to end: teacher heatmaps flow into the anchor loss and only train the student."""
        cfg_tmp = self._cfg(cfg)
        ckpt_path = str(tmp_path / 'model.ckpt')
        torch.save({'state_dict': self._build(cfg_tmp, heatmap_dataset).state_dict()}, ckpt_path)

        cfg_tmp = self._cfg(cfg, weight=1.0)
        cfg_tmp.model.checkpoint = ckpt_path
        data_module = get_data_module(cfg_tmp, dataset=heatmap_dataset, video_dir=None)
        loss_factories = get_loss_factories(cfg_tmp, data_module=data_module)
        model = get_model(cfg_tmp, data_module=data_module, loss_factories=loss_factories)
        teacher = AnchorTeacher.of(model)
        assert teacher is not None
        model.eval()

        batch: Any = next(iter(data_module.train_dataloader()))
        # keypoint 0 has no label in this batch, so it is the channel the anchor acts on
        batch['heatmaps'][:, 0] = 0.0

        def anchor_loss():
            outputs: Any = model.get_loss_inputs_labeled(batch)
            assert 'heatmaps_teacher' in outputs
            assert model.loss_factory is not None
            _, logs = model.loss_factory(stage='train', **outputs)
            return next(d['value'] for d in logs if d['name'] == 'train_anchor_heatmap_loss')

        # the student starts as an exact copy of the teacher: nothing to anchor
        assert anchor_loss().item() == pytest.approx(0.0, abs=1e-8)

        # drift the student's head: the anchor loss must now see it and push back
        with torch.no_grad():
            for p in model.head.parameters():
                p.add_(0.5 * torch.randn_like(p))
        loss = anchor_loss()
        assert loss.item() > 0
        model.zero_grad()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters())
        assert all(p.grad is None for p in teacher.module.parameters())


class TestHeatmapTrackerHead:
    """Test the head dispatch of HeatmapTracker."""

    def _tracker(self, **kwargs) -> HeatmapTracker:
        return HeatmapTracker(num_keypoints=3, backbone='resnet18', pretrained=False, **kwargs)

    def test_heatmap_tracker_head_default_is_linear(self):
        assert type(self._tracker().head) is HeatmapHead

    def test_heatmap_tracker_head_nonlinear(self):
        tracker = self._tracker(head='heatmap_cnn_nonlinear')
        assert isinstance(tracker.head, HeatmapNonlinearHead)
        assert tracker.head.out_channels == 3

    def test_heatmap_tracker_head_unknown_raises(self):
        with pytest.raises(NotImplementedError, match='not a valid heatmap head'):
            self._tracker(head='nope')

    def test_heatmap_tracker_parameter_groups_without_lora(self):
        groups = self._tracker().get_parameters()
        assert [g['name'] for g in groups] == ['backbone', 'head']
        assert groups[0]['lr'] == 0

    def test_heatmap_tracker_parameter_groups_with_lora(self):
        from lightning_pose.models.backbones.lora import apply_lora, lora_parameters

        tracker = self._tracker()
        # a resnet has no linear layers to adapt; give the backbone one
        tracker.backbone.add_module('q_proj', torch.nn.Linear(4, 4))
        apply_lora(tracker.backbone, targets=['q_proj'], rank=2, alpha=4)
        lora_ids = {id(p) for p in lora_parameters(tracker.backbone)}
        assert lora_ids
        # group order is relied on by UnfreezeBackbone: backbone, head, then LoRA
        groups = tracker.get_parameters()
        assert [g['name'] for g in groups] == ['backbone', 'head', 'lora']
        backbone, _, lora = groups
        assert backbone['lr'] == 0  # frozen base weights; the callback only ramps this group
        assert {id(p) for p in lora['params']} == lora_ids
        assert not any(id(p) in lora_ids for p in backbone['params'])
        assert 'lr' not in lora  # defaults to the global rate

        tracker.lora_lr = 3e-4
        assert tracker.get_parameters()[2]['lr'] == 3e-4


class TestLossRequiredKeys:
    """Test the _loss_required_keys function."""

    def test_loss_required_keys_regression(self):
        """RegressionMSELoss requires keypoints_targ and keypoints_pred."""
        assert _loss_required_keys(RegressionMSELoss) == {'keypoints_targ', 'keypoints_pred'}

    def test_loss_required_keys_heatmap(self):
        """HeatmapMSELoss requires heatmaps_targ and heatmaps_pred."""
        assert _loss_required_keys(HeatmapMSELoss) == {'heatmaps_targ', 'heatmaps_pred'}

    def test_loss_required_keys_excludes_optional_params(self):
        """TemporalLoss's optional confidences param is not treated as required."""
        assert _loss_required_keys(TemporalLoss) == {'keypoints_pred'}


class TestTrackerOutputKeys:
    """Test the _tracker_output_keys function."""

    def test_tracker_output_keys_regression_labeled(self):
        """RegressionTracker.get_loss_inputs_labeled() produces targ/pred keypoints only."""
        keys = _tracker_output_keys(RegressionTracker, 'get_loss_inputs_labeled')
        assert keys == {'keypoints_targ', 'keypoints_pred'}

    def test_tracker_output_keys_heatmap_labeled(self):
        """HeatmapTracker.get_loss_inputs_labeled() produces heatmap and keypoint keys.

        ``heatmaps_teacher`` (anchor teacher) and ``heatmaps_weights`` (batch carries weights)
        are optional.
        """
        keys = _tracker_output_keys(HeatmapTracker, 'get_loss_inputs_labeled')
        assert keys == {
            'heatmaps_targ', 'heatmaps_pred', 'keypoints_targ', 'keypoints_pred', 'confidences',
            'heatmaps_teacher', 'heatmaps_weights',
        }


class TestValidateLossModelCompatibility:
    """Test the _validate_loss_model_compatibility function."""

    def test_validate_loss_model_compatibility_raises_on_mismatch(self):
        """Raises ValueError when a heatmap loss is paired with a regression tracker."""
        loss_factory = LossFactory(
            losses_params_dict={'heatmap_mse': {}},
            data_module=None,
        )
        with pytest.raises(ValueError, match="loss 'heatmap_mse' requires"):
            _validate_loss_model_compatibility(
                RegressionTracker,
                {'supervised': loss_factory},
                semi_supervised=False,
            )

    def test_validate_loss_model_compatibility_passes_on_match(self):
        """Does not raise when the loss's required keys are a subset of the model's outputs."""
        loss_factory = LossFactory(
            losses_params_dict={'regression': {}},
            data_module=None,
        )
        _validate_loss_model_compatibility(
            RegressionTracker,
            {'supervised': loss_factory},
            semi_supervised=False,
        )


class TestGetModelClass:
    """Test the get_model_class function."""

    def test_get_model_class_supervised_regression(self):
        """Returns RegressionTracker for supervised regression."""
        from lightning_pose.models import RegressionTracker
        assert get_model_class('regression', semi_supervised=False) is RegressionTracker

    def test_get_model_class_supervised_heatmap(self):
        """Returns HeatmapTracker for supervised heatmap."""
        from lightning_pose.models import HeatmapTracker
        assert get_model_class('heatmap', semi_supervised=False) is HeatmapTracker

    def test_get_model_class_supervised_heatmap_mhcrnn(self):
        """Returns HeatmapTrackerMHCRNN for supervised heatmap_mhcrnn."""
        from lightning_pose.models import HeatmapTrackerMHCRNN
        assert get_model_class('heatmap_mhcrnn', semi_supervised=False) is HeatmapTrackerMHCRNN

    def test_get_model_class_supervised_heatmap_multiview_transformer(self):
        """Returns HeatmapTrackerMultiviewTransformer for supervised multiview transformer."""
        from lightning_pose.models import HeatmapTrackerMultiviewTransformer
        assert (
            get_model_class('heatmap_multiview_transformer', semi_supervised=False)
            is HeatmapTrackerMultiviewTransformer
        )

    def test_get_model_class_supervised_raises_for_unknown(self):
        """Raises NotImplementedError for an unrecognised supervised model_type."""
        with pytest.raises(NotImplementedError, match='invalid model_type for a fully supervised'):
            get_model_class('unknown_type', semi_supervised=False)  # type: ignore[arg-type]

    def test_get_model_class_semi_supervised_regression(self):
        """Returns SemiSupervisedRegressionTracker for semi-supervised regression."""
        from lightning_pose.models import SemiSupervisedRegressionTracker
        assert (
            get_model_class('regression', semi_supervised=True) is SemiSupervisedRegressionTracker
        )

    def test_get_model_class_semi_supervised_heatmap(self):
        """Returns SemiSupervisedHeatmapTracker for semi-supervised heatmap."""
        from lightning_pose.models import SemiSupervisedHeatmapTracker
        assert get_model_class('heatmap', semi_supervised=True) is SemiSupervisedHeatmapTracker

    def test_get_model_class_semi_supervised_heatmap_mhcrnn(self):
        """Returns SemiSupervisedHeatmapTrackerMHCRNN for semi-supervised heatmap_mhcrnn."""
        from lightning_pose.models import SemiSupervisedHeatmapTrackerMHCRNN
        assert (
            get_model_class('heatmap_mhcrnn', semi_supervised=True)
            is SemiSupervisedHeatmapTrackerMHCRNN
        )

    def test_get_model_class_semi_supervised_heatmap_multiview_transformer(self):
        """Returns SemiSupervisedHeatmapTrackerMultiviewTransformer for semi-supervised variant."""
        from lightning_pose.models import SemiSupervisedHeatmapTrackerMultiviewTransformer
        assert (
            get_model_class('heatmap_multiview_transformer', semi_supervised=True)
            is SemiSupervisedHeatmapTrackerMultiviewTransformer
        )

    def test_get_model_class_semi_supervised_raises_for_unknown(self):
        """Raises NotImplementedError for an unrecognised semi-supervised model_type."""
        with pytest.raises(
            NotImplementedError, match='invalid model_type for a semi-supervised',
        ):
            get_model_class('unknown_type', semi_supervised=True)  # type: ignore[arg-type]


class TestGetModelBackboneConfig:
    """Test building a DINO backbone from the architecture shipped with the weights."""

    @staticmethod
    def _cfg(cfg):
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'heatmap'
        cfg_tmp.model.backbone = 'vitb_dinov3'
        return cfg_tmp

    def test_builds_without_the_hub(self, cfg, base_dataset, tmp_path, mocker):
        """A model dir that ships backbone_config.json never reaches the pre-trained repo."""
        from safetensors.torch import save_file

        from tests.models.backbones.test_vit_dino import tiny_dinov3_config

        def fail(*args, **kwargs):
            raise AssertionError('tried to download from the hub')

        mocker.patch('transformers.AutoModel.from_pretrained', side_effect=fail)
        mocker.patch('transformers.AutoConfig.from_pretrained', side_effect=fail)

        cfg_tmp = self._cfg(cfg)
        cfg_tmp.model.backbone_config = tiny_dinov3_config()
        cfg_tmp.model.backbone_pretrained = False
        data_module = get_data_module(cfg_tmp, dataset=base_dataset, video_dir=None)
        loss_factories = get_loss_factories(cfg_tmp, data_module=data_module)
        source = get_model(cfg_tmp, data_module=data_module, loss_factories=loss_factories)

        # a model dir as exported: weights and the backbone architecture
        save_file(
            {k: v.contiguous() for k, v in source.state_dict().items()},
            str(tmp_path / 'model.safetensors'),
        )
        (tmp_path / 'backbone_config.json').write_text(json.dumps(tiny_dinov3_config()))

        cfg_new = self._cfg(cfg)
        cfg_new.model.checkpoint = str(tmp_path)
        model = get_model(cfg_new, data_module=data_module, loss_factories=loss_factories)
        for (k1, v1), (k2, v2) in zip(
            source.state_dict().items(), model.state_dict().items(), strict=True,
        ):
            assert k1 == k2
            assert torch.equal(v1, v2)
