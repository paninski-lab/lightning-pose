"""Tests for the teacher and its target mixing."""

import pytest
import torch
from torch import nn

from lightning_pose.losses.losses import HeatmapMSELoss
from lightning_pose.models.teacher import Teacher, mix_targets


class TestChannelMap:
    """Test the method Teacher.channel_map."""

    @staticmethod
    def _teacher(names: list[str]) -> Teacher:
        return Teacher(nn.Linear(1, 1), names)

    def test_channel_map_matches_by_name(self):
        teacher = self._teacher(['a', 'b', 'c'])
        assert teacher.channel_map(['c', 'a']) == ([0, 1], [2, 0])

    def test_channel_map_student_superset_skips_new_keypoints(self):
        teacher = self._teacher(['a', 'b'])
        assert teacher.channel_map(['a', 'new', 'b']) == ([0, 2], [0, 1])

    def test_channel_map_restricts_to_keypoints(self):
        teacher = self._teacher(['a', 'b', 'c'])
        assert teacher.channel_map(['a', 'b', 'c'], keypoint_names=['b']) == ([1], [1])

    def test_channel_map_unknown_keypoint_raises(self):
        teacher = self._teacher(['a', 'b'])
        with pytest.raises(ValueError, match='not output channels of both'):
            teacher.channel_map(['a', 'b'], keypoint_names=['z'])

    def test_channel_map_no_overlap_raises(self):
        teacher = self._teacher(['a'])
        with pytest.raises(ValueError, match='no keypoint in common'):
            teacher.channel_map(['x'])


class TestTeacherCall:
    """Test the method Teacher.__call__."""

    def test_call_is_frozen_and_without_gradient(self):
        teacher = Teacher(nn.Linear(3, 2).train(), ['a', 'b'])
        out = teacher(torch.rand(4, 3))
        assert not out.requires_grad
        assert not teacher.module.training
        assert all(not p.requires_grad for p in teacher.module.parameters())


class TestMixTargets:
    """Test the function mix_targets."""

    @staticmethod
    def _maps(b: int = 3, k: int = 4, h: int = 5, w: int = 5) -> tuple:
        torch.manual_seed(0)
        labels = torch.rand(b, k, h, w)
        labels[:, 0] = 0.0  # channel 0 unlabeled in every frame
        labels[1, 2] = 0.0  # channel 2 unlabeled in frame 1
        teacher = torch.rand(b, k, h, w)
        return labels, teacher

    def test_mix_targets_adaptation_fills_unlabeled_channels(self):
        labels, teacher = self._maps()
        targets, weights = mix_targets(labels, teacher, [0, 1, 2, 3], [0, 1, 2, 3])
        assert torch.equal(targets[:, 1], labels[:, 1])
        assert torch.equal(targets[:, 0], teacher[:, 0])
        assert torch.equal(targets[1, 2], teacher[1, 2])
        assert torch.equal(targets[0, 2], labels[0, 2])
        assert torch.all(weights[labels.flatten(2).abs().sum(-1) > 0] == 1.0)

    def test_mix_targets_distillation_takes_every_known_channel(self):
        labels, teacher = self._maps()
        targets, _ = mix_targets(
            labels, teacher, [0, 1, 2, 3], [0, 1, 2, 3], use_labels=False,
        )
        assert torch.equal(targets, teacher)

    def test_mix_targets_leaves_channels_the_teacher_lacks(self):
        labels, teacher = self._maps()
        targets, weights = mix_targets(labels, teacher[:, :2], [0, 1], [0, 1])
        # channel 3 is not the teacher's: labels (and the zeros of unlabeled entries) stay
        assert torch.equal(targets[:, 2:], labels[:, 2:])
        assert torch.all(weights[:, 2:] == 1.0)

    def test_mix_targets_maps_channels_by_index_pairs(self):
        labels, teacher = self._maps()
        labels[:] = 0.0
        targets, _ = mix_targets(labels, teacher, [1, 3], [2, 0], use_labels=False)
        assert torch.equal(targets[:, 1], teacher[:, 2])
        assert torch.equal(targets[:, 3], teacher[:, 0])
        assert torch.all(targets[:, [0, 2]] == 0)

    def test_mix_targets_peak_weights_have_mean_one_times_weight(self):
        labels, teacher = self._maps()
        _, weights = mix_targets(labels, teacher, [0, 1, 2, 3], [0, 1, 2, 3], weight=2.0)
        taken = labels.flatten(2).abs().sum(-1) == 0
        assert weights[taken].mean().item() == pytest.approx(2.0)

    def test_mix_targets_without_peak_weighting_is_flat(self):
        labels, teacher = self._maps()
        _, weights = mix_targets(
            labels, teacher, [0, 1, 2, 3], [0, 1, 2, 3], weight=0.5, peak_weighted=False,
        )
        taken = labels.flatten(2).abs().sum(-1) == 0
        assert torch.all(weights[taken] == 0.5)

    def test_mix_targets_shape_mismatch_raises(self):
        labels, _ = self._maps()
        with pytest.raises(ValueError, match='same image size'):
            mix_targets(labels, torch.rand(3, 4, 7, 7), [0], [0])

    def test_mix_targets_matches_separate_label_and_teacher_losses(self):
        """One weighted loss over the mixed targets equals the label and teacher terms.

        The label term is the plain MSE over labeled entries; the teacher term is the MSE to
        the teacher over unlabeled entries, each scaled by its peak (mean 1 over them).
        """
        labels, teacher = self._maps()
        pred = torch.rand_like(labels)
        idx = [0, 1, 2, 3]
        targets, weights = mix_targets(labels, teacher, idx, idx)
        loss_new, _ = HeatmapMSELoss()(
            heatmaps_targ=targets, heatmaps_pred=pred, heatmaps_weights=weights,
        )

        h, w = labels.shape[-2:]
        per_entry_label = ((pred - labels) ** 2).mean(dim=(2, 3)) * h * w
        per_entry_teacher = ((pred - teacher) ** 2).mean(dim=(2, 3)) * h * w
        labeled = labels.flatten(2).abs().sum(-1) > 0
        peak = teacher.flatten(2).amax(-1)
        peak_weight = peak / peak[~labeled].mean()
        total = per_entry_label[labeled].sum() + (per_entry_teacher * peak_weight)[~labeled].sum()
        expected = total / labeled.numel()
        assert loss_new.item() == pytest.approx(expected.item(), rel=1e-5)


class TestTeacherFromDir:
    """Test the method Teacher.from_dir."""

    def test_from_dir_loads_a_model_directory(self, cfg, base_dataset, tmp_path):
        import copy

        import pytorch_lightning as pl
        from omegaconf import OmegaConf

        from lightning_pose.data import get_data_module
        from lightning_pose.losses import get_loss_factories
        from lightning_pose.models import checkpoint, get_model

        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'heatmap'
        cfg_tmp.model.backbone = 'resnet18'
        cfg_tmp.model.backbone_pretrained = False
        data_module = get_data_module(cfg_tmp, dataset=base_dataset, video_dir=None)
        loss_factories = get_loss_factories(cfg_tmp, data_module=data_module)
        model = get_model(cfg_tmp, data_module=data_module, loss_factories=loss_factories)
        ckpt_path = tmp_path / 'model.ckpt'
        torch.save(
            {
                'state_dict': model.state_dict(),
                'hyper_parameters': dict(model.hparams),
                'pytorch-lightning_version': pl.__version__,
            },
            ckpt_path,
        )
        OmegaConf.save(cfg_tmp, tmp_path / 'config.yaml')
        model_dir = checkpoint.export_safetensors(
            ckpt_path, tmp_path / 'config.yaml', tmp_path / 'teacher',
        )

        teacher = Teacher.from_dir(model_dir)

        assert teacher.keypoint_names == list(cfg_tmp.data.keypoint_names)
        assert all(not p.requires_grad for p in teacher.module.parameters())
        x = torch.randn(1, 3, 128, 128)
        model.eval()
        with torch.no_grad():
            assert torch.allclose(teacher(x), model(x))
