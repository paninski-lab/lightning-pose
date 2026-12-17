"""Tests for the frozen anchor teacher."""

import pytest
import torch
from torch import nn

from lightning_pose.losses.losses import AnchorHeatmapLoss, HeatmapMSELoss
from lightning_pose.models.heatmap_tracker import HeatmapTracker
from lightning_pose.models.teacher import AnchorTeacher, Teacher, mix_targets


class _NoCopy:
    """Stands in for state that cannot be deep-copied (e.g. a DALI pipeline)."""

    def __deepcopy__(self, memo):
        raise RuntimeError('must not be copied')


class _Student(nn.Module):
    """Tiny model with a loss-factory child like the real trackers."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(3, 2)
        self.loss_factory = nn.Module()
        self.loss_factory.pipeline = _NoCopy()  # type: ignore[assignment]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TestFromModel:
    """Test the method AnchorTeacher.from_model."""

    def test_from_model_copies_weights_and_freezes(self):
        student = _Student()
        teacher = AnchorTeacher.from_model(student)
        for p_student, p_teacher in zip(
            student.net.parameters(), teacher.module.net.parameters(), strict=True,  # type: ignore
        ):
            assert torch.equal(p_student, p_teacher)
            assert p_student is not p_teacher
            assert not p_teacher.requires_grad
        assert not teacher.module.training

    def test_from_model_leaves_source_unchanged(self):
        student = _Student()
        student.train()
        loss_factory = student.loss_factory
        AnchorTeacher.from_model(student)
        assert student.loss_factory is loss_factory
        assert student.training
        assert all(p.requires_grad for p in student.parameters())

    def test_from_model_does_not_copy_loss_factories(self):
        teacher = AnchorTeacher.from_model(_Student())
        assert not hasattr(teacher.module, 'loss_factory')

    def test_from_model_restores_loss_factories_on_copy_failure(self):
        student = _Student()
        student.extra = _NoCopy()  # type: ignore[assignment]
        loss_factory = student.loss_factory
        with pytest.raises(RuntimeError, match='must not be copied'):
            AnchorTeacher.from_model(student)
        assert student.loss_factory is loss_factory


class TestAttach:
    """Test the methods AnchorTeacher.attach and AnchorTeacher.of."""

    def test_of_without_teacher_is_none(self):
        assert AnchorTeacher.of(_Student()) is None

    def test_attach_is_found_by_of(self):
        student = _Student()
        teacher = AnchorTeacher(_Student())
        teacher.attach(student)
        assert AnchorTeacher.of(student) is teacher

    def test_attach_stays_out_of_the_module_tree(self):
        student = _Student()
        before = list(student.state_dict())
        n_params = len(list(student.parameters()))
        AnchorTeacher(_Student()).attach(student)
        assert list(student.state_dict()) == before
        assert len(list(student.parameters())) == n_params
        assert len(list(student.children())) == 2  # net, loss_factory


class TestCall:
    """Test the method AnchorTeacher.__call__."""

    def test_call_is_gradient_free(self):
        teacher = AnchorTeacher(_Student())
        out = teacher(torch.zeros(4, 3))
        assert out.shape == (4, 2)
        assert not out.requires_grad

    def test_call_forces_eval_mode(self):
        module = _Student()
        teacher = AnchorTeacher(module)
        module.train()
        teacher(torch.zeros(1, 3))
        assert not module.training

    def test_call_stays_in_eval_when_student_trains(self):
        # the real trackers: student.train() must not reach a teacher outside the module tree
        student = HeatmapTracker(num_keypoints=3, backbone='resnet18', pretrained=False)
        teacher_model = HeatmapTracker(num_keypoints=3, backbone='resnet18', pretrained=False)
        teacher_model.train()
        AnchorTeacher(teacher_model).attach(student)
        student.train()
        teacher = AnchorTeacher.of(student)
        assert teacher is not None
        heatmaps = teacher(torch.zeros(1, 3, 64, 64))
        assert heatmaps.shape[:2] == (1, 3)
        assert not teacher_model.training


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

    def test_mix_targets_matches_anchor_loss(self):
        """The mixed targets under HeatmapMSELoss equal the supervised + anchor loss pair."""
        labels, teacher = self._maps()
        pred = torch.rand_like(labels)
        idx = [0, 1, 2, 3]
        targets, weights = mix_targets(labels, teacher, idx, idx)
        loss_new, _ = HeatmapMSELoss()(
            heatmaps_targ=targets, heatmaps_pred=pred, heatmaps_weights=weights,
        )

        n_label = int((labels.flatten(2).abs().sum(-1) > 0).sum())
        n_anchor = labels.shape[0] * labels.shape[1] - n_label
        loss_sup, _ = HeatmapMSELoss()(heatmaps_targ=labels, heatmaps_pred=pred)
        loss_anchor, _ = AnchorHeatmapLoss()(
            heatmaps_pred=pred, heatmaps_targ=labels, heatmaps_teacher=teacher,
        )
        # one mean over all entries equals the two means, each re-weighted by its entry count
        expected = (loss_sup * n_label + loss_anchor * n_anchor) / (n_label + n_anchor)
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
