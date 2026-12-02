"""Tests for the frozen anchor teacher."""

import pytest
import torch
from torch import nn

from lightning_pose.models.heatmap_tracker import HeatmapTracker
from lightning_pose.models.teacher import AnchorTeacher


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
