"""Frozen teacher model for anchored fine-tuning (``model.anchor``).

Anchored fine-tuning keeps the keypoints a dataset does not label close to the model it started
from. That needs the starting model's heatmaps on every training image, so a frozen copy of it
travels with the student; :class:`~lightning_pose.losses.losses.AnchorHeatmapLoss` consumes its
output.

:class:`AnchorTeacher` owns everything unusual about that copy:

- it is **not a submodule** of the student, so it is absent from ``state_dict`` / checkpoints,
  ``parameters()`` (optimizer), ``.train()`` / ``.eval()`` propagation and DDP wrapping;
- it is built from a model that already holds loss factories (and, for semi-supervised models,
  a DALI pipeline that cannot be copied), so those are detached while copying;
- it moves itself to the device of its input lazily, because ``student.to(device)`` never
  reaches it.

Not yet checked for multi-GPU (DDP) training or for ONNX / TensorRT export: the teacher sits
outside the module tree, so neither wrapper knows about it.

Usage::

    # models/factory.py, once the model holds the weights the teacher should have
    AnchorTeacher.from_model(model).attach(model)
    teacher = AnchorTeacher.of(model)  # None when the model has no teacher
    heatmaps = teacher(images)
"""

import copy
import logging
from pathlib import Path

import torch
from jaxtyping import Bool, Float
from torch import nn

from lightning_pose.losses.losses import HeatmapLoss

logger = logging.getLogger(__name__)

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []

# name of the (non-module) attribute the teacher is stored under on its student
_ATTR = '_anchor_teacher'

# submodules of a model that the teacher does not need and must not copy
_EXCLUDED_MODULES = ('loss_factory', 'loss_factory_unsup')


class AnchorTeacher:
    """A frozen, always-eval copy of a model that produces heatmaps for a student."""

    def __init__(self, module: nn.Module) -> None:
        """Wrap a model as a frozen teacher.

        Args:
            module: the model to freeze; used in place (see :meth:`from_model` to copy one).
        """
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)
        self.module = module

    @classmethod
    def from_model(cls, model: nn.Module) -> 'AnchorTeacher':
        """Copy a model into a frozen teacher.

        Call this once the model holds the weights the teacher should have (e.g. LoRA adapters
        are zero at that point, so the copy computes exactly the base model).

        Args:
            model: the model to copy. It is left unchanged.

        Returns:
            the teacher, not yet attached to any student.
        """
        # the loss factories hold the data module (and, for semi-supervised models, a DALI
        # pipeline that cannot be copied); the teacher only needs weights, so detach them
        detached = {name: model._modules.pop(name) for name in _EXCLUDED_MODULES
                    if name in model._modules}
        try:
            module = copy.deepcopy(model)
        finally:
            model._modules.update(detached)
        return cls(module)

    def attach(self, student: nn.Module) -> None:
        """Make this the teacher of ``student`` without registering it as a submodule.

        Args:
            student: the model being trained.
        """
        object.__setattr__(student, _ATTR, self)

    @staticmethod
    def of(student: nn.Module) -> 'AnchorTeacher | None':
        """Return the teacher attached to ``student``, or None.

        Args:
            student: the model being trained.
        """
        return student.__dict__.get(_ATTR)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Compute the teacher's heatmaps.

        Args:
            images: the batch's input images.

        Returns:
            heatmaps with the student's shape, without gradient.
        """
        # always eval: the teacher is not a submodule, so student.train() never reaches it
        self.module.eval()
        if next(self.module.parameters()).device != images.device:
            self.module.to(images.device)
        with torch.no_grad():
            return self.module(images)


class Teacher:
    """A trained model that supplies heatmap targets to a student during training.

    Unlike :class:`AnchorTeacher` it is built on its own, from a trained model directory, so the
    student and teacher may differ in backbone (and, later, in the set of keypoint channels).
    It is held by the :class:`~lightning_pose.callbacks.TeacherTargets` callback, never by the
    student, so it is absent from the student's ``state_dict``, optimizer and DDP wrapper.
    """

    def __init__(self, module: nn.Module, keypoint_names: list[str]) -> None:
        """Wrap a model as a frozen teacher.

        Args:
            module: the trained model; used in place.
            keypoint_names: the model's output channels, in order.
        """
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)
        self.module = module
        self.keypoint_names = list(keypoint_names)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> 'Teacher':
        """Load a trained model directory (``config.yaml`` plus weights) as a teacher.

        Args:
            model_dir: output directory of a trained model.

        Returns:
            the teacher, on the cpu.

        Raises:
            FileNotFoundError: if the directory holds no weights.
        """
        from lightning_pose.api import Model  # lazy: api imports the models package

        model = Model.from_dir(model_dir)
        model._load()
        assert model.model is not None
        return cls(model.model, list(model.cfg.data.keypoint_names))

    def channel_map(
        self,
        student_names: list[str],
        keypoint_names: list[str] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Match the student's output channels to the teacher's, by keypoint name.

        Args:
            student_names: the student's keypoint names, in channel order.
            keypoint_names: restrict the match to these keypoints; ``None`` uses every keypoint
                the two models share.

        Returns:
            ``(idx_student, idx_teacher)``: parallel lists of channel indices of each shared
            keypoint, in student order.

        Raises:
            ValueError: if ``keypoint_names`` has a name that either model lacks, or if no
                keypoint is shared.
        """
        if keypoint_names is not None:
            missing = [
                n for n in keypoint_names
                if n not in student_names or n not in self.keypoint_names
            ]
            if missing:
                raise ValueError(
                    f'keypoints {missing} are not output channels of both the student and '
                    f'the teacher'
                )
        shared = [
            n for n in student_names
            if n in self.keypoint_names and (keypoint_names is None or n in keypoint_names)
        ]
        if not shared:
            raise ValueError('the student and the teacher have no keypoint in common')
        idx_student = [student_names.index(n) for n in shared]
        idx_teacher = [self.keypoint_names.index(n) for n in shared]
        return idx_student, idx_teacher

    def to(self, device: torch.device | str) -> 'Teacher':
        """Move the model to a device.

        Args:
            device: target device.

        Returns:
            this teacher.
        """
        self.module.to(device)
        return self

    def __call__(
        self,
        images: torch.Tensor,
    ) -> Float[torch.Tensor, 'batch num_keypoints heatmap_height heatmap_width']:
        """Compute the teacher's heatmaps, without gradient.

        Args:
            images: the batch's input images.

        Returns:
            heatmaps with one channel per teacher keypoint.
        """
        self.module.eval()
        with torch.no_grad():
            return self.module(images)


def mix_targets(
    heatmaps_labels: Float[torch.Tensor, 'batch num_keypoints heatmap_height heatmap_width'],
    heatmaps_teacher: Float[torch.Tensor, 'batch num_teacher heatmap_height heatmap_width'],
    idx_student: list[int],
    idx_teacher: list[int],
    weight: float = 1.0,
    use_labels: bool = True,
    peak_weighted: bool = True,
) -> tuple[
    Float[torch.Tensor, 'batch num_keypoints heatmap_height heatmap_width'],
    Float[torch.Tensor, 'batch num_keypoints'],
]:
    """Choose, per (frame, channel), whether the student is trained on labels or the teacher.

    A channel is taken from the teacher when it is one the teacher knows (``idx_student``) and,
    with ``use_labels``, the frame carries no label for it (an all-zero heatmap). Every other
    entry keeps its label heatmap, and with it the loss' own handling of unlabeled entries.

    Args:
        heatmaps_labels: the batch's label heatmaps; all zeros where a keypoint is unlabeled.
        heatmaps_teacher: the teacher's heatmaps, one channel per teacher keypoint.
        idx_student: student channels the teacher can supply.
        idx_teacher: the teacher channel of each of those, in the same order.
        weight: loss weight of teacher-supplied entries relative to labeled ones.
        use_labels: True keeps labels where present (adaptation); False takes every channel the
            teacher knows from the teacher (distillation).
        peak_weighted: scale each teacher-supplied entry by the peak of its heatmap, normalized
            to mean 1 over those entries, so channels the teacher cannot see (out of view,
            occluded) contribute ~nothing.

    Returns:
        ``(targets, weights)``: the heatmaps the loss should regress to, and a per-entry loss
        weight (one for label entries).
    """
    batch, num_keypoints = heatmaps_labels.shape[:2]
    if heatmaps_teacher.shape[-2:] != heatmaps_labels.shape[-2:]:
        raise ValueError(
            f'teacher heatmaps are {tuple(heatmaps_teacher.shape[-2:])} but the student\'s '
            f'targets are {tuple(heatmaps_labels.shape[-2:])}; the models must use the same '
            f'image size and downsample factor'
        )
    heatmaps_teacher = heatmaps_teacher.detach().to(heatmaps_labels.dtype)

    # teacher heatmaps laid out on the student's channels
    teacher_full = torch.zeros_like(heatmaps_labels)
    teacher_full[:, idx_student] = heatmaps_teacher[:, idx_teacher]

    taken: Bool[torch.Tensor, 'batch num_keypoints'] = torch.zeros(
        batch, num_keypoints, dtype=torch.bool, device=heatmaps_labels.device,
    )
    taken[:, idx_student] = True
    if use_labels:
        taken &= ~HeatmapLoss.valid_mask(heatmaps_labels)

    targets = torch.where(taken[..., None, None], teacher_full, heatmaps_labels)
    weights = torch.ones(batch, num_keypoints, dtype=heatmaps_labels.dtype,
                         device=heatmaps_labels.device)
    if bool(taken.any()):
        if peak_weighted:
            peak = teacher_full.reshape(batch, num_keypoints, -1).amax(dim=-1).clamp(min=0.0)
            weights_teacher = peak / peak[taken].mean().clamp(min=1e-8)
        else:
            weights_teacher = torch.ones_like(weights)
        weights = torch.where(taken, weight * weights_teacher, weights)
    return targets, weights
