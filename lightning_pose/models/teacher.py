"""Teacher models that supply heatmap targets to a student during training.

Adaptation (fine-tune a trained model on a new dataset, keeping the keypoints the new labels do
not cover close to the original model) and distillation (train a smaller model on a larger
one's heatmaps) are the same operation: for each (frame, channel) the student regresses to
either the labels or a teacher's heatmap. Neither the student nor the heatmap loss knows which.

- :class:`Teacher` is a trained model loaded from its directory, independent of the student
  (so the two may differ in backbone), with a by-name map from student to teacher channels.
- :func:`mix_targets` is the rule choosing labels or teacher per (frame, channel).
- :class:`~lightning_pose.callbacks.TeacherTargets` applies it to each training batch, which is
  the only place a teacher is held: it is not part of the student's ``state_dict``, optimizer or
  DDP wrapper, and checkpoints, inference and export never see it.

Configured with ``training.teacher``; see the multi-dataset training guide.
"""

import logging
from pathlib import Path

import torch
from jaxtyping import Bool, Float
from torch import nn

from lightning_pose.losses.losses import HeatmapLoss

logger = logging.getLogger(__name__)

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []


class Teacher:
    """A trained model that supplies heatmap targets to a student during training.

    It is built on its own, from a trained model directory, so the student and teacher may
    differ in backbone and in the set of keypoint channels.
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
