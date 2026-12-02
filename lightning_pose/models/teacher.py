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

import torch
from torch import nn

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
