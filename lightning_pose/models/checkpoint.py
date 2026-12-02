"""Finding, reading, writing and loading model weights.

Everything that turns "a path the user gave us" into "weights in a model" lives here, so the
training-time loader (``model.checkpoint`` in :func:`lightning_pose.models.factory.get_model`)
and the inference loader (:func:`lightning_pose.api.model_runtime.load_model_from_checkpoint`)
share one selection rule, one set of legacy-key fixes and one partial-load policy.

Two weight formats are supported:

- ``.ckpt``: a Lightning checkpoint written during training. A pickle that also holds the
  optimizer state and the model's init arguments (``hyper_parameters``).
- ``.safetensors``: tensors only, as used on the Hugging Face Hub. The model is built from the
  ``config.yaml`` next to it, so nothing needs to be unpickled. See :func:`export_safetensors`.

This module deliberately imports no model code, so that model modules can import it.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

__all__ = [
    'BACKBONE_CONFIG_NAME',
    'SAFETENSORS_NAME',
    'resolve',
    'read',
    'is_lora_key',
    'remap_legacy_keys',
    'load_into',
    'read_backbone_config',
    'export_safetensors',
]

# file name of the weights in an exported (Hub) model directory
SAFETENSORS_NAME = 'model.safetensors'
# architecture of the backbone, next to the weights; see read_backbone_config
BACKBONE_CONFIG_NAME = 'backbone_config.json'


def resolve(
    path: str | Path,
    model_name: str | None = None,
    logging_dir_name: str = 'tb_logs/',
) -> Path | None:
    """Find the weights file for a model.

    Args:
        path: one of

            - a weights file (``.ckpt`` or ``.safetensors``), returned as is;
            - an exported model directory holding ``model.safetensors``;
            - a training output directory holding ``.ckpt`` files, searched as
              ``path/logging_dir_name/model_name/version_*/checkpoints/*.ckpt`` when
              ``model_name`` is given, and anywhere below ``path`` otherwise.

        model_name: the ``model.model_name`` the model was trained under; narrows the search
            of a training output directory.
        logging_dir_name: name of the logging folder inside the training output directory.

    Among several ``.ckpt`` files the rule is: the latest ``version_N``; within it the file
    marked ``-best.ckpt`` (the highest step if there are several); with none marked, the
    highest step.

    Returns:
        path to the weights, or None if there are none.

    Raises:
        ValueError: if several checkpoints are found, none is marked best, and their step
            counts cannot be parsed to tell which is latest.
    """
    path = Path(path)
    if path.is_file():
        return path
    if (path / SAFETENSORS_NAME).is_file():
        return path / SAFETENSORS_NAME

    if model_name is not None:
        # model_name is part of the base (not the pattern), so any glob characters in it are
        # matched literally
        search_dir = path / logging_dir_name / model_name
        files = list(search_dir.glob('version_*/checkpoints/*.ckpt'))
    else:
        search_dir = path
        files = list(search_dir.rglob('*.ckpt'))
    if not files:
        return None

    # group by version; the version is read from the path below search_dir, so that a parent
    # directory that happens to be named version_N does not count
    by_version: dict[int, list[Path]] = {}
    for f in files:
        match = re.search(r'version_(\d+)', str(f.relative_to(search_dir)))
        by_version.setdefault(int(match.group(1)) if match else -1, []).append(f)
    latest = by_version[max(by_version)]

    def _step(f: Path) -> int:
        m = re.search(r'step=(\d+)', f.name)
        return int(m.group(1)) if m else -1

    best = [f for f in latest if '-best.ckpt' in f.name]
    if len(best) == 1:
        return best[0]
    if len(best) > 1:
        # e.g. a stale file on a network filesystem
        logger.warning(
            f"Multiple 'best' checkpoint files found: {[str(f) for f in best]}. "
            'Selecting the one with the highest step count.'
        )
        return sorted(best, key=_step)[-1]

    logger.warning("No 'best' checkpoint found, falling back to latest checkpoint.")
    if len(latest) == 1:
        return latest[0]
    with_step = [f for f in latest if _step(f) >= 0]
    if with_step:
        return max(with_step, key=_step)
    raise ValueError(
        'Multiple checkpoint files found but cannot determine which '
        f'to use: {[str(f) for f in latest]}. '
        "None are marked as 'best' and cannot parse step counts to determine latest. "
        'Please manually select the appropriate checkpoint.'
    )


def read(path: str | Path) -> dict[str, Any]:
    """Read a weights file.

    Args:
        path: a ``.ckpt`` or ``.safetensors`` file, e.g. from :func:`resolve`.

    Returns:
        dict with at least the key ``'state_dict'``. A ``.ckpt`` returns everything Lightning
        saved (``hyper_parameters``, optimizer state, ...); a ``.safetensors`` only the weights.
    """
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file

        return {'state_dict': load_file(str(path), device='cpu')}
    try:
        return torch.load(path, map_location='cpu')
    except Exception as e:
        logger.warning(f'failed to load checkpoint with default settings: {e}')
        logger.warning('attempting to load with weights_only=False...')
        return torch.load(path, map_location='cpu', weights_only=False)


def read_backbone_config(weights: str | Path) -> dict[str, Any] | None:
    """The backbone architecture shipped next to a weights file, if any.

    A pre-trained backbone is normally built by downloading it, and some (DINOv3) are gated
    behind an access request. A model that ships its backbone architecture alongside its
    weights can be built without that download: only the weights of the model are needed.

    Args:
        weights: a weights file, e.g. from :func:`resolve`.

    Returns:
        the config saved by :func:`export_safetensors`, or None if there is none.
    """
    path = Path(weights).parent / BACKBONE_CONFIG_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def is_lora_key(key: str) -> bool:
    """Whether a state-dict key is a LoRA adapter tensor (``...lora_A`` / ``...lora_B``)."""
    return key.endswith(('.lora_A', '.lora_B'))


def remap_legacy_keys(state_dict: dict[str, torch.Tensor]) -> bool:
    """Rename keys of old checkpoints to the current layout, in place.

    Currently: ``upsampling_layers.*`` became ``head.upsampling_layers.*`` when the heatmap
    head was split out of the model.

    Returns:
        whether any key was renamed.
    """
    remapped = False
    for key in list(state_dict.keys()):
        if key.startswith('upsampling_layers.'):
            state_dict['head.' + key] = state_dict.pop(key)
            remapped = True
    return remapped


def load_into(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    source: str | Path,
    anchor: bool = False,
    strict: bool = False,
) -> None:
    """Load weights into a model, with the policy for weights that do not fit.

    Args:
        model: the model to load into.
        state_dict: the weights.
        source: where they came from; used in messages only.
        anchor: whether the model is trained with ``model.anchor``. The anchor teacher is a copy
            of the model as loaded, so any weight that is not loaded would silently make it a
            worse teacher: loading must then be complete, or it raises.
        strict: require every model weight to be in ``state_dict`` and vice versa; raise
            otherwise. Use for inference, where a partial load is always a mistake.

    Otherwise (``strict=False``):

    - keys that are absent or unused (e.g. a different head type) are loaded around and
      reported in a warning;
    - on a shape mismatch, which is most often a different keypoint list, the backbone
      weights alone are loaded and the head starts untrained (warning).

    LoRA adapters are new tensors by design, so their absence is not reported.

    Raises:
        RuntimeError: under ``strict``, or under ``anchor`` when weights are missing or do not
            match in shape.
    """
    if strict:
        model.load_state_dict(state_dict, strict=True)
        return

    try:
        result = model.load_state_dict(state_dict, strict=False)
    except RuntimeError as e:
        if anchor:
            raise RuntimeError(
                f'model.anchor requires the full checkpoint {source} to load, but it does not '
                'match this model (e.g. a different number of keypoints); fine-tuning on '
                f'new keypoints is not supported. Mismatch: {e}'
            ) from e
        logger.warning(
            f'checkpoint {source} does not match this model (e.g. a different number of '
            'keypoints); loading the BACKBONE weights only, the head starts untrained. '
            f'Fine-tuning a model on new keypoints is not supported. Mismatch: {e}'
        )
        backbone_only = {k: v for k, v in state_dict.items() if 'backbone' in k}
        model.load_state_dict(backbone_only, strict=False)
        return

    # strict=False only raises on shape mismatches; keys that are absent or renamed are skipped
    # silently, leaving those weights untrained
    missing = [k for k in result.missing_keys if not is_lora_key(k)]
    if missing and anchor:
        raise RuntimeError(
            f'model.anchor requires the full checkpoint {source} to load, but '
            f'{len(missing)} model weights are not in it (e.g. {missing[:3]}); check that '
            'model.backbone and model.head match the checkpoint'
        )
    if missing or result.unexpected_keys:
        logger.warning(
            f'checkpoint {source} only partly matches this model: {len(missing)} model '
            f'weights not in the checkpoint (e.g. {missing[:3]}) stay at their initial '
            f'values; {len(result.unexpected_keys)} checkpoint weights unused '
            f'(e.g. {result.unexpected_keys[:3]})'
        )


def export_safetensors(
    ckpt_path: str | Path,
    config_path: str | Path,
    out_dir: str | Path,
    backbone_config: dict[str, Any] | None = None,
) -> Path:
    """Write the weights of a trained model in the format used on the Hugging Face Hub.

    The result is a directory with ``model.safetensors`` (weights only: the optimizer state and
    init arguments of the ``.ckpt`` are not needed to run or fine-tune the model) and the
    ``config.yaml`` the model was trained with, and ``backbone_config.json`` if a backbone
    config is given. The weights are read back and checked to be identical to the
    checkpoint's.

    Args:
        ckpt_path: the ``.ckpt`` to export, e.g. from :func:`resolve`.
        config_path: the model's ``config.yaml``.
        out_dir: directory to write to; created if needed.
        backbone_config: architecture of the backbone, from
            :func:`lightning_pose.models.backbones.factory.get_backbone_config`. Needed for a
            DINO backbone: it lets the model be loaded without access to the gated pre-trained
            repo (see :func:`read_backbone_config`).

    Returns:
        ``out_dir``.
    """
    from safetensors.torch import load_file, save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.contiguous() for k, v in read(ckpt_path)['state_dict'].items()}
    save_file(state_dict, str(out_dir / SAFETENSORS_NAME), metadata={'format': 'pt'})
    shutil.copy(config_path, out_dir / 'config.yaml')
    if backbone_config is not None:
        (out_dir / BACKBONE_CONFIG_NAME).write_text(json.dumps(backbone_config, indent=2))

    saved = load_file(str(out_dir / SAFETENSORS_NAME))
    if saved.keys() != state_dict.keys() or not all(
        torch.equal(saved[k], state_dict[k]) for k in state_dict
    ):
        raise RuntimeError(f'weights in {out_dir / SAFETENSORS_NAME} differ from {ckpt_path}')
    return out_dir
