"""Pre-trained models published on the Hugging Face Hub.

Each model is a repository under :data:`HF_ORG`, named after the model, with the files written
by :func:`lightning_pose.models.checkpoint.export_safetensors`. A model is referred to by its
canonical name (``mightymouse-v14-base``), which never changes meaning, or by an alias
(``mightymouse``), which names the current recommendation and is repointed when a better model
is published. Aliases are part of the installed Lightning Pose version, so a given version
always resolves an alias to the same model.

To publish a model, export it, upload the directory as ``HF_ORG/<canonical name>``, and add the
name to :data:`MODELS` (and an alias to :data:`ALIASES` if it should become the default).
"""

from __future__ import annotations

import logging
from pathlib import Path

from lightning_pose.models import checkpoint

logger = logging.getLogger(__name__)

__all__ = [
    'ALIASES',
    'HF_ORG',
    'MODELS',
    'canonical_name',
    'download',
    'known_names',
    'output_dir_for',
]

HF_ORG = 'paninski-lab'

# canonical names: <model>-<version>-<size>
MODELS: tuple[str, ...] = (
    'mightymouse-v14-base',
    'mightymouse-v14-small',
)

# moving names, each pointing at a canonical name (never at another alias)
ALIASES: dict[str, str] = {
    'mightymouse': 'mightymouse-v14-base',
    'mightymouse-base': 'mightymouse-v14-base',
    'mightymouse-small': 'mightymouse-v14-small',
}

# the files needed to run or fine-tune a model; the repo's README and licenses are not
_FILES = ['config.yaml', checkpoint.SAFETENSORS_NAME, checkpoint.BACKBONE_CONFIG_NAME]


def known_names() -> list[str]:
    """All names a model can be requested by, canonical names and aliases."""
    return sorted(set(MODELS) | set(ALIASES))


def canonical_name(name: str) -> str | None:
    """The canonical name of a model, or None if ``name`` is not a published model or alias."""
    name = ALIASES.get(name, name)
    return name if name in MODELS else None


def output_dir_for(name: str, output_dir: str | Path) -> Path:
    """The directory a published model writes to: ``output_dir/<canonical name>``.

    The canonical name is appended so that outputs record which model made them, even when
    ``name`` is an alias such as ``mightymouse`` that later points at a newer model.

    Args:
        name: canonical name or alias, see :func:`known_names`.
        output_dir: the directory the user asked for.

    Returns:
        ``output_dir`` with the canonical name of the model appended.

    Raises:
        ValueError: if ``name`` is not a published model or alias.
    """
    canonical = canonical_name(name)
    if canonical is None:
        raise ValueError(f'unknown model "{name}"; published models: {known_names()}')
    return Path(output_dir) / canonical


def download(name: str) -> Path:
    """Fetch a published model into the local Hugging Face cache.

    Later calls reuse the cached files, so only the first use needs network access.

    Args:
        name: canonical name or alias, see :func:`known_names`.

    Returns:
        directory holding the model, usable wherever a model directory is.

    Raises:
        ValueError: if ``name`` is not a published model or alias.
    """
    from huggingface_hub import snapshot_download

    canonical = canonical_name(name)
    if canonical is None:
        raise ValueError(f'unknown model "{name}"; published models: {known_names()}')
    if canonical != name:
        logger.info(f'"{name}" is currently "{canonical}"')
    return Path(snapshot_download(f'{HF_ORG}/{canonical}', allow_patterns=_FILES))
