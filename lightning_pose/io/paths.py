"""Path handling: resolving data and label paths, and the names of output files.

Video-specific helpers live in :mod:`lightning_pose.io.videos`.
"""

from __future__ import annotations  # python 3.8 compatibility for sphinx

import logging
import re
from pathlib import Path

from omegaconf import DictConfig

logger = logging.getLogger(__name__)

# filenames of the per-label-CSV outputs, written to ``image_preds/<csv name>/``
PREDICTIONS_CSV_NAME = 'predictions.csv'
BBOX_CSV_NAME = 'bbox.csv'

# to ignore imports for sphinx-autoapidoc
__all__ = [
    'BBOX_CSV_NAME',
    'PREDICTIONS_CSV_NAME',
    'get_context_img_paths',
    'resolve_path',
    'return_absolute_data_paths',
    'return_absolute_path',
]


def return_absolute_path(possibly_relative_path: str, n_dirs_back: int = 3) -> str:
    """Return absolute path from possibly relative path."""
    path = Path(possibly_relative_path)
    if path.is_absolute():
        # absolute path already; do nothing
        abs_path = path
    else:
        # our toy_dataset in relative path
        # pathlib (not manual os.path.sep splitting/joining) -- splitting a Windows path
        # on the separator loses the drive letter's root marker (str.split gives 'C:', not
        # 'C:\\'), and os.path.join then silently drops the separator after it.
        base_dir = Path.cwd().parents[n_dirs_back - 1]
        if base_dir.name == 'multirun':
            # hydra multirun, go one dir back
            base_dir = base_dir.parent
        abs_path = base_dir / possibly_relative_path
    if not abs_path.exists():
        raise OSError(f'{abs_path} is not a valid path')
    return str(abs_path)


def resolve_path(path: str | Path, root_directory: str | Path) -> Path:
    """Resolve a path that is relative to a project root directory, or absolute.

    Candidates are tried in order: ``root_directory / path`` (which is just ``path`` when it is
    absolute), then ``path`` as given (relative to the current working directory).

    Args:
        path: file path, relative to ``root_directory`` or absolute.
        root_directory: directory that relative paths are anchored to.

    Returns:
        path to the first existing candidate.

    Raises:
        FileNotFoundError: if no candidate exists; the message lists the locations searched.
    """
    candidates = [Path(root_directory) / path, Path(path)]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = ', '.join(str(c) for c in dict.fromkeys(candidates))
    raise FileNotFoundError(f'could not find {path}; looked in: {searched}')


def return_absolute_data_paths(
    data_cfg: DictConfig, n_dirs_back: int = 3
) -> tuple[str, str | None]:
    """Generate absolute path for our example toy data.

    @hydra.main decorator switches the cwd when executing the decorated function, e.g.,
    our train(). so we're in some /outputs/YYYY-MM-DD/HH-MM-SS folder.

    Args:
        data_cfg (DictConfig): data config file with paths to data and video folders.
        n_dirs_back (int):

    Returns:
        Tuple[str, str | None]: absolute paths to data and video folders. The video path is
        ``None`` if ``data.video_dir`` is unset; otherwise it is resolved but not validated,
        since it does not need to exist for purely supervised models; use
        :func:`~lightning_pose.io.videos.has_videos` or
        :func:`~lightning_pose.io.videos.require_videos` to check it.

    """
    data_dir = return_absolute_path(data_cfg.data_dir, n_dirs_back=n_dirs_back)
    # video_dir is optional (only semi-supervised models need it)
    video_dir_cfg = data_cfg.get('video_dir')
    video_dir = None
    if video_dir_cfg is not None:
        # an absolute video_dir overrides data_dir; a relative one is anchored to it
        video_dir = str(Path(data_dir) / video_dir_cfg)
    # only the data directory is required here; videos are needed solely for semi-supervised
    # training and are validated on demand by `require_videos`
    assert Path(data_dir).is_dir()
    return data_dir, video_dir


def get_context_img_paths(center_img_path: Path) -> list[Path]:
    """Given the path to a center image frame, return paths of 5 context frames
    (n-2, n-1, n, n+1, n+2).

    Negative indices are floored at 0.
    """
    match = re.search(r'(\d+)', center_img_path.stem)
    assert match is not None, (
        f"No frame index in filename, can't get context frames: {center_img_path.name}"
    )

    center_index_string = match.group()
    center_index = int(center_index_string)

    context_img_paths = []
    for index in range(
        center_index - 2, center_index + 3
    ):  # end at n+3 exclusive, n+2 inclusive.
        # negative indices are floored at 0.
        index = max(index, 0)

        # add leading zeros to match center_index_string length.
        index_string = str(index).zfill(len(center_index_string))

        stem = center_img_path.stem.replace(center_index_string, index_string)
        path = center_img_path.with_stem(stem)

        context_img_paths.append(path)

    return context_img_paths
