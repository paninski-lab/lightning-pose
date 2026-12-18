"""Label-file parsing: keypoint names and labeled-data CSVs."""

from __future__ import annotations  # python 3.8 compatibility for sphinx

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from jaxtyping import Float, Int
from omegaconf import DictConfig, ListConfig

logger = logging.getLogger(__name__)

# to ignore imports for sphinx-autoapidoc
__all__ = [
    'LabeledData',
    'fix_empty_first_row',
    'get_keypoint_names',
    'parse_label_csv',
]


def get_keypoint_names(
    cfg: DictConfig | ListConfig | None = None,
    csv_file: str | Path | None = None,
    header_rows: list | None = [0, 1, 2],
) -> list[str]:
    """Return keypoint names from a label CSV file or from the config.

    Args:
        cfg: hydra config; used as a fallback when ``csv_file`` is not provided or does not exist.
        csv_file: path to a labeled CSV file in DLC format; takes precedence over ``cfg``.
        header_rows: row indices in the CSV that form the MultiIndex header. Defaults to
            ``[0, 1, 2]`` (DLC format with scorer/bodypart/coords rows).

    Returns:
        List of keypoint name strings.
    """
    if csv_file is not None and Path(csv_file).exists():
        if header_rows is None:
            assert cfg is not None
            if 'header_rows' in cfg.data:
                header_rows = list(cfg.data.header_rows)
            else:
                # assume dlc format
                header_rows = [0, 1, 2]
        # We're just reading to parse the column structure, so let's only
        # read a few rows (nrows=...). Unsure if this includes header rows.
        csv_data = pd.read_csv(csv_file, header=header_rows, nrows=5)
        # collect marker names from multiindex header
        if header_rows == [1, 2] or header_rows == [0, 1]:
            # self.keypoint_names = csv_data.columns.levels[0]
            # ^this returns a sorted list for some reason, don't want that
            keypoint_names = [b[0] for b in csv_data.columns if b[1] == 'x']
        elif header_rows == [0, 1, 2]:
            # self.keypoint_names = csv_data.columns.levels[1]
            keypoint_names = [b[1] for b in csv_data.columns if b[2] == 'x']
    else:
        assert cfg is not None, 'cfg must be provided when csv_file is not given'
        keypoint_names = [f'bp_{n}' for n in range(cfg.data.num_targets // 2)]
    return keypoint_names


@dataclass
class LabeledData:
    """Result of parsing a label CSV file.

    Attributes:
        keypoint_names: ordered list of keypoint name strings
        image_names: ordered list of image path strings (relative to the project root)
        keypoints: ``(N, K, 2)`` float tensor of ``(x, y)`` coordinates; NaN where unlabeled
        visibility: ``(N, K)`` int64 tensor of per-keypoint visibility flags (0, 1, or 2),
            or ``None`` when the CSV does not contain a ``visible`` column
    """

    keypoint_names: list[str]
    image_names: list[str]
    keypoints: Float[torch.Tensor, 'num_frames num_keypoints 2']
    visibility: Int[torch.Tensor, 'num_frames num_keypoints'] | None


def parse_label_csv(
    csv_file: str | Path,
    header_rows: list[int] | None = None,
) -> LabeledData:
    """Parse a label CSV file into a :class:`LabeledData` object in a single read.

    Reads the file exactly once and returns keypoint names, image names, coordinates,
    and per-keypoint visibility flags.  When the file contains a ``visible`` column per
    keypoint, visibility flags are returned as an int64 tensor; otherwise ``visibility``
    is ``None``.

    This function is the single entry point for reading label files.  A future
    ``parse_label_json`` function for COCO ``.json`` format should return the same
    :class:`LabeledData` type, allowing callers to remain format-agnostic.

    Args:
        csv_file: path to the label CSV file
        header_rows: row indices that form the MultiIndex header; defaults to ``[0, 1, 2]``

    Returns:
        :class:`LabeledData` containing all label information

    Raises:
        FileNotFoundError: if ``csv_file`` does not exist
        ValueError: if any visibility value is outside ``{0, 1, 2}``, or if any keypoint has
            exactly one of its x, y coordinates missing (NaN)
    """
    if header_rows is None:
        header_rows = [0, 1, 2]
    if not Path(csv_file).exists():
        raise FileNotFoundError(f'could not find csv file at {csv_file}')

    csv_data = pd.read_csv(csv_file, header=header_rows, index_col=0)
    csv_data = fix_empty_first_row(csv_data)

    # extract keypoint names from the MultiIndex header
    if header_rows in ([1, 2], [0, 1]):
        keypoint_names = [b[0] for b in csv_data.columns if b[1] == 'x']
    else:
        keypoint_names = [b[1] for b in csv_data.columns if b[2] == 'x']

    image_names = list(csv_data.index)

    # detect visibility column and split raw data accordingly
    has_vis = (
        header_rows == [0, 1, 2]
        and any(b[2] == 'visible' for b in csv_data.columns)
    )
    if has_vis:
        raw = torch.tensor(csv_data.to_numpy(), dtype=torch.float32)
        raw = raw.reshape(raw.shape[0], -1, 3)
        keypoints = raw[:, :, :2].contiguous()
        vis_float = raw[:, :, 2]
        valid_vals = {0.0, 1.0, 2.0}
        unique_vals = set(vis_float[~torch.isnan(vis_float)].unique().tolist())
        invalid_vals = unique_vals - valid_vals
        if invalid_vals:
            raise ValueError(
                f'visibility column contains invalid values {invalid_vals}; '
                'expected values in {{0, 1, 2}}'
            )
        visibility: Int[torch.Tensor, 'num_frames num_keypoints'] | None = vis_float.long()
    else:
        raw = torch.tensor(csv_data.to_numpy(), dtype=torch.float32)
        keypoints = raw.reshape(raw.shape[0], -1, 2)
        visibility = None

    # a keypoint is either fully labeled or fully missing; exactly one NaN coordinate is
    # a labeling/export error that would otherwise surface as a shape error mid-training
    nan_xy = torch.isnan(keypoints)
    idx_half_nan = nan_xy[:, :, 0] != nan_xy[:, :, 1]
    if idx_half_nan.any():
        examples = []
        for idx_img, idx_kp in idx_half_nan.nonzero()[:5].tolist():
            missing = 'x' if nan_xy[idx_img, idx_kp, 0] else 'y'
            examples.append(
                f'{image_names[idx_img]} / {keypoint_names[idx_kp]} ({missing} is NaN)'
            )
        raise ValueError(
            f'{csv_file} contains {int(idx_half_nan.sum())} keypoint(s) with only one of x, y '
            'missing; both coordinates must be present or both must be NaN. '
            f'First offending entries: {"; ".join(examples)}'
        )

    return LabeledData(
        keypoint_names=keypoint_names,
        image_names=image_names,
        keypoints=keypoints,
        visibility=visibility,
    )


def fix_empty_first_row(df: pd.DataFrame) -> pd.DataFrame:
    """Fixes a problem with `pd.read_csv` where if the first row is all NaN
    it gets dropped.

    Pandas uses the first row after a multiline header for the df.index.name.
    It would look just like a data row where all values are NaN. Pandas has no
    way to distinguish between an index name row, and a NaN data row.

    Pandas gh issue: https://github.com/pandas-dev/pandas/issues/21995

    Our fix detects if there's an index name, and if so it adds a NaN data row
    with index=df.index.name.
    """
    if df.index.name is not None:
        new_row = {col: np.nan for col in df.columns}
        prepend_df = pd.DataFrame(
            new_row,
            index=pd.Index([df.index.name]),
            columns=df.columns,
            dtype='float64',
        )
        # when the file has a single row, pandas leaves ``df`` empty with object columns, which
        # would make the concatenation object-typed; label values are always numeric
        fixed_df = pd.concat([prepend_df, df]).astype('float64')
        assert fixed_df.index.name is None
        return fixed_df

    return df
