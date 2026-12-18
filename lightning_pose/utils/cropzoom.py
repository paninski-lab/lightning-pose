"""Tools for cropping labeled frames and videos to bounding-box regions of interest."""

import json
import logging
import multiprocessing
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import tqdm
from moviepy import VideoFileClip
from omegaconf import DictConfig
from PIL import Image

from lightning_pose.data.bboxes import usable_keypoints_to_bboxes
from lightning_pose.data.utils import count_frames
from lightning_pose.io.labels import fix_empty_first_row
from lightning_pose.io.paths import get_context_img_paths
from lightning_pose.io.videos import BBOX_CSV_SUFFIX

logger = logging.getLogger(__name__)

# to ignore imports for sphix-autoapidoc
__all__ = [
    'generate_bbox',
    'smooth_bbox',
    'crop_video',
    'crop_labeled_frames',
    'generate_cropped_csv_file',
]


def _compute_bbox_df(
    pred_df: pd.DataFrame,
    anchor_keypoints: list[str],
    crop_ratio: float | None = None,
    crop_height: int | None = None,
    crop_width: int | None = None,
    confidence_thresh: float = 0.0,
) -> pd.DataFrame:
    """Compute a bounding-box DataFrame from predicted keypoint positions.

    Each row corresponds to one frame and contains the top-left corner (x, y) and size (h, w)
    of a square bounding box. Exactly one of ``crop_ratio`` or the pair
    ``(crop_height, crop_width)`` must be provided.

    When ``crop_ratio`` is used, the box is centered on the per-frame mean of the anchor
    keypoints and sized by scaling the keypoint span by ``crop_ratio``.

    When ``crop_height``/``crop_width`` are used, the box is a fixed size centered on the
    per-frame mean of the anchor keypoints.

    Anchor keypoints with non-finite coordinates or confidence below ``confidence_thresh`` are
    ignored, following the rule of ``litpose predict --detector``
    (:func:`lightning_pose.data.bboxes.usable_keypoints_to_bboxes`). Frames left with too few
    usable anchors get NaN rows; see :func:`_fill_invalid_bboxes`.

    Args:
        pred_df: DataFrame of predictions with a MultiIndex column of ``(scorer, bodypart, coord)``
            or equivalent; must contain x and y coordinate columns, and likelihood columns if
            ``confidence_thresh`` is positive.
        anchor_keypoints: list of keypoint names used to determine the bounding box center and
            size; pass an empty list to use all keypoints.
        crop_ratio: scale factor applied to the keypoint span to determine bbox size.
        crop_height: fixed bbox height in pixels; must be provided together with ``crop_width``.
        crop_width: fixed bbox width in pixels; must be provided together with ``crop_height``.
        confidence_thresh: anchor keypoints with likelihood below this value are ignored.

    Returns:
        DataFrame with columns ``["x", "y", "h", "w"]`` and the same index as ``pred_df``; rows
        of frames with too few usable anchors are NaN.

    Raises:
        ValueError: if both ``crop_ratio`` and ``crop_height``/``crop_width`` are provided, or
            if neither is provided, or if ``confidence_thresh`` is positive and ``pred_df`` has
            no likelihood columns.
    """
    bodyparts = pred_df.columns.get_level_values('bodyparts')
    coords = pred_df.columns.get_level_values('coords')
    in_anchors = np.ones(len(bodyparts), dtype=bool)
    if len(anchor_keypoints) > 0:
        # validate anchor keypoints.
        invalid_keypoints = set(anchor_keypoints) - set(bodyparts)
        assert (
            not invalid_keypoints
        ), f'Anchor keypoints not found in DataFrame: {invalid_keypoints}'
        in_anchors = np.asarray(bodyparts.isin(anchor_keypoints))

    # shape: (frames, keypoints, x|y)
    keypoints_per_frame = (
        pred_df.loc[:, in_anchors & np.asarray(coords.isin(['x', 'y']))]
        .to_numpy(dtype=np.float64)
        .reshape(pred_df.shape[0], -1, 2)
    )

    # shape: (frames, keypoints); likelihood is only needed when a threshold is applied
    if confidence_thresh > 0:
        is_likelihood = in_anchors & np.asarray(coords == 'likelihood')
        if not is_likelihood.any():
            raise ValueError('confidence_thresh requires likelihood columns in the predictions.')
        confidence = pred_df.loc[:, is_likelihood].to_numpy(dtype=np.float64)
    else:
        confidence = np.ones(keypoints_per_frame.shape[:2])

    bboxes, is_valid = usable_keypoints_to_bboxes(
        torch.from_numpy(keypoints_per_frame),
        torch.from_numpy(confidence),
        crop_ratio=crop_ratio,
        crop_height=crop_height,
        crop_width=crop_width,
        confidence_thresh=confidence_thresh,
    )
    bbox_df = pd.DataFrame(
        bboxes.numpy(), index=pd.Index(pred_df.index), columns=pd.Index(['x', 'y', 'h', 'w']),
    )
    if not bool(is_valid.all()):
        bbox_df = bbox_df.astype(float)
        bbox_df.loc[~is_valid.numpy()] = np.nan
    return bbox_df


def _video_frame_size(video_file: Path) -> tuple[int, int]:
    """Return the (height, width) of the frames of a video file."""
    cap = cv2.VideoCapture(str(video_file))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    if height <= 0 or width <= 0:
        raise ValueError(f'could not read the frame size of {video_file}')
    return height, width


def _fill_invalid_bboxes(
    bbox_df: pd.DataFrame,
    video_file: Path | None = None,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Replace the NaN rows of ``bbox_df`` (frames with too few usable anchors) with fallbacks.

    Exactly one of ``video_file`` and ``data_dir`` says what the frames are:

    - video frames are consecutive, so an invalid frame reuses the previous frame's box, as
      ``litpose predict --detector`` does; invalid frames before the first valid one get the
      full-frame box.
    - labeled frames are not consecutive, so an invalid frame gets the full-frame box, read from
      the size of its image.

    Args:
        bbox_df: output of :func:`_compute_bbox_df`.
        video_file: the video the frames come from.
        data_dir: root directory that the index of ``bbox_df`` (image paths) is relative to.

    Returns:
        DataFrame with the same layout as ``bbox_df``, with integer dtype and no NaN.

    Raises:
        ValueError: if there are invalid frames and the matching argument is missing.
    """
    is_invalid = bbox_df['x'].isna().to_numpy()
    if not is_invalid.any():
        return bbox_df.astype(np.int64)
    num_invalid = int(is_invalid.sum())

    if video_file is not None:
        height, width = _video_frame_size(video_file)
        bbox_df = bbox_df.ffill()
        bbox_df.loc[bbox_df['x'].isna()] = [0, 0, height, width]
        logger.warning(
            f"{num_invalid}/{len(bbox_df)} frames have too few usable anchor keypoints; "
            f"using the previous frame's box (full frame if there is none)"
        )
    elif data_dir is not None:
        idx_invalid = list(bbox_df.index[is_invalid])
        for idx in idx_invalid:
            with Image.open(data_dir / str(idx)) as img:
                width, height = img.size
            bbox_df.loc[idx] = [0, 0, height, width]
        # full-frame boxes can be far larger than typical crops, so name the affected images
        paths_str = '\n'.join(f'  {idx}' for idx in idx_invalid)
        logger.warning(
            f'{num_invalid}/{len(bbox_df)} labeled frames have too few usable anchor keypoints; '
            f'using the full frame, which may be much larger than typical crops. Check or '
            f'drop these frames:\n{paths_str}'
        )
    else:
        raise ValueError(
            f'{num_invalid} frames have too few usable anchor keypoints; pass video_file or '
            f'data_dir so a fallback box can be chosen.'
        )
    return bbox_df.astype(np.int64)


def _crop_image(img_path: Path, bbox: tuple[int, int, int, int], cropped_img_path: Path) -> None:
    """
    Crops an image to the specified bounding box and saves the cropped image.

    Args:
        img_path (Path): The path to the input image file.
        bbox (tuple[int, int, int, int]): A tuple specifying the bounding box
            (left, upper, right, lower) for cropping the image.
        cropped_img_path (Path): The path where the cropped image will be saved. The
            parent directories will be created if they do not exist.

    Returns:
        None
    """
    img = Image.open(img_path)
    img = img.crop(bbox)
    cropped_img_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(cropped_img_path)


def _star_crop_image(args: tuple) -> None:
    """Unpack a tuple of arguments and call ``_crop_image``.

    This wrapper is used with multiprocessing ``Pool.map`` which requires a single-argument
    callable.

    Args:
        args: tuple of ``(img_path, bbox, cropped_img_path)`` forwarded to ``_crop_image``.
    """
    return _crop_image(*args)


def _crop_images(bbox_df: pd.DataFrame, root_directory: Path, output_directory: Path) -> None:
    """
    Crops a directory of images based on bounding box data provided in a DataFrame and stores
    the cropped images in a specified output directory. Also looks for and crops context frames
    in the directory.

    Args:
        bbox_df (pd.DataFrame): DataFrame containing bounding box information for cropping. The
            DataFrame is expected to have an index representing image paths, and include columns
            `x`, `y`, `w`, and `h` representing bounding box coordinates and dimensions.
        root_directory (Path): Path to the directory containing the original images to be
            processed.
        output_directory (Path): Path to the directory where cropped images will be saved.

    Raises:
        ValueError: Raised if invalid data is encountered in the bounding box DataFrame or if paths
            are improperly specified.

    Note:
        - Multiprocessing is utilized for scaling the cropping operations across multiple
            CPU cores.
        - User must ensure the validity and compatibility of paths and bounding box data prior
            to execution.
    """

    _file_cache: dict[Path, bool] = {}

    def _file_exists(path: Path) -> bool:
        """Return True if ``root_directory / path`` exists, with results cached."""
        # cache path.exists() as an easy way to speed up.
        # TODO: This is still slow. Get all files in the dir and check if file is in the list.
        if path in _file_cache:
            return _file_cache[path]
        exists = (root_directory / path).exists()
        _file_cache[path] = exists
        return exists

    # img_path -> (abs_img_path, bbox, output_img_path)
    crop_calls: dict[Path, tuple[Path, tuple[int, int, int, int], Path]] = {}

    for center_img_path, row in tqdm.tqdm(
        bbox_df.iterrows(), total=len(bbox_df), desc='Building crop tasks'
    ):
        # TODO Add unit tests for this logic.
        center_img_path = Path(str(center_img_path))
        for img_path in get_context_img_paths(center_img_path):
            # if context frame:
            if img_path != center_img_path:
                # there is no context frame. Continue.
                if not _file_exists(root_directory / img_path):
                    continue
                # the context frame is already in bbox_df as a center frame. Continue.
                if str(img_path) in bbox_df.index:
                    continue
                # there is already a crop task for the context frame. Continue.
                if img_path in crop_calls:
                    continue
            abs_img_path = root_directory / img_path
            bbox = (row.x, row.y, row.x + row.w, row.y + row.h)
            cropped_img_path = output_directory / img_path

            crop_calls[img_path] = (abs_img_path, bbox, cropped_img_path)

    with multiprocessing.Pool() as pool:
        for _ in tqdm.tqdm(
            pool.imap(_star_crop_image, crop_calls.values()),
            total=len(crop_calls),
            desc='Cropping images',
        ):
            pass


def _crop_video_moviepy(video_file: Path, bbox_df: pd.DataFrame, output_file: Path) -> None:
    """
    Crops a video using bounding box dimensions specified in a DataFrame and saves the
    output to a given file path.

    Parameters:
        video_file (Path): Input path to the video file to be processed.
        bbox_df (pd.DataFrame): DataFrame containing bounding box information for frames.
            It must include the columns `x`, `y`, `w`, and `h` representing the top-left
            corner coordinates, width, and height of the bounding box, respectively.
            The DataFrame must be *dense*: row ``i`` must correspond to video frame ``i``
            with no gaps. Passing a sparse CSV (e.g. one that skips untracked frames)
            will silently misalign every row after the first gap.
        output_file (Path): Path to save the cropped output video file.

    Raises:
        FileNotFoundError: If the input video file does not exist.
        KeyError: If the DataFrame does not contain required bounding box columns (`x`,
            `y`, `w`, and `h`).
        ValueError: If the input video file cannot be read, if the bounding box
            dimensions result in invalid operations, or if the number of bbox rows does
            not match the number of video frames.
    """
    # count frames as the prediction readers do, not from moviepy's duration: that is rounded to
    # 0.01s, so at high frame rates it can be off by a frame or more in either direction
    n_frames = count_frames(video_file)
    if len(bbox_df) != n_frames:
        raise ValueError(
            f'{video_file.name}: bbox CSV has {len(bbox_df)} rows but video has {n_frames} '
            f'frames. The video bbox CSV must be dense: exactly one row per frame with no '
            f'gaps. If your tracking has missing frames, carry the last known bbox forward '
            f'to fill the gap.'
        )

    clip = VideoFileClip(str(video_file))
    # moviepy writes int(duration * fps) frames; the extra half frame keeps floating-point error
    # from truncating this to n_frames - 1
    clip = clip.with_duration((n_frames + 0.5) / clip.fps)

    # convert to nearest even integer; np.nanmedian on the raw array because pandas 3 types
    # series.median() as Series | Any, which pyright rejects as a size
    h = round(float(np.nanmedian(bbox_df['h'].to_numpy())) / 2) * 2
    w = round(float(np.nanmedian(bbox_df['w'].to_numpy())) / 2) * 2

    def crop_frame(get_frame: Any, t: float) -> np.ndarray:
        """Crop a single video frame at time ``t`` to the bounding box for that frame."""
        frame = get_frame(t)

        # t is frame_index / fps, so round: truncating can land on the previous frame
        frame_index = round(t * clip.fps)
        if frame_index >= len(bbox_df):
            logger.debug(f'crop_frame: skipped frame {frame_index}')
            return np.zeros((h, w, frame.shape[2]), dtype=np.uint8)

        b = bbox_df.iloc[frame_index]
        x1, x2 = b.x, b.x + b.w
        y1, y2 = b.y, b.y + b.h
        cropped_frame = np.zeros((b.h, b.w, frame.shape[2]), dtype=np.uint8)

        # calculate valid crop boundaries within the original frame
        x1_valid = max(0, x1)
        x2_valid = min(clip.w - 1, x2)
        y1_valid = max(0, y1)
        y2_valid = min(clip.h - 1, y2)

        # calculate corresponding coordinates in the cropped frame
        crop_x1 = abs(min(0, x1))  # offset in the cropped frame if x1 is negative
        crop_x2 = crop_x1 + (x2_valid - x1_valid)
        crop_y1 = abs(min(0, y1))  # offset in the cropped frame if y1 is negative
        crop_y2 = crop_y1 + (y2_valid - y1_valid)

        # copy the valid region to the cropped frame
        cropped_frame[crop_y1:crop_y2, crop_x1:crop_x2] = frame[
            y1_valid:y2_valid, x1_valid:x2_valid
        ]

        return cv2.resize(cropped_frame, (w, h))

    cropped_clip = clip.transform(crop_frame, apply_to='mask')

    cropped_clip.write_videofile(str(output_file), codec='libx264')


def generate_bbox(
    input_preds_file: Path,
    detector_cfg: DictConfig,
    output_bbox_file: Path,
    confidence_thresh: float = 0.0,
    video_file: Path | None = None,
    data_dir: Path | None = None,
) -> None:
    """Compute bounding boxes from model predictions and save to a CSV file.

    Anchor keypoints with non-finite coordinates or likelihood below ``confidence_thresh`` are
    ignored. Frames left with too few usable anchors (see
    :func:`lightning_pose.data.bboxes.usable_keypoints_to_bboxes`) get a fallback box, which
    depends on the kind of input: the previous frame's box for a video (``video_file``), the
    full frame for labeled frames (``data_dir``). One of the two is only needed if such frames
    occur.

    Args:
        input_preds_file: path to the predictions CSV produced by ``litpose predict``.
        detector_cfg: OmegaConf config containing ``anchor_keypoints`` and either
            ``crop_ratio`` or ``crop_height``/``crop_width``.
        output_bbox_file: path where the bbox CSV will be written.
        confidence_thresh: anchor keypoints with likelihood below this value are ignored; the
            default of 0 uses every finite anchor.
        video_file: the video that the predictions are for, if they are for a video.
        data_dir: root directory of the labeled frames, if the predictions are for labeled
            frames.
    """
    # use predictions rather than CollectedData.csv because collected data can have NaNs
    pred_df = pd.read_csv(input_preds_file, header=[0, 1, 2], index_col=0)
    pred_df = fix_empty_first_row(pred_df)
    bbox_df = _compute_bbox_df(
        pred_df,
        list(detector_cfg.anchor_keypoints),
        crop_ratio=detector_cfg.get('crop_ratio'),
        crop_height=detector_cfg.get('crop_height'),
        crop_width=detector_cfg.get('crop_width'),
        confidence_thresh=confidence_thresh,
    )
    bbox_df = _fill_invalid_bboxes(bbox_df, video_file=video_file, data_dir=data_dir)
    output_bbox_file.parent.mkdir(parents=True, exist_ok=True)
    # lineterminator='\n' -- to_csv defaults to os.linesep, which is '\r\n' on Windows;
    # forcing '\n' keeps output byte-identical across platforms.
    bbox_df.to_csv(output_bbox_file, lineterminator='\n')


def smooth_bbox(
    input_bbox_dir: Path,
    output_dir: Path,
    method: str = 'median',
    window: int = 5,
) -> None:
    """Smooth bbox CSV files in a directory and save the results to a new directory.

    Reads every ``*_bbox.csv`` file in ``input_bbox_dir``, applies a rolling smoothing
    operation over the ``x``, ``y``, ``h``, ``w`` columns, and writes the smoothed files
    to ``output_dir`` alongside a ``metadata.json`` that records the smoothing parameters.

    Args:
        input_bbox_dir: directory containing raw ``*_bbox.csv`` files.
        output_dir: directory where smoothed files and ``metadata.json`` will be written.
        method: smoothing method; currently only ``'median'`` is supported.
        window: window size (number of frames) for the rolling operation.

    Raises:
        ValueError: if ``method`` is not supported or no ``*_bbox.csv`` files are found.
    """
    supported_methods = ('median',)
    if method not in supported_methods:
        raise ValueError(
            f'unsupported method {method!r}; choose one of {supported_methods}.'
        )

    bbox_files = sorted(input_bbox_dir.glob(f'*{BBOX_CSV_SUFFIX}'))
    if not bbox_files:
        raise ValueError(f'no *{BBOX_CSV_SUFFIX} files found in {input_bbox_dir}.')

    output_dir.mkdir(parents=True, exist_ok=True)

    for bbox_file in bbox_files:
        bbox_df = pd.read_csv(bbox_file, index_col=0)
        if method == 'median':
            smoothed = bbox_df.rolling(window=window, center=True, min_periods=1).median()
        smoothed = smoothed.round(0).astype(int)
        smoothed.to_csv(output_dir / bbox_file.name, lineterminator='\n')
        logger.info(f'smoothed {bbox_file.name} → {output_dir / bbox_file.name}')

    metadata = {
        'method': method,
        'window': window,
        'source': str(input_bbox_dir.resolve()),
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    logger.info(f'wrote metadata to {output_dir / "metadata.json"}')


def crop_video(
    input_video_file: Path,
    input_bbox_file: Path,
    output_file: Path,
) -> None:
    """Crop a video to per-frame bounding-box regions and save the result.

    Args:
        input_video_file: path to the input video.
        input_bbox_file: path to a bbox CSV produced by :func:`generate_bbox` or
            :func:`smooth_bbox`.
        output_file: path where the cropped video will be written.
    """
    bbox_df = pd.read_csv(input_bbox_file, index_col=0)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    _crop_video_moviepy(input_video_file, bbox_df, output_file)


def crop_labeled_frames(
    input_data_dir: Path,
    input_csv_file: Path,
    input_bbox_file: Path,
    output_data_dir: Path,
    output_csv_file: Path,
) -> None:
    """Crop labeled frames to bounding-box regions and generate a remapped labels CSV.

    Args:
        input_data_dir: root directory containing the original images.
        input_csv_file: path to the original labels CSV (e.g. ``CollectedData.csv``).
        input_bbox_file: path to a bbox CSV produced by :func:`generate_bbox` or
            :func:`smooth_bbox`.
        output_data_dir: directory where cropped images will be saved.
        output_csv_file: path where the remapped labels CSV will be written.
    """
    bbox_df = pd.read_csv(input_bbox_file, index_col=0)
    output_data_dir.mkdir(parents=True, exist_ok=True)
    _crop_images(bbox_df, input_data_dir, output_data_dir)
    generate_cropped_csv_file(
        input_csv_file=input_csv_file,
        input_bbox_file=input_bbox_file,
        output_csv_file=output_csv_file,
    )


def generate_cropped_csv_file(
    input_csv_file: str | Path,
    input_bbox_file: str | Path,
    output_csv_file: str | Path,
    mode: str = 'subtract',
) -> None:
    """
    Adjusts coordinates in the input CSV file either by adding or subtracting
    corresponding values from a bounding box CSV file. The resulting data is saved
    to a new output CSV file.

    Parameters:
        input_csv_file (str | Path): Path to the input CSV file containing coordinate data.
        input_bbox_file (str | Path): Path to the CSV file containing bounding box data.
        output_csv_file (str | Path): Path where the output CSV file will be saved.
        mode (str): Specifies the operation to apply to the coordinates. Must be
            "add" or "subtract". Defaults to "subtract".

    Raises:
        ValueError: If the provided mode is not "add" or "subtract".
    """
    if mode not in ('add', 'subtract'):
        raise ValueError(f'{mode} is not a valid mode')
    # read csv file from pose_model.cfg.data.csv_file
    # TODO: reuse header_rows logic from datasets.py
    csv_data = pd.read_csv(input_csv_file, header=[0, 1, 2], index_col=0)
    csv_data = fix_empty_first_row(csv_data)

    bbox_data = pd.read_csv(input_bbox_file, index_col=0)

    for col in csv_data.columns:
        if col[-1] in ('x', 'y'):
            if mode == 'subtract':
                csv_data[col] = csv_data[col] - bbox_data[col[-1]]
            else:
                csv_data[col] = csv_data[col] + bbox_data[col[-1]]

    output_csv_file = Path(output_csv_file)
    output_csv_file.parent.mkdir(parents=True, exist_ok=True)
    csv_data.to_csv(output_csv_file, lineterminator='\n')
