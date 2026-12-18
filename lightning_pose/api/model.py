"""High-level Model class for loading trained checkpoints and running inference."""

from __future__ import annotations

import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast, get_args

import cv2
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from lightning_pose.api.model_config import ModelConfig, cfg_for_prediction
from lightning_pose.api.model_runtime import _OnnxPrecision, _RuntimeMixin
from lightning_pose.data import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    get_data_module,
    get_dataset,
    get_imgaug_transform,
)
from lightning_pose.data.bboxes import model_to_frame_batch
from lightning_pose.data.datamodules import BaseDataModule, UnlabeledDataModule
from lightning_pose.data.datatypes import MultiviewPredictionResult, PredictionResult
from lightning_pose.io.images import IMAGE_SUFFIXES, list_image_files
from lightning_pose.io.paths import PREDICTIONS_CSV_NAME
from lightning_pose.io.videos import (
    labeled_video_name,
    match_videos_to_views,
    prediction_csv_name,
)
from lightning_pose.metrics import compute_metrics_single
from lightning_pose.models import ALLOWED_MODELS
from lightning_pose.utils.inference_types import _Precision, _Reader, _Runtime
from lightning_pose.utils.predictions import generate_labeled_video as generate_labeled_video_fn
from lightning_pose.utils.predictions import (
    predict_dataset,
    predict_video,
)

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []

# the subset of PyTorch Lightning's own _PRECISION_INPUT that we actually use.
# narrower than plain str so a value returned from here type-checks directly
# against pl.Trainer(precision=...).
_PLPrecision = Literal['32-true', '16-mixed', 'bf16-mixed']

# internal-only: maps our user-facing precision strings to the strings
# PyTorch Lightning's Trainer(precision=...) actually expects.
_PRECISION_TO_PL: dict[_Precision, _PLPrecision] = {
    'fp32': '32-true',
    'fp16': '16-mixed',
    'bf16': 'bf16-mixed',
}

# maps our precision strings to the torch dtype used for ``torch.autocast`` in
# code paths that don't go through a ``pl.Trainer`` (e.g. ``Model.predict_frame``).
# "fp32" needs no entry -- no autocast.
_PRECISION_TO_AUTOCAST_DTYPE: dict[_Precision, torch.dtype] = {
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
}


class Model(_RuntimeMixin):  # pyright: ignore[reportGeneralTypeIssues]
    """High-level interface for inference with a trained lightning-pose model.

    Load a saved model with `Model.from_dir`, then call prediction methods directly.
    Model weights are loaded lazily on the first prediction call.

    `Model`'s execution-backend methods (`compile()`, `export()`, and the
    eager/ONNX/TensorRT loading logic behind `from_dir(runtime=...)`) live in
    `_RuntimeMixin` (`lightning_pose/api/model_runtime.py`) and are mixed in here;
    this module owns construction and the `predict_*` methods.

    Attributes:
        model_dir: absolute path to the directory the model is stored in.
        output_dir: absolute path to where predictions and exports are written; the model
            directory unless given otherwise. None for a model loaded with
            `Model.from_pretrained` without an ``output_dir``, which cannot write files.
        config: the model configuration as a `ModelConfig` object.
        model: the underlying PyTorch model; None until the first prediction call.

    Examples:
        >>> from lightning_pose.api import Model
        >>> model = Model.from_dir("outputs/2024-01-01/12-00-00")

        Single-frame inference (no file I/O):
        >>> import numpy as np
        >>> frame = np.zeros((256, 256, 3), dtype=np.uint8)
        >>> result = model.predict_frame(frame)
        >>> result["keypoints"].shape   # (num_keypoints, 2)
        >>> result["confidence"].shape  # (num_keypoints,)

        Predict on a video file:
        >>> pred_result = model.predict_on_video_file("path/to/video.mp4")
        >>> pred_result.predictions     # pd.DataFrame with MultiIndex columns
        >>> pred_result.metrics         # ComputeMetricsSingleResult or None

        Predict on a labeled CSV (also computes pixel error):
        >>> pred_result = model.predict_on_label_csv("path/to/CollectedData.csv")
    """

    model_dir: Path
    """Directory the model is stored in."""

    output_dir: Path | None
    """Directory predictions and exports are written to. None if there is none, in which case
    anything that writes a file raises (see ``from_pretrained``)."""

    config: ModelConfig
    """The model configuration stored as a `ModelConfig` object.
    `ModelConfig` wraps the `omegaconf.DictConfig` and provides util functions
    over it.
    """

    model: ALLOWED_MODELS | None = None

    precision: _Precision = 'fp32'
    """Precision used for inference: ``"fp32"``, ``"fp16"``, or ``"bf16"``
    (same strings as the ``litpose predict --precision`` CLI flag). Does not
    affect the checkpoint on disk."""

    _compiled: bool = False
    """Whether ``compile()`` has been called. Guards against double-wrapping
    ``forward`` on repeat calls."""

    _runtime: _Runtime = 'eager'
    """Which inference runtime backs ``forward``: ``"eager"`` (the loaded
    PyTorch checkpoint) or ``"onnx"`` (an ONNX Runtime session). Set by
    ``from_dir(runtime=...)``; not user-assignable after construction."""

    # just a constant we can use as a default value for kwargs,
    # to differentiate between user omitting a kwarg, vs explicitly passing None.
    UNSPECIFIED = 'unspecified'

    @staticmethod
    def from_dir(
        model_dir: str | Path,
        precision: _Precision = 'fp32',
        runtime: _Runtime = 'eager',
        onnx_precision: _OnnxPrecision | None = None,
        output_dir: str | Path | None = None,
    ) -> Model:
        """Create a `Model` instance for a model stored at `model_dir`.

        Args:
            model_dir: path to a model output directory containing ``config.yaml``
                and a ``.ckpt`` checkpoint file.
            precision: precision to run inference at. One of ``"fp32"``
                (default), ``"fp16"``, or ``"bf16"`` -- same strings as the
                ``litpose predict --precision`` CLI flag. Does not affect
                the checkpoint itself -- weights stay fp32 on disk; this only
                controls the precision used during the forward pass.
            runtime: inference backend. ``"eager"`` (default) loads the trained
                checkpoint as usual. ``"onnx"`` loads an ONNX Runtime session
                from ``exports_onnx_dir()``, which must have been built with
                ``model.export("onnx", ...)`` beforehand. ``"tensorrt"`` loads
                a TensorRT engine from ``exports_trt_dir()``, built with
                ``model.export("tensorrt", ...)`` beforehand (which itself
                requires an existing ``"onnx"`` export for the same
                ``onnx_precision``). ``precision`` is ignored in both
                non-eager modes, since the exported file's own precision is
                what runs.
            onnx_precision: only used when ``runtime="onnx"`` or
                ``runtime="tensorrt"``. Selects which exported file (or, for
                tensorrt, which engine cache) to load. If omitted and exactly
                one export exists for this checkpoint, it is used
                automatically; if more than one exists, raises.
            output_dir: where predictions and exports are written. Defaults to
                ``model_dir``.

        Returns:
            Model ready for inference. Weights are loaded lazily on the first
            prediction call.

        Examples:
            >>> from lightning_pose.api import Model
            >>> model = Model.from_dir("outputs/2024-01-01/12-00-00")
            >>> model.config.is_multi_view()
            False

            Run inference in FP16:
            >>> model = Model.from_dir("outputs/2024-01-01/12-00-00", precision="fp16")
        """
        return Model.from_dir2(
            model_dir,
            precision=precision,
            runtime=runtime,
            onnx_precision=onnx_precision,
            output_dir=output_dir,
        )

    @staticmethod
    def from_pretrained(
        name: str,
        output_dir: str | Path | None = None,
        precision: _Precision = 'fp32',
    ) -> Model:
        """Create a `Model` from a pre-trained model published on the Hugging Face Hub.

        The model is downloaded on first use and cached, so later calls work offline.

        Args:
            name: a published model, e.g. ``"mightymouse"``. An alias such as ``"mightymouse"``
                names the currently recommended version, which can change between Lightning
                Pose releases; use the full name (``"mightymouse-v14-base"``) to pin one
                model. See :func:`lightning_pose.models.hub.known_names`.
            output_dir: where predictions and exports are written, inside a subdirectory named
                after the model, e.g. ``output_dir/mightymouse-v14-base/`` for
                ``"mightymouse"``, so the outputs record which version made them. The
                downloaded files are never written to, so without it the model can run
                ``predict_frame`` but anything that writes a file raises, unless that call is
                given its own ``output_dir`` (which is used as given).
            precision: precision to run inference at; see `Model.from_dir`.

        Returns:
            Model ready for inference. Weights are loaded lazily on the first
            prediction call.

        Raises:
            ValueError: if ``name`` is not a published model.

        Examples:
            >>> from lightning_pose.api import Model
            >>> model = Model.from_pretrained("mightymouse", output_dir="predictions")
            >>> pred_result = model.predict_on_video_file("path/to/video.mp4")

            Single-frame inference, in a custom pipeline, needs no output directory:
            >>> model = Model.from_pretrained("mightymouse")  # warns that nothing can be written
            >>> result = model.predict_frame(frame)
        """
        from lightning_pose.models import hub

        model_dir = hub.download(name)
        if output_dir is not None:
            output_dir = hub.output_dir_for(name, output_dir)
        model = Model.from_dir2(model_dir, precision=precision, output_dir=output_dir)
        if output_dir is None:
            warnings.warn(
                f'no output_dir given for "{name}": its downloaded files are not written to, so '
                'predict_frame works but methods that write files (predict_on_video_file, '
                'predict_on_label_csv, export, ...) will raise unless given an output_dir',
                UserWarning,
                stacklevel=2,
            )
            model.output_dir = None
        return model

    @staticmethod
    def from_dir2(
        model_dir: str | Path,
        hydra_overrides: list[str] | None = None,
        precision: _Precision = 'fp32',
        runtime: _Runtime = 'eager',
        onnx_precision: _OnnxPrecision | None = None,
        output_dir: str | Path | None = None,
    ) -> Model:
        """Internal version of from_dir that supports hydra_overrides. Not sure whether to
        promote this to public API yet."""

        model_dir = Path(model_dir).absolute()

        if hydra_overrides is not None:
            import hydra

            with hydra.initialize_config_dir(version_base='1.1', config_dir=str(model_dir)):
                cfg = hydra.compose(config_name='config', overrides=hydra_overrides)
                config = ModelConfig(cfg)
        else:
            config = ModelConfig.from_yaml_file(model_dir / 'config.yaml')

        model = Model(model_dir, config, precision=precision, output_dir=output_dir)

        if runtime == 'eager':
            return model
        elif runtime == 'onnx':
            model._attach_onnx_runtime(onnx_precision)
            return model
        elif runtime == 'tensorrt':
            model._attach_tensorrt_runtime(onnx_precision)
            return model
        else:
            supported = ', '.join(repr(r) for r in get_args(_Runtime))
            raise ValueError(
                f"Unsupported runtime: '{runtime}'. Use one of {supported}."
            )

    def __init__(
        self,
        model_dir: str | Path,
        config: ModelConfig,
        precision: _Precision = 'fp32',
        output_dir: str | Path | None = None,
    ) -> None:
        """Initialize a Model from a directory and a pre-loaded config.

        Prefer `Model.from_dir` for typical usage. Use this constructor when you
        have already constructed a `ModelConfig` (e.g. after applying Hydra overrides).

        Args:
            model_dir: path to the model output directory.
            config: the model configuration.
            precision: precision to run inference at. One of ``"fp32"``
                (default), ``"fp16"``, or ``"bf16"``.
            output_dir: where predictions and exports are written. Defaults to ``model_dir``;
                give it when the model directory should not be written to, e.g. a model
                downloaded from the Hugging Face Hub.
        """
        self.model_dir = Path(model_dir).absolute()
        self.output_dir = self.model_dir if output_dir is None else Path(output_dir).absolute()
        self.config = config
        self.precision = precision

    @property
    def cfg(self) -> DictConfig | ListConfig:
        """The model configuration as an `omegaconf.DictConfig`."""
        return self.config.cfg

    @property
    def pl_precision(self) -> _PLPrecision:
        """PyTorch Lightning ``Trainer`` precision string for ``self.precision``.

        Internal plumbing for the two ``pl.Trainer`` construction sites in
        ``lightning_pose.utils.predictions``. User-facing code should read/set
        ``self.precision`` (``"fp32"``/``"fp16"``/``"bf16"``) instead.
        """
        return _PRECISION_TO_PL[self.precision]

    def _output_path(self) -> Path:
        """The output directory, or a clear error if the model has none."""
        if self.output_dir is None:
            raise RuntimeError(
                'this model has no output_dir, so it cannot write files: pass output_dir to '
                'Model.from_pretrained, or an output_dir to this method'
            )
        return self.output_dir

    def image_preds_dir(self) -> Path:
        """Return the directory where image/CSV predictions are saved."""
        return self._output_path() / 'image_preds'

    def image_preds_dir_for(self, path: str | Path) -> Path:
        """Return the directory :meth:`predict_on_images` writes to for ``path``.

        Args:
            path: the image file or directory of images that is predicted on.

        Returns:
            path of the form ``{output_dir}/image_preds/{name}``, where ``name`` is the
            directory name or the image filename (after resolving, so ``..`` and ``.`` work).
        """
        return self.image_preds_dir() / Path(path).resolve().name

    def video_preds_dir(self) -> Path:
        """Return the directory where video predictions are saved."""
        return self._output_path() / 'video_preds'

    def labeled_videos_dir(self) -> Path:
        """Return the directory where prediction-annotated videos are saved."""
        return self._output_path() / 'video_preds' / 'labeled_videos'

    def cropped_data_dir(self) -> Path:
        """Return the directory where cropzoom-cropped images are saved."""
        return self._output_path() / 'cropped_images'

    def cropped_videos_dir(self) -> Path:
        """Return the directory where cropzoom-cropped videos are saved."""
        return self._output_path() / 'cropped_videos'

    def exports_onnx_dir(self) -> Path:
        """Return the directory where ONNX exports are saved."""
        return self._output_path() / 'exports_onnx'

    def exports_trt_dir(self) -> Path:
        """Return the directory where TensorRT engine caches are saved."""
        return self._output_path() / 'exports_trt'

    def cropped_csv_file_path(self, csv_file_path: str | Path) -> Path:
        """Return the path where a cropzoom-adjusted CSV file will be saved.

        Args:
            csv_file_path: path to the original labeled CSV file.

        Returns:
            path of the form ``{output_dir}/image_preds/{csv_name}/cropped_{csv_name}``.
        """
        csv_file_path = Path(csv_file_path)
        return self.image_preds_dir() / csv_file_path.name / ('cropped_' + csv_file_path.name)

    def predict_frame(
        self,
        frame_rgb: np.ndarray,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Single-frame inference. No file I/O, no DALI.

        Preprocessing uses cv2 (not DALI). Results will differ numerically
        from ``predict_on_video_file`` due to interpolation and normalization
        differences. Do not mix results from the two paths in quantitative
        analysis.

        For MHCRNN (context) models, pass a ``(T, H, W, 3)`` array where T
        is the temporal context length (typically 5). Passing a single frame
        to a context model raises ``ValueError`` — use
        ``predict_on_video_file`` for proper temporal inference.

        The first call triggers model loading and CUDA initialization, which
        may take several seconds. Subsequent calls are fast (~5-50ms depending
        on backbone). For latency-sensitive loops, call once on a dummy frame
        before entering the loop.

        Args:
            frame_rgb: ``(H, W, 3)`` uint8 RGB array for standard models, or
                ``(T, H, W, 3)`` uint8 RGB array for context (MHCRNN) models.
            bbox: Optional ``(x, y, w, h)`` crop region. Note: this is
                ``(x, y, width, height)``, NOT ``(x1, y1, x2, y2)``.
                If provided, crops first, then remaps keypoints back to
                original coordinates.

        Returns:
            {"keypoints": (num_kp, 2) float32 array (x, y) in original frame coords,
             "confidence": (num_kp,) float32 in [0, 1] -- likelihood/confidence
              per keypoint. For regression models, confidence is always 1.0.}

        Raises:
            ValueError: If frame_rgb has wrong shape/dtype, bbox has non-positive
                dimensions, bbox produces an empty crop, or a context model
                receives single-frame input.

        Examples:
            >>> import numpy as np
            >>> frame = np.zeros((256, 256, 3), dtype=np.uint8)
            >>> result = model.predict_frame(frame)
            >>> result["keypoints"].shape    # (num_keypoints, 2)
            >>> result["confidence"].shape   # (num_keypoints,)

            With a bounding-box crop (x, y, width, height):
            >>> result = model.predict_frame(frame, bbox=(100, 50, 128, 128))

        """
        self._load()
        if self.model is None:
            raise RuntimeError('model failed to load; self.model is None after _load()')

        # --- Input validation ---
        if frame_rgb.dtype != np.uint8:
            raise ValueError(
                f'frame_rgb must be uint8, got {frame_rgb.dtype}. '
                'Convert with frame.astype(np.uint8) if values are in [0, 255].'
            )

        is_context_input = frame_rgb.ndim == 4
        if is_context_input:
            if frame_rgb.shape[3] != 3:
                raise ValueError(
                    f'frame_rgb must be (T, H, W, 3), got shape {frame_rgb.shape}'
                )
        elif frame_rgb.ndim == 3:
            if frame_rgb.shape[2] != 3:
                raise ValueError(
                    f'frame_rgb must be (H, W, 3), got shape {frame_rgb.shape}'
                )
        else:
            raise ValueError(
                f'frame_rgb must be (H, W, 3) or (T, H, W, 3), '
                f'got {frame_rgb.ndim}D array with shape {frame_rgb.shape}'
            )

        if frame_rgb.size == 0:
            raise ValueError('frame_rgb is empty')

        is_context_model = self.model.do_context
        if is_context_model and not is_context_input:
            raise ValueError(
                'Context model requires frame_rgb of shape (T, H, W, 3) '
                'where T is the temporal context length (typically 5). '
                'Use predict_on_video_file for single-frame input.'
            )

        # --- Crop ---
        if bbox is not None:
            bx, by, bw, bh = bbox
            if bx < 0 or by < 0:
                raise ValueError(
                    f'bbox origin must be non-negative, got x={bx}, y={by}'
                )
            if bw <= 0 or bh <= 0:
                raise ValueError(
                    f'bbox width and height must be positive, got w={bw}, h={bh}'
                )
            if is_context_input:
                crop = frame_rgb[:, by:by + bh, bx:bx + bw]
            else:
                crop = frame_rgb[by:by + bh, bx:bx + bw]
            if crop.size == 0:
                raise ValueError(
                    f'bbox (x={bx}, y={by}, w={bw}, h={bh}) produces an empty '
                    f'crop on frame of shape {frame_rgb.shape}'
                )
            # use actual crop dims for remap -- numpy clips silently when
            # bbox extends beyond frame boundaries.
            if is_context_input:
                actual_h, actual_w = crop.shape[1], crop.shape[2]
            else:
                actual_h, actual_w = crop.shape[0], crop.shape[1]
        else:
            crop = frame_rgb

        # --- Preprocess ---
        resize_h = self.cfg.data.image_resize_dims.height
        resize_w = self.cfg.data.image_resize_dims.width
        mean = np.array(_IMAGENET_MEAN, dtype=np.float32)
        std = np.array(_IMAGENET_STD, dtype=np.float32)

        def _preprocess_single(img: np.ndarray) -> np.ndarray:
            """Resize, normalize, and transpose a single HWC uint8 frame to CHW float32."""
            resized = cv2.resize(
                img, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR,
            )
            t = resized.astype(np.float32) / 255.0
            t = (t - mean) / std
            return np.transpose(t, (2, 0, 1))  # (3, H, W)

        if is_context_input:
            frames = [_preprocess_single(crop[i]) for i in range(crop.shape[0])]
            tensor = np.stack(frames)  # (T, 3, H, W)
            tensor_t = torch.from_numpy(tensor).unsqueeze(0)  # (1, T, 3, H, W)
        else:
            tensor = _preprocess_single(crop)
            tensor_t = torch.from_numpy(tensor).unsqueeze(0)  # (1, 3, H, W)

        device = self.model.device
        tensor_t = tensor_t.to(device)

        # --- Build batch dict ---
        # bbox in LP format: [x, y, height, width]
        if bbox is not None:
            bbox_lp = torch.tensor(
                [[bx, by, actual_h, actual_w]], dtype=torch.float32, device=device,
            )
        else:
            if is_context_input:
                fh, fw = frame_rgb.shape[1], frame_rgb.shape[2]
            else:
                fh, fw = frame_rgb.shape[0], frame_rgb.shape[1]
            bbox_lp = torch.tensor(
                [[0, 0, fh, fw]], dtype=torch.float32, device=device,
            )

        num_kp = self.model.num_keypoints
        batch_dict = {
            'images': tensor_t,
            'keypoints': torch.zeros(1, num_kp * 2, dtype=torch.float32, device=device),
            'bbox': bbox_lp,
            'idxs': torch.zeros(1, dtype=torch.long, device=device),
            'heatmaps': torch.zeros(1, num_kp, 1, 1, dtype=torch.float32, device=device),
        }

        # --- Inference via get_loss_inputs_labeled ---
        self.model.eval()
        autocast_dtype = _PRECISION_TO_AUTOCAST_DTYPE.get(self.precision)
        with torch.inference_mode():
            if autocast_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    result = self.model.get_loss_inputs_labeled(batch_dict)  # type: ignore[arg-type]
            else:
                result = self.model.get_loss_inputs_labeled(batch_dict)  # type: ignore[arg-type]

        # --- Extract predictions ---
        # .float() before .numpy(): numpy has no bfloat16, which autocast can return
        kp_pred = result['keypoints_pred']
        has_confidence = 'confidences' in result

        if is_context_model:
            # context model's get_loss_inputs_labeled concatenates [sf; mf] along batch dim
            n = kp_pred.shape[0] // 2
            kp_sf = kp_pred[:n].reshape(n, -1, 2)
            kp_mf = kp_pred[n:].reshape(n, -1, 2)
            # RegressionTracker.__init__ strips do_context, so is_context_model here always
            # implies a heatmap MHCRNN tracker, whose loss inputs always include confidences.
            conf_sf = result['confidences'][:n]  # type: ignore[typeddict-item]
            conf_mf = result['confidences'][n:]  # type: ignore[typeddict-item]
            # merge: pick higher-confidence prediction per keypoint. torch.where rather than
            # assignment, since these are inference-mode tensors that cannot be updated in place
            mf_better = conf_mf > conf_sf
            kp_sf = torch.where(mf_better.unsqueeze(-1), kp_mf, kp_sf)
            conf_merged = torch.where(mf_better, conf_mf, conf_sf)
            kp = kp_sf[0].float().cpu().numpy().astype(np.float32)
            conf = conf_merged[0].float().cpu().numpy().astype(np.float32)
        elif has_confidence:
            # heatmap model — keypoints already in original frame coords
            # (get_loss_inputs_labeled calls model_to_frame_batch internally)
            kp = kp_pred[0].float().cpu().numpy().reshape(-1, 2).astype(np.float32)
            conf = result['confidences'][0].float().cpu().numpy().astype(np.float32)
        else:
            # regression model — get_loss_inputs_labeled does not call
            # model_to_frame_batch, so we apply the remap ourselves.
            kp_pred = model_to_frame_batch(batch_dict, kp_pred, in_place=False)  # type: ignore[arg-type]
            kp = kp_pred[0].float().cpu().numpy().reshape(-1, 2).astype(np.float32)
            conf = np.ones(num_kp, dtype=np.float32)

        return {'keypoints': kp, 'confidence': conf}

    def predict_on_label_csv(
        self,
        csv_file: str | Path,
        data_dir: str | Path | None = None,
        compute_metrics: bool = True,
        add_train_val_test_set: bool = False,
        bbox_file: str | Path | None = None,
    ) -> PredictionResult:
        """Predicts on a labeled dataset and computes error/loss metrics if applicable.

        Args:
            csv_file: path to the CSV file of images and keypoint locations.
            data_dir: root path for relative image paths in the CSV file. Defaults to the
                data_dir used during training.
            compute_metrics: whether to compute pixel error and loss metrics on predictions.
            add_train_val_test_set: set to True when predicting on the training dataset to
                add a ``set`` column to the output.
            bbox_file: optional path to a bbox CSV produced by ``litpose create_bbox`` (or
                any compatible source). When provided, each frame is cropped to its bounding
                box before being passed to the model, and predictions are returned in the
                original (un-cropped) coordinate space.

        Returns:
            PredictionResult: A PredictionResult object containing the predictions and metrics.

        Examples:
            >>> result = model.predict_on_label_csv("path/to/CollectedData.csv")
            >>> result.predictions           # pd.DataFrame with MultiIndex columns
            >>> result.metrics.pixel_error   # mean pixel error per keypoint

            Skip metric computation for faster inference:
            >>> result = model.predict_on_label_csv(
            ...     "path/to/CollectedData.csv",
            ...     compute_metrics=False,
            ... )
        """
        self._load()
        # convert this to absolute, because if relative, downstream will
        # assume its relative to the data_dir.
        csv_file = Path(csv_file).absolute()
        root_dir = self.config.cfg.data.data_dir if data_dir is None else data_dir

        return self._predict_on_label_csv(
            csv_file=csv_file,
            data_dir=root_dir,
            output_dir=self.image_preds_dir() / csv_file.name,
            compute_metrics=compute_metrics,
            add_train_val_test_set=add_train_val_test_set,
            bbox_file=bbox_file,
        )

    def predict_on_images(self, path: str | Path) -> PredictionResult:
        """Predicts keypoints on PNG/JPEG images, with no labels.

        Single-view models only. Predictions are written to
        ``image_preds/<name>/predictions.csv``, where ``<name>`` is the name of ``path``: the
        directory name for a directory, and the filename for a single image. The CSV has one row
        per image, in sorted filename order, and the image filename as its index.

        For context models, the frames around each image (numbers n-2 to n+2 in the filename)
        are used when they exist next to it, and the image itself stands in for any that do not,
        as for labeled frames. This requires a number in every filename.

        Args:
            path: an image file, or a directory of images (not searched recursively).

        Returns:
            PredictionResult: the predictions, with no metrics.

        Raises:
            ValueError: if the model is multiview, ``path`` contains no PNG/JPEG images, or a
                context model is given filenames without a frame number.

        Examples:
            >>> result = model.predict_on_images("path/to/images")
            >>> result.predictions           # pd.DataFrame with MultiIndex columns
        """
        if self.config.is_multi_view():
            raise ValueError('predict_on_images supports single-view models only')
        path = Path(path)
        images = list_image_files(path)
        if len(images) == 0:
            raise ValueError(
                f'no images found at {path}; supported formats: {", ".join(IMAGE_SUFFIXES)}'
            )
        if self.cfg.model.model_type == 'heatmap_mhcrnn':
            unnumbered = [p.name for p in images if not any(c.isdigit() for c in p.stem)]
            if unnumbered:
                raise ValueError(
                    f'context models need a frame number in every image filename to find the '
                    f'neighboring frames; missing in: {", ".join(unnumbered)}'
                )

        self._load()
        # the images are named relative to their folder; an empty label CSV needs no keypoints
        data_dir = images[0].parent.resolve()
        names = [p.name for p in images]
        output_dir = self.image_preds_dir_for(path)
        # the data module splits the frames into train and validation sets and needs at least two,
        # so a lone image is listed twice and the duplicate dropped from the result
        is_lone_image = len(names) == 1
        if is_lone_image:
            names = names * 2
        with TemporaryDirectory() as tmp_dir:
            csv_file = Path(tmp_dir) / 'labels.csv'
            pd.DataFrame(
                np.nan, index=pd.Index(names), columns=self._label_columns(),
            ).to_csv(csv_file)
            result = self._predict_on_label_csv(
                csv_file=csv_file,
                data_dir=data_dir,
                output_dir=output_dir,
                compute_metrics=False,
                # no labels, so no losses to compute; this also spares semi-supervised models
                # the unlabeled videos that their data module would otherwise require
                supervised_only=True,
            )
        if is_lone_image:
            predictions = result.predictions.iloc[:1]
            predictions.to_csv(output_dir / PREDICTIONS_CSV_NAME)
            result = PredictionResult(predictions=predictions, metrics=None)
        return result

    def _label_columns(self) -> pd.MultiIndex:
        """Return the (scorer, bodypart, coord) columns of a single-view label CSV."""
        keypoint_names = list(self.cfg.data.keypoint_names)
        return pd.MultiIndex.from_tuples(
            [('scorer', name, coord) for name in keypoint_names for coord in ('x', 'y')],
            names=['scorer', 'bodyparts', 'coords'],
        )

    def _predict_on_label_csv(
        self,
        csv_file: Path,
        data_dir: str | Path,
        output_dir: Path,
        compute_metrics: bool = True,
        add_train_val_test_set: bool = False,
        bbox_file: str | Path | None = None,
        supervised_only: bool = False,
    ) -> PredictionResult:
        """Run :meth:`predict_on_label_csv` on an absolute ``csv_file``, writing to ``output_dir``.

        Args:
            csv_file: absolute path to the label CSV.
            data_dir: root path for relative image paths in the CSV file.
            output_dir: where predictions (and metrics) are written.
            compute_metrics: whether to compute pixel error and loss metrics on predictions.
            add_train_val_test_set: see :meth:`predict_on_label_csv`.
            bbox_file: see :meth:`predict_on_label_csv`.
            supervised_only: build the data module as for a model with no unsupervised losses.

        Returns:
            PredictionResult: predictions and, if requested, metrics.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # point predict_dataset to the csv_file and data_dir.
        # HACK: For true multi-view model, trick predict_dataset and compute_metrics
        # into thinking this is a single-view model.
        cfg_overrides: dict[str, Any] = {
            'data': {
                'data_dir': str(data_dir),
                'csv_file': str(csv_file),
                'bbox_file': str(bbox_file) if bbox_file is not None else None,
            }
        }
        if supervised_only:
            cfg_overrides['model'] = {'losses_to_use': []}

        # avoid annotating set=train/val/test for CSV file other than the training CSV file.
        if not add_train_val_test_set:
            cfg_overrides.update({'train_prob': 1, 'val_prob': 0, 'train_frames': 1})

        # open_dict: cfg_overrides may introduce keys (e.g. data.bbox_file) that are
        # absent from configs saved by older LP versions -- merging those into a
        # struct-mode cfg (e.g. one composed via Model.from_dir2's hydra_overrides)
        # would otherwise raise ConfigAttributeError.
        with open_dict(self.cfg):
            cfg_pred = OmegaConf.merge(self.cfg, cfg_overrides)
        cfg_pred = cfg_for_prediction(cfg_pred, new_csv=not add_train_val_test_set)

        # HACK: For true multi-view model, trick predict_dataset and compute_metrics
        # into thinking this is a single-view model.
        if self.config.is_multi_view():
            del cfg_pred.data.view_names
            # HACK: If we don't delete mirrored_column_matches, downstream
            # interprets this as a mirrored multiview model, and compute_metrics fails.
            del cfg_pred.data.mirrored_column_matches

        data_module_pred = _build_datamodule_pred(cfg_pred)

        preds_file_path = output_dir / PREDICTIONS_CSV_NAME

        df = predict_dataset(
            model=self, data_module=data_module_pred, preds_file=preds_file_path, cfg=cfg_pred,
        )

        if compute_metrics:
            metrics = compute_metrics_single(
                cfg=cfg_pred,
                labels_file=csv_file,
                preds_file=preds_file_path,
                data_module=data_module_pred,
            )
        else:
            metrics = None

        if not isinstance(df, pd.DataFrame):
            raise RuntimeError('expected a single-view DataFrame from predict_dataset')
        return PredictionResult(predictions=df, metrics=metrics)

    def predict_on_label_csv_multiview(
        self,
        csv_file_per_view: list[str] | list[Path],
        bbox_file_per_view: list[str] | list[Path] | None = None,
        camera_params_file: str | Path | None = None,
        data_dir: str | Path | None = None,
        compute_metrics: bool = True,
        add_train_val_test_set: bool = False,
    ) -> MultiviewPredictionResult:
        """Version of ``predict_on_label_csv`` that gives models access to all views of each frame.

        Args:
            csv_file_per_view: a list of csv files each from a different view of the same session;
                order must match ``view_names`` in the config file.

        See ``predict_on_label_csv`` docstring for other arguments.
        """
        if not self.config.is_multi_view():
            raise ValueError('predict_on_label_csv_multiview requires a multi-view model')
        self._load()

        view_names = self.config.cfg.data.view_names
        if len(csv_file_per_view) != len(view_names):
            raise ValueError(
                f'expected {len(view_names)} csv files (one per view), '
                f'got {len(csv_file_per_view)}'
            )

        # convert this to absolute, because if relative, downstream will
        # assume its relative to the data_dir.
        csv_file_per_view = [Path(f).absolute() for f in csv_file_per_view]

        if data_dir is None:
            data_dir = self.config.cfg.data.data_dir

        # point predict_dataset to the csv_file and data_dir.
        cfg_overrides: dict[str, Any] = {
            'data': {
                'data_dir': str(data_dir),
                'csv_file': [str(p) for p in csv_file_per_view],
            }
        }
        if camera_params_file:
            cfg_overrides['data']['camera_params_file'] = camera_params_file
        if bbox_file_per_view:
            cfg_overrides['data']['bbox_file'] = [str(p) for p in bbox_file_per_view]
        else:
            cfg_overrides['data']['bbox_file'] = None

        # avoid annotating set=train/val/test for CSV file other than the training CSV file.
        if not add_train_val_test_set:
            cfg_overrides.update({'train_prob': 1, 'val_prob': 0, 'train_frames': 1})

        # open_dict: see predict_on_label_csv for why this guards against struct-mode
        # ConfigAttributeError on configs saved by older LP versions.
        with open_dict(self.cfg):
            cfg_pred = OmegaConf.merge(self.cfg, cfg_overrides)
        cfg_pred = cfg_for_prediction(cfg_pred, new_csv=not add_train_val_test_set)

        data_module_pred = _build_datamodule_pred(cfg_pred)

        preds_files = []
        for i, _view_name in enumerate(view_names):
            output_dir = self.image_preds_dir() / csv_file_per_view[i].name
            output_dir.mkdir(parents=True, exist_ok=True)
            preds_files.append(output_dir / PREDICTIONS_CSV_NAME)

        # outputs dict[str, pd.DataFrame] because inputs indicate multiview.
        view_to_df_dict = predict_dataset(
            model=self, data_module=data_module_pred, preds_file=preds_files, cfg=cfg_pred,
        )

        if compute_metrics:
            metrics = {}
            for view_name, labels_file, _preds_file in zip(
                view_names, csv_file_per_view, preds_files, strict=True
            ):
                metrics[view_name] = compute_metrics_single(
                    cfg=self.cfg,
                    labels_file=labels_file,
                    preds_file=_preds_file,
                    data_module=data_module_pred,
                )
        else:
            metrics = None

        return MultiviewPredictionResult(
            predictions=cast(dict[str, pd.DataFrame], view_to_df_dict),
            metrics=metrics,
        )

    def predict_on_video_file(
        self,
        video_file: str | Path,
        output_dir: str | Path | None = UNSPECIFIED,
        compute_metrics: bool = True,
        generate_labeled_video: bool = False,
        progress_file: Path | None = None,
        reader: _Reader | None = None,
        bbox_file: str | Path | None = None,
    ) -> PredictionResult:
        """Predicts on a video file and computes unsupervised loss metrics if applicable.

        Args:
            video_file (str | Path): Path to the video file.
            output_dir (str | Path, optional): The directory to save outputs to.
                Defaults to `{output_dir}/image_preds/{csv_file_name}`.
                If set to None, outputs are not saved.
            compute_metrics (bool, optional): Whether to compute pixel error and loss metrics on
                predictions.
            generate_labeled_video (bool, optional): Whether to save a labeled video.
                Defaults to False.
            progress_file (Path, optional): Path to a file to save progress information for the
                App. Defaults to None.
            reader (optional): which video-reading backend to use, "dali", "pynvvc", or
                "opencv". None (default) auto-selects pynvvc if it's usable on this machine
                for this video, else dali if it's installed, else opencv (the portable
                fallback, always available). Independent of the model's runtime (eager/onnx)
                and torch.compile -- this only controls video ingestion.
            bbox_file (str | Path, optional): Path to a per-frame bbox CSV (columns x, y, h, w;
                one row per frame). When provided, each frame is cropped to its bounding box
                before being passed to the model, and predictions are returned in the original
                coordinate space. Single-view only; for multiview models use
                ``predict_on_video_file_multiview(bbox_file_per_view=...)``. Defaults to None.

        Returns:
            PredictionResult: A PredictionResult object containing the predictions and metrics.

        Examples:
            >>> result = model.predict_on_video_file("path/to/video.mp4")
            >>> result.predictions   # pd.DataFrame, one row per frame

            Save a keypoint-annotated video alongside the predictions CSV:
            >>> result = model.predict_on_video_file(
            ...     "path/to/video.mp4",
            ...     generate_labeled_video=True,
            ... )

        """
        self._load()
        video_file = Path(video_file)

        if output_dir == self.__class__.UNSPECIFIED:
            output_dir = self.video_preds_dir()

        elif output_dir is None:
            raise NotImplementedError('Currently we must save predictions')

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        prediction_csv_file = output_dir / prediction_csv_name(video_file)

        df = predict_video(
            video_file=video_file,
            model=self,
            output_pred_file=prediction_csv_file,
            progress_file=progress_file,
            reader=reader,
            bbox_file=bbox_file,
        )
        if generate_labeled_video:
            labeled_mp4_file = self.labeled_videos_dir() / labeled_video_name(video_file)
            generate_labeled_video_fn(
                video_file=video_file,
                preds_df=df,
                output_mp4_file=labeled_mp4_file,
                confidence_thresh_for_vid=self.cfg.eval.confidence_thresh_for_vid,
                colormap=self.cfg.eval.get('colormap', 'cool'),
                bbox_df=pd.read_csv(bbox_file, index_col=0) if bbox_file is not None else None,
            )

        if compute_metrics:
            # the data module is only used for the PCA metrics; building it needs the training
            # data on disk, which a model downloaded from the Hub does not come with
            data_module = (
                _build_datamodule_pred(self.cfg) if _metrics_need_datamodule(self.cfg) else None
            )
            metrics = compute_metrics_single(
                cfg=self.cfg,
                labels_file=None,
                preds_file=prediction_csv_file,
                data_module=data_module,
            )
        else:
            metrics = None

        return PredictionResult(predictions=df, metrics=metrics)

    def predict_on_video_file_multiview(
        self,
        video_file_per_view: list[str] | list[Path],
        output_dir: str | Path | None = UNSPECIFIED,
        compute_metrics: bool = True,
        generate_labeled_video: bool = False,
        progress_file: Path | None = None,
        reader: _Reader | None = None,
        bbox_file_per_view: list[str] | list[Path] | None = None,
    ) -> MultiviewPredictionResult:
        """Version of ``predict_on_video_file`` that accesses multiple camera views of each frame.

        Args:
            video_file_per_view: a list of video files each from a different view of the same
                session; number of files must match ``view_names`` in the config; order does not
                matter as files are matched to views by filename.
            output_dir: directory to save outputs to; defaults to
                ``{output_dir}/video_preds``; set to None to skip saving.
            compute_metrics: whether to compute pixel error and loss metrics on predictions.
            generate_labeled_video: whether to save a labeled video.
            progress_file: path to a file to save progress information for the App.
            reader: which video-reading backend to use, "dali", "pynvvc", or "opencv". None
                (default) auto-selects pynvvc if it's usable on this machine for this video,
                else dali if it's installed, else opencv (the portable fallback, always
                available). Multiview bbox cropping currently requires (and defaults to)
                "dali".
            bbox_file_per_view: optional list of per-frame bbox CSVs (columns x, y, h, w; one
                row per frame), in the same order as ``video_file_per_view``. When provided,
                each view's frames are cropped to that view's bboxes before being passed to
                the model, and predictions are returned in the original coordinate space.

        Returns:
            object containing the predictions and metrics for each view.

        Raises:
            ValueError: if the model is not multiview, the number of video or bbox files does
                not match the number of views, or a bbox CSV's row count differs from its
                video's frame count.
        """
        if not self.config.is_multi_view():
            raise ValueError('predict_on_video_file_multiview requires a multi-view model')
        self._load()

        view_names = self.config.cfg.data.view_names
        if len(video_file_per_view) != len(view_names):
            raise ValueError(
                f'expected {len(view_names)} video files (one per view), '
                f'got {len(video_file_per_view)}'
            )

        video_file_per_view = [Path(f) for f in video_file_per_view]
        if bbox_file_per_view is not None and len(bbox_file_per_view) != len(view_names):
            raise ValueError(
                f'expected {len(view_names)} bbox files (one per view), '
                f'got {len(bbox_file_per_view)}'
            )
        # pair each bbox file with its video before the videos are put in view order
        video_to_bbox_file = (
            dict(zip(video_file_per_view, map(Path, bbox_file_per_view), strict=True))
            if bbox_file_per_view is not None else None
        )

        if output_dir == self.__class__.UNSPECIFIED:
            output_dir = self.video_preds_dir()

        elif output_dir is None:
            raise NotImplementedError('Currently we must save predictions')

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # arranges video_file_per_view to be in the same order as cfg.data.view_names.
        _view_to_video_file: dict[str, Path] = match_videos_to_views(
            video_file_per_view, view_names
        )
        video_file_per_view = [
            _view_to_video_file[view_name] for view_name in view_names
        ]

        prediction_csv_file_list = [
            output_dir / prediction_csv_name(video_file)
            for video_file in video_file_per_view
        ]

        df_list = predict_video(
            video_file=video_file_per_view,
            model=self,
            output_pred_file=prediction_csv_file_list,
            progress_file=progress_file,
            reader=reader,
            bbox_file=(
                [video_to_bbox_file[v] for v in video_file_per_view]
                if video_to_bbox_file is not None else None
            ),
        )
        if generate_labeled_video:
            for video_file, preds_df in zip(video_file_per_view, df_list, strict=True):
                labeled_mp4_file = self.labeled_videos_dir() / labeled_video_name(video_file)
                generate_labeled_video_fn(
                    video_file=video_file,
                    preds_df=preds_df,
                    output_mp4_file=labeled_mp4_file,
                    confidence_thresh_for_vid=self.cfg.eval.confidence_thresh_for_vid,
                    colormap=self.cfg.eval.get('colormap', 'cool'),
                )

        data_module = _build_datamodule_pred(self.cfg)
        if compute_metrics:
            metrics = {}
            for view_name, preds_file in zip(view_names, prediction_csv_file_list, strict=True):
                metrics[view_name] = compute_metrics_single(
                    cfg=self.cfg,
                    labels_file=None,
                    preds_file=preds_file,
                    data_module=data_module,
                )
        else:
            metrics = None

        df_dict = {view_name: df for view_name, df in zip(view_names, df_list, strict=True)}

        return MultiviewPredictionResult(predictions=df_dict, metrics=metrics)


def _metrics_need_datamodule(cfg: DictConfig | ListConfig) -> bool:
    """Whether the metrics on single-view predictions need a data module.

    Only the PCA-based metrics do, and they are computed when the config names the columns to
    run PCA on (see :func:`lightning_pose.metrics.compute_metrics_single`).

    Args:
        cfg: model config.

    Returns:
        True if the config has ``data.columns_for_singleview_pca`` or
        ``data.mirrored_column_matches``.
    """
    return bool(cfg.data.get('columns_for_singleview_pca')) or bool(
        cfg.data.get('mirrored_column_matches')
    )


def _build_datamodule_pred(cfg: DictConfig | ListConfig) -> BaseDataModule | UnlabeledDataModule:
    """Build a data module configured for prediction (no augmentation).

    Args:
        cfg: model config; training-only options are switched off by
            :func:`~lightning_pose.api.model_config.cfg_for_prediction`.

    Returns:
        data module ready for use with `predict_dataset`.
    """
    cfg_pred = cfg_for_prediction(cfg)
    imgaug_transform_pred = get_imgaug_transform(cfg=cfg_pred, data_dir=cfg_pred.data.data_dir)
    dataset_pred = get_dataset(
        cfg=cfg_pred,
        data_dir=cfg_pred.data.data_dir,
        imgaug_transform=imgaug_transform_pred,
    )
    data_module_pred = get_data_module(
        cfg=cfg_pred, dataset=dataset_pred, video_dir=cfg_pred.data.video_dir
    )

    return data_module_pred
