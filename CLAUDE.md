# Claude Development Guidelines

This file contains project-specific guidelines for Claude Code when working on this project.

## Code Style

### Comments
- Use docstrings for all functions, classes, and modules
- Follow Google-style docstrings
- Add inline comments for complex logic
- Avoid obvious comments
- Comments should start with lowercase letters

### Type Hints
- Use type hints for all function parameters and return values
- Import types from typing module when needed
- use X | Y, list[X], dict[K, V] syntax; avoid typing imports for these
- `pandas-stubs` rejects a plain `list[str]` (or other bare list) passed as the `index=`
  argument to `pd.DataFrame(...)`/`pd.Series(...)` under pyright — wrap it in `pd.Index(...)`.
  See `lightning_pose/utils/cropzoom.py` for a precedent.

### Imports
- Group imports: standard library, third-party, local
- Use absolute imports (e.g., `from <package_name>.<modlue_name> import func` not `from .<module_name> import func`)
- Sort imports alphabetically within groups
- Avoid wildcard imports

### Code Formatting
- Line length: 99 characters
- Use 4 spaces for indentation
- Follow PEP 8 conventions
- Use meaningful variable names
- Use idx for index
- Use adjectives after nouns, such as idx_train and idx_test rather than train_idx and test_idx
- Include newline at the end of every .py file
- Do not allow trailing whitespace
- Do not include whitespace for blank lines
- Use single quotes for strings
- Add a comma to the end of multi-line function arguments:
```python
foo(
    param1,
    param2,
)
```
not
```python
foo(
    param1,
    param2
)
```

### Misc
- Use `pathlib.Path` instead of `os` for path handling
- Use American English spelling everywhere (code, comments, docstrings, docs, commit messages): center, color, normalize, initialize, behavior, neighbor, labeling, grayscale
- Use f-strings for all string interpolation, including `logger` calls and `print` statements — never `%s` formatting or `.format()`

## Testing

### Unit Tests
- Use pytest framework
- Test directory structure must mirror the source package structure exactly:
  strip the `<package_name>/` prefix and prepend `tests/` — the rest of the path is identical.
  `<package_name>/a/b/c.py` → `tests/a/b/test_c.py`, at every level of nesting without exception.
  - Each subdirectory under `tests/` must have an `__init__.py`
- Create test classes for each function
- Use fixtures for common test data; place fixtures in a `conftest.py` in the same directory as the tests that use them
- Test assets (e.g. sample images) live in an `assets/` subdirectory alongside the tests that use them
- Aim for high test coverage
- Test both success and failure cases

### Test Structure
```python
class Test<function_name>:
    """Test the function <function_name>."""

    def test_<function_name>_<scenario>(self):
        # Arrange
        # Act
        # Assert
```

### Mocking
- Use unittest.mock for external dependencies
- Mock at the boundary of your system
- Use dependency injection when possible

### GPU test markers
Two pytest marks gate hardware-dependent tests:

- `@pytest.mark.gpu` — test requires a CUDA GPU (uses a GPU trainer, DALI pipeline, or
  moves tensors to CUDA). The CPU CI workflow runs `pytest -m "not gpu"` and will skip
  these. **Any new test that needs a GPU must carry this mark.**
- `@pytest.mark.multigpu` — test additionally requires two or more GPUs. Always paired
  with `@pytest.mark.gpu` and `@pytest.mark.skipif(torch.cuda.device_count() < 2, ...)`.

For files where every test needs a GPU, use a module-level `pytestmark = pytest.mark.gpu`
instead of decorating each function individually. For parametrized tests with both CPU and
GPU variants, apply the mark only to the GPU parameter via
`pytest.param(..., marks=pytest.mark.gpu)` so the CPU variant still runs in CPU CI.

## Documentation

### Docstrings
```python
def function_name(param1: Type1, param2: Type2) -> ReturnType:
    """Brief description of function.
    
    Longer description if needed.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
        
    Raises:
        ExceptionType: Description of when this exception is raised
    """
```
If there are too many params for a single line, put one param per line, indented four spaces:
```python
def function_name(
    param1: Type1,
    param2: Type2,
    param3: Type3,
    param4: Type4,
) -> ReturnType:
```

### Module Documentation
- Every module should have a module-level docstring
- Describe the purpose and main functionality

## Error Handling

### Exceptions
- Use specific exception types
- Provide meaningful error messages
- Log errors appropriately
- Use try/except blocks judiciously

### Logging
- Use Python's logging module
- Include appropriate log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- Log important events and errors
- Include context in log messages

## Project Structure

### Package Organization
- Keep modules focused and cohesive
- Use clear, descriptive module names
- Group related functionality together
- Avoid circular imports

### File Naming
- Use snake_case for Python files
- Use descriptive names
- Group related files in subdirectories

## CLI Guidelines

### Command Structure
- Use subcommands for different operations
- Provide clear help messages
- Validate input parameters
- Handle errors gracefully

### Configuration
- Use sensible defaults
- Validate configuration before execution

## Dependencies

### Adding Dependencies
- Only add dependencies that are truly needed
- Prefer well-maintained packages
- Do not pin versions
- Update pyproject.toml and document changes

### Version Management
- Use semantic versioning
- Update version in pyproject.toml
- Tag releases appropriately

### DALI imports
`nvidia-dali-cuda110` is not installed on CPU-only machines (macOS, GPU-less Linux).
Any import of `lightning_pose.data.dali` or `nvidia.dali` **must be done lazily** —
inside the function or method body that uses it, not at the top of the file.
The inline comment `# lazy: avoids ImportError on cpu-only installs` marks these sites.
Adding a new top-level import from `dali.py` anywhere in the package or tests will break
`import lightning_pose` on CPU machines.

## Git Workflow

### Commits
- Write clear, descriptive commit messages
- Make atomic commits
- Include tests with feature commits
- Run tests before committing

### Branches
- Use feature branches for development
- Keep branches focused and short-lived
- Merge with pull requests
- Delete merged branches

## Architecture

### Module docstring conventions

Every subpackage that contains both an `__init__.py` and a `factory.py` observes a strict
separation of concerns in their module docstrings:

- **`__init__.py`** — user-facing package map: what classes/functions are exported, how they
  relate, and where to find them.  No contributor recipes.
- **`factory.py`** — contributor guide: describes the dispatch logic and includes an explicit
  "Adding a new X" step-by-step recipe so extensions don't require reverse-engineering.

This applies to `data/`, `losses/`, `models/`, and `models/backbones/`.

### Backbone package (`lightning_pose/models/backbones/`)

**Package layout**:
- `__init__.py` — re-export façade only; defines nothing, imports everything from `factory.py`.
- `factory.py` — single source of truth for type constants and dispatch logic. Contains all
  `ALLOWED_*` Literal aliases, `_ALLOWED_BACKBONE_VALUES` frozenset, `build_backbone`,
  `_build_transformer_backbone`, `_build_convnet_backbone`, and `grab_layers_sequential`.
- `vit.py` — `VisionEncoder` (generic HuggingFace ViT wrapper) + `load_vit_backbone_checkpoint`.
- `vit_dino.py` — `VisionEncoderDino` (DINOv2/v3 with patch-size re-interpolation and gated-repo
  auth handling).
- `vit_sam.py` — `VisionEncoderSam` (SAM ViT-B with pos-embed resize for arbitrary input sizes).
- `vit_sam2.py` — `VisionEncoderSam2` (SAM2 Hiera backbone; pos-embed interpolated internally).

**Type hierarchy**:
```
ALLOWED_BACKBONES = ALLOWED_CONVNET_BACKBONES | ALLOWED_TRANSFORMER_BACKBONES
ALLOWED_TRANSFORMER_BACKBONES_MULTIVIEW ⊂ ALLOWED_TRANSFORMER_BACKBONES
```
SAM and SAM2 backbones (`vitb_sam`, `vitb_sam2`, `vits_sam2`, `vitt_sam2`) are present in
`ALLOWED_TRANSFORMER_BACKBONES` but absent from `ALLOWED_TRANSFORMER_BACKBONES_MULTIVIEW`.
They are blocked at construction time in `HeatmapTrackerMultiviewTransformer` with a
`ValueError` because they are architecturally incompatible with the multiview cross-attention
block (no `embeddings` module, NHWC tensor layout).

**Adding a new backbone**: add its identifier to the appropriate `ALLOWED_*` constant(s) in
`factory.py`, add an `elif` branch in `_build_transformer_backbone` or `_build_convnet_backbone`,
and create a `vit_<name>.py` wrapper module if needed. The `_ALLOWED_BACKBONE_VALUES` frozenset
and `ALLOWED_BACKBONES` union update automatically.

**Lazy imports in `factory.py`**: all `lightning_pose` backbone wrapper classes are imported
inside the helper functions, not at module level. `factory.py` is loaded during
`backbones/__init__.py` initialization, so a top-level `lightning_pose` import there would
create a circular import.

### Multi-dataset training and fine-tuning (`docs/source/user_guide_advanced/multi_dataset_training.rst`)

Reference configs (the source of truth for option values; the docs do not repeat them) are in
`scripts/configs/mighty-mouse/`. All options are off by default, so stock runs are unchanged.

- All multi-dataset state lives in `data/corpus.py::Corpus`, built by `get_corpus` in
  `data/factory.py` and held as `dataset.corpus` (`None` = stock Lightning Pose; every dataset
  class has the attribute). The corpus owns the dataset registry, the per-example ids parsed from
  `labeled-data/<dataset>/<session>/<frame>`, the per-dataset augmentation pipelines
  (`imgaug_per_dataset_zoom`, built by `data/augmentations.py::get_imgaug_transforms_per_dataset`),
  the stratified split and the split manifest. Extend multi-dataset behavior there rather than
  adding attributes to datasets or data modules. `BaseDataModule` only delegates to it
  (`_split_indices`, `_setup_train_sampler`, `split_manifest`).
- `data.dataset_names` makes a corpus: every example then carries a `dataset_id`, the split is
  stratified, and `split_manifest.json` is written. Prediction on a CSV other than the training
  CSV clears it (`predict_on_label_csv`), since new CSVs need not follow the path layout.
- `training.sampling_temperature` installs `data/samplers.py::TemperatureSampler`; epochs then
  vary in length, so `train()` leaves `milestone_steps` unconverted and `base.py` applies them
  per optimizer step (otherwise they are converted to epoch milestones, the historical
  behavior). `ModelConfig._validate_sampling_temperature` enforces the requirements.
- Training-only flags (`imgaug_per_dataset_zoom`, `sampling_temperature`) are in
  `TRAINING_ONLY_OPTIONS`, like `imgaug_hflip`. All multi-dataset options are single-view only;
  `get_dataset` raises for multiview.
- `model.lora` (`models/backbones/lora.py`): `load_model_from_checkpoint` sets adapter tensors
  aside, rebuilds the adapters from the config and loads them, so a LoRA config must match the
  checkpoint's rank and targets.
- `training.teacher` (adaptation and distillation): the teacher is `models/teacher.py::Teacher`,
  a trained model loaded from its directory (`Teacher.from_dir`), independent of the student, so
  the two may differ in backbone. It is held only by the `callbacks.py::TeacherTargets` callback,
  never by the student (absent from `state_dict`, optimizer and DDP; checkpoints, inference and
  export never see it). On `on_train_batch_start` the callback runs the teacher on the batch's
  images and `teacher.py::mix_targets` rewrites `batch['heatmaps']` and adds
  `batch['heatmaps_weights']` (per (frame, keypoint)); `HeatmapTracker` just passes the weights on
  and `HeatmapLoss` multiplies by them, so neither knows where targets came from. Adaptation vs
  distillation is only `use_labels`. Student and teacher channels are matched by keypoint name
  (`Teacher.channel_map`), so a student with extra keypoints needs no student-side change. Keep
  the callback ahead of any callback that alters `batch['images']`; it applies the trainer's
  precision via `precision_plugin.forward_context()`. Single-view heatmap models only; not yet
  checked for multi-GPU.

### Dataset class hierarchy (`lightning_pose/data/datasets.py`)

Three dataset classes, with a clear inheritance structure; see module docstring.

**Adding an augmentation that affects keypoints**:

1. Add any per-sample state (e.g. `do_hflip`) at the top of each branch in `__getitem__`, not
   outside the branch, since the two paths are structurally independent.
2. Apply the augmentation *after* the imgaug pipeline so keypoints are already in resized
   coordinate space.
3. For context mode, generate any random decision once before the per-frame loop and reuse it for
   all frames so the same transform is applied consistently across the sequence.
4. Include the augmentation in `has_augmentation` and switch it off in `for_eval()` (on
   `BaseTrackingDataset`, and on `MultiviewHeatmapDataset` if it applies there). The data module
   only calls these two members, so it never needs to change for a new augmentation.
5. Do not add sentinel attributes to `MultiviewHeatmapDataset` for augmentations it does not
   support; reject the config in `get_dataset` instead.
6. **Also add the flag to `TRAINING_ONLY_OPTIONS`** (`lightning_pose/api/model_config.py`),
   mapping it to the value that switches it off. `cfg_for_prediction` applies that table, and
   `_build_datamodule_pred` and `predict_on_label_csv` both go through it. A training-only flag
   missing from the table remains active during prediction, causing randomly-augmented
   inference on labeled frames and silently wrong evaluation metrics. Do not clear flags by hand
   at call sites. `cfg_for_prediction` wraps its assignments in `open_dict`, which is required:
   `cfg` may be struct-mode (e.g. composed via `Model.from_dir2`'s `hydra_overrides`), and configs
   saved by older LP versions won't have your new flag as a key at all. The same applies anywhere
   else a new/renamed config key is merged or assigned onto a loaded model's `cfg` (see
   `predict_on_label_csv` and `predict_on_label_csv_multiview`, which wrap their
   `OmegaConf.merge(self.cfg, cfg_overrides)` calls the same way).

### Multiview camera parameter resolution

Camera calibration for multiview models can come from two sources. Any code that gates
behavior on "are camera params available" **must check the resolved state, not the raw
`cfg.data.camera_params_file` value** — checking the config flag alone misses auto-discovery
and has caused multiple silent bugs in the past (loss silently not added, wrong augmentation
pipeline, wrong 3D-augmentation branch, training data silently corrupted with no error).

**Two sources**:
1. Explicit CSV override: `cfg.data.camera_params_file` →
   `MultiviewHeatmapDataset._load_cam_params_from_csv`. Being phased out in favor of
   auto-discovery — removed from user-facing docs; do not document or recommend this path, and
   do not add new features that depend on it.
2. Auto-discovery: `MultiviewHeatmapDataset._discover_cam_params_from_image_paths`, triggered
   whenever `camera_params_file` is unset. Parses the session from the
   `labeled-data/<session>_<view>/` folder name (everything before the last `_`), then looks
   for `calibrations/<session>.toml`, falling back to `calibration.toml` at `root_directory`.
   **Partial coverage always raises**: if some sessions resolve a calibration file and others
   don't, this is treated as a data error (`ValueError`), never a warning — unlike "no
   calibration anywhere" (a legitimate, silent "3D not wanted" state), partial coverage has no
   legitimate use case and almost always means a session's calibration file is missing/misnamed.

**`has_calibration_files(root_directory)`** (`data/datasets.py`) is the pre-dataset-construction
check: `True` if `calibrations/` or `calibration.toml` exists at the project root. It has two
uses: (a) short-circuiting `_discover_cam_params_from_image_paths` so a `labeled-data/` folder
name that doesn't match `<session>_<view>` only raises when discovery is actually needed (i.e.
some calibration exists to discover), and (b) letting `data/factory.py` code decide "will camera
params resolve" before the dataset exists, without duplicating the discovery logic.

Once the dataset is constructed, the authoritative source of truth is
`dataset.cam_params_df is not None` (equivalently `cam_params_file_to_camgroup`) — populated by
either source, so downstream code never needs to know which one supplied it.

**Call sites that check resolved state instead of `cfg.data.camera_params_file` directly** (all
already fixed; new code touching this area must follow the same pattern):
- `data/factory.py::get_imgaug_transform` — promotes `training.imgaug: dlc` to the 3D-safe
  `dlc-mv` preset only when camera params resolve; checks `has_calibration_files(data_dir)`.
- `data/factory.py::get_dataset` — the `resize` flag (controls whether 3D augmentation runs
  during training vs. plain triangulation in `MultiviewHeatmapDataset.__getitem__`) checks
  `has_calibration_files(data_dir)`.
- `losses/factory.py::get_loss_factories` — gates `supervised_pairwise_projections` /
  `supervised_reprojection_heatmap_mse` on `data_module.dataset.cam_params_df is not None`.
- `api/model_config.py::ModelConfig._validate_model` (via the shared
  `_validate_camera_dependent_loss` helper) — asserts camera params actually resolve whenever
  either `supervised_reprojection_heatmap_mse` or `supervised_pairwise_projections` is
  configured with a `log_weight`, so a missing/broken calibration file fails loudly at
  validation instead of silently never adding the loss at train time. Adding a third
  camera-dependent loss should reuse this helper rather than duplicating its checks.

**`imgaug: dlc` → `dlc-mv` substitution is transient, never written back to `cfg`**: the saved
config always stores the literal string `'dlc'`, never `'dlc-mv'` — the swap happens inside
`get_imgaug_transform` on every call, using the config's `training.imgaug` value plus whichever
camera-param check above. Consequently `ModelConfig._validate_model` requires
`training.imgaug == 'dlc'` exactly when the reprojection loss is active; setting
`imgaug: dlc-mv` directly in a config will fail that validation even though it looks like the
"more correct" explicit choice — always configure `dlc` and let the substitution happen.

### DALI Pipeline (`lightning_pose/data/dali.py`)

**`PrepareDALI`** — two-phase construction:
- `__init__`: validates inputs and pre-computes pipe arguments for all four
  `{train,predict}×{base,context}` combinations. Raises early so invalid configs are caught
  before GPU allocation.
- `__call__`: builds and returns the GPU pipeline as a `LitDaliWrapper`.

**`LitDaliWrapper`** — wraps `DALIGenericIterator`; converts raw DALI batch dicts to
`(frames, transforms)` tensors expected by the model. Manages `_frame_idx`, a cursor into
`bbox_df` that advances by `seq_len` (base models) or `seq_len - 4` (context models, because
consecutive DALI windows overlap by 4 frames to share context).

### Bbox / Cropzoom (`docs/source/user_guide_advanced/cropzoom_pipeline.rst`)

**One rule for keypoints → boxes**: `usable_keypoints_to_bboxes` (`data/bboxes.py`) is the single
implementation behind both the offline `create_bbox` flow (`utils/cropzoom.py::_compute_bbox_df`)
and the online `KeypointBboxStage` (`pipelines/stages.py`), so the two cannot drift. A keypoint is
*usable* if its coordinates are finite and its confidence is at least `confidence_thresh` (default
0 = every finite keypoint). A frame is *valid* if it has enough usable keypoints: `MIN_ANCHORS`
(2) for `crop_ratio`, since a span needs two points, and 1 for a fixed `crop_size`, which only
needs a center (both capped by the number of anchors configured). Invalid frames get a
placeholder box that the caller replaces with a fallback:
- video frames (offline `_fill_invalid_bboxes(video_file=...)` and `KeypointBboxStage`): the
  previous frame's box, or the full frame before the first valid one;
- labeled frames (`_fill_invalid_bboxes(data_dir=...)`): the full frame of that image, with a
  warning listing the image paths (full-frame boxes can be far larger than typical crops).

Change the rule only in `usable_keypoints_to_bboxes`. The user-facing wording lives in one place,
`TOO_FEW_ANCHORS` in `cli/bbox_args.py` (a test checks it against `MIN_ANCHORS`); other
docstrings point at the function instead of restating the numbers. The `--confidence_thresh` and
`--detector_confidence_thresh` options are both built by `add_confidence_thresh_arg`, which
requires a value in [0, 1], so add any shared bbox CLI option to `cli/bbox_args.py` rather than
to the individual commands.

**CSV format**: columns `x`, `y`, `h`, `w` (top-left corner and size in pixels), one row per
frame. The index column is ignored on read.

**Naming convention**:
- Videos: `{video_stem}_bbox.csv` (one file per video)
- Labeled frames: `bbox.csv`

**Two prediction modes** (selected by whether `bbox_df` is passed to the video reader):
- *Standard*: frames are resized to `resize_dims` before being passed to the model.
- *Bbox-crop*: the reader delivers full-resolution frames, then each view is cropped and resized
  in PyTorch (`crop_views` in `lightning_pose/data/bboxes.py`) using per-frame rows from
  `bbox_df`. `resize_dims=None` in the DALI pipe dict for bbox predict entries; the pynvvc and
  opencv readers set `decode_resize_dims=None`.

**Multiview**: `bbox_df` is a `list[pd.DataFrame]`, one per view in `view_names` order, and each
view is cropped independently, so views may have different native resolutions. The CLI looks up
one `{video_stem}_bbox.csv` per view video. Models receive `bbox` of shape `(seq_len, 4 * V)`.

**All three readers** (`data/video/{dali,pynvvc,opencv}.py`) share the cropping, normalization
and batch-assembly code: `crop_views`/`as_bbox_df_list`/`full_frame_bbox` in `data/bboxes.py` and
`build_batch_dict`/`normalize_frames` in `data/video/utils.py`. The prediction-only readers
(pynvvc, opencv) subclass `PreparePredictBase`/`LitPredictWrapperBase` from that module and
implement only decoding.

**Data flow**: `litpose predict --bbox_dir` → `_predict_multi_type` →
`model.predict_on_video_file(bbox_file=...)` → `predict_video(bbox_file=...)` →
`build_video_reader(bbox_df=...)` → `Prepare{DALI,Pynvvc,OpenCV}` → wrapper
(`LitDaliWrapper._dali_output_to_tensors` / `LitPredictWrapperBase.__next__`) → `crop_views`.
The multiview path is the same via `predict_on_video_file_multiview(bbox_file_per_view=...)`.

### Per-keypoint visibility (`lightning_pose/data/`)

Label CSV files support an optional `visible` column after each `x, y` pair
(`x, y, visible, x, y, visible, …`), following the COCO keypoint convention:

| Value | Meaning | Heatmap target |
|-------|---------|----------------|
| 0 | not labeled | all-zeros (excluded from loss) |
| 1 | occluded | uniform (encourages low-confidence output) |
| 2 | visible | Gaussian (standard supervised target) |

**Detection**: inline in `parse_label_csv` — the `coords` header row is checked for a `visible`
entry. Only the `[0, 1, 2]` (DLC) header format is supported; all other formats are treated as
having no visibility column.

**Parsing** (`BaseTrackingDataset.__init__`): when detected, the raw CSV is reshaped to
`(N, K, 3)` and split into `self.keypoints (N, K, 2)` (x, y) and
`self.visibility (N, K)` `int64` tensor. When absent, `self.visibility = None`.

**Synthesis** (`HeatmapDataset.__init__`): when `self.visibility is None` after the base class
init, visibility is synthesized from NaN positions: NaN keypoints get `vis=1` (uniform) if the
`uniform_heatmaps_for_nan_keypoints` config flag is set, else `vis=0` (zero); valid keypoints
get `vis=2`. This ensures `self.visibility` is always populated before training.

**`BaseLabeledExampleDict`**: always contains a `visibility` key. When
`BaseTrackingDataset.visibility is None`, the value is an empty tensor
`torch.zeros(0, dtype=torch.long)` (sentinel that collates cleanly); otherwise a `(K,)` int64
tensor. `compute_heatmap` checks `numel() > 0` to distinguish the two cases.

**Heatmap generation** (`generate_heatmaps` in `lightning_pose/data/utils.py`): accepts an
optional `visibility: Int[Tensor, "batch K"]` parameter. The Gaussian computation and
normalization are unchanged; only the filler block at the end branches on visibility.
`visibility=None` → OOB/NaN keypoints produce zeros (safe for loss callers, which never pass
NaN-coordinate predictions).

**Propagation**: `HeatmapDataset.compute_heatmap` reads `example_dict["visibility"]` directly
(set by `BaseTrackingDataset.__getitem__`) and passes it to `generate_heatmaps`. No changes to
loss functions are needed — zero heatmaps are already filtered by `HeatmapLoss.remove_nans`,
and uniform heatmaps are already included.

**Warnings**: a `logger.warning` is emitted if vis=1 keypoints have non-NaN coordinates
(the visibility flag wins; coordinates are ignored).

**Validation**: raises `ValueError` if any visibility value is outside `{0, 1, 2}`.

### Post-training evaluation (`lightning_pose/train.py`)

After training, `train()` calls `_evaluate_on_training_dataset(model, suffix=...)` three times:

1. `suffix=None` — runs inference on the base training CSV (`data.csv_file`). Passes
   `add_train_val_test_set=True` so metrics are split by train/val/test set membership.
2. `suffix='_new'` — looks for `{csv_stem}_new.csv`; intended for OOD labeled frames added after
   training.
3. `suffix='_test'` — looks for `{csv_stem}_test.csv`; intended for a held-out test set.

Calls with a suffix are silently skipped when the suffixed file does not exist.

**Output**: prediction CSVs are written under `image_preds/{csv_filename}/predictions*.csv` by
`model.predict_on_label_csv`, then copied to `model_dir/predictions[_{view}][{metric_suffix}][{suffix}].csv`
for backward compatibility.

### Model API package (`lightning_pose/api/`)

**File split**: `model.py` and `model_runtime.py` split by concern, not by decoupling —
both still operate on the same `Model` instance state.

- `model.py` — `Model` construction (`from_dir`/`from_pretrained`/`from_dir2`/`__init__`), dir-path helpers, and
  the `predict_*` methods: *what* to run the model on.
- `model_runtime.py` — `_RuntimeMixin`, mixed into `Model`, owns *how* the model executes: eager
  checkpoint loading (`_load`, `load_model_from_checkpoint`), `compile()`, and ONNX/TensorRT
  export + runtime attachment (`export`, `_attach_onnx_runtime`, `_attach_tensorrt_runtime`).

`_RuntimeMixin` uses the same conditional-inheritance trick as
`lightning_pose.models.base.SemiSupervisedTrackerMixin`:
`class _RuntimeMixin(Model if TYPE_CHECKING else object)`. This gives the type checker
visibility into `Model`'s attributes (`model_dir`, `cfg`, `model`, `precision`, `_runtime`, ...)
without a real circular import at runtime — `model.py` imports `_RuntimeMixin`, so the reverse
can't be a real base class.

Unlike `SemiSupervisedTrackerMixin` (whose TYPE_CHECKING base, `BaseSupervisedTracker`, is a
distinct ancestor of the class it's mixed into), `_RuntimeMixin` is mixed into `Model` directly
with no class in between — so pyright sees `Model -> _RuntimeMixin -> Model` and flags it as a
cyclic class definition (`reportGeneralTypeIssues`). **Both** class statements that close the
cycle carry an inline `# pyright: ignore[reportGeneralTypeIssues]`: `_RuntimeMixin`'s own
definition in `model_runtime.py`, and `class Model(_RuntimeMixin)` in `model.py`. Which one
diagnoses the cycle is not stable — it depends on file traversal order (checking `model.py` +
`model_runtime.py` in isolation flags the former; a full `pyright` run over the whole package
flags the latter) — so both need the comment even though only one fires in a given run. Pyright
still resolves attributes against `Model` normally in both cases, since the TYPE_CHECKING base
is otherwise unchanged. If you copy this pattern for a new single-class mixin (one that's never
combined with any other class), you'll hit the same cycle and need the same two ignore comments.

**Adding a method**: put it in `model.py` if it decides *what* to run inference on (a new
`predict_*` variant); put it in `model_runtime.py` if it changes *how* the loaded model executes
(a new export target, a new compilation mode).

**Precision/runtime/reader type aliases live in `lightning_pose/utils/inference_types.py`**,
not in `api/model.py` or the CLI — `_Precision`, `_Runtime`, `_ExportRuntime`, `_Reader`, and
`_OnnxPrecision` are each defined exactly once there and imported everywhere else (`api/model.py`,
`api/model_runtime.py`, `cli/commands/predict.py`, `cli/commands/export.py`). The CLI derives its
argparse `choices=` tuples via `typing.get_args()` on the imported alias rather than
hand-duplicating a parallel tuple of strings.

### Path, label and video-file handling (`lightning_pose/io/`)

Shared path/file helpers live in the `io/` package, split by concern (`paths.py`, `labels.py`, `videos.py`). Use them instead of hand-rolling
`iterdir()`/`glob()`/suffix checks or `os.path` logic at call sites.

**`io/paths.py`** — general paths:
- `return_absolute_data_paths(data_cfg)` resolves `data.data_dir` / `data.video_dir`. It only
  asserts that `data_dir` exists; `video_dir` is returned unvalidated (or `None` if unset),
  because it is only needed for semi-supervised models.
- `resolve_path(path, root_directory)` resolves a path that is relative to a project root or
  absolute (root first, then cwd) and raises `FileNotFoundError` listing both locations. Use it for
  label CSVs and bbox files. Calibration files are always root-relative, so they do not use it.
- `get_context_img_paths`.

**`io/labels.py`** — label files: `parse_label_csv`, `get_keypoint_names`, `fix_empty_first_row`.

**`models/checkpoint.py`** — finding, reading and loading model weights (`.ckpt` or the Hub's
`.safetensors`). Both loaders (`get_model`'s `model.checkpoint` and
`load_model_from_checkpoint`) go through it: `resolve` is the one rule for "which file", and
`load_into` the one partial-load policy. It imports no model code, so model modules can import it.

**`models/hub.py`** — the registry of models published on the Hugging Face Hub. `MODELS` holds
canonical names (`<model>-<version>-<size>`, one repo each under `paninski-lab/`) and `ALIASES`
the moving names that point at them (`mightymouse`); an alias never points at another alias.
`litpose predict <name>` resolves it, downloads with `hub.download`, and requires `--output-dir`
because the cache is never written to. To publish: `checkpoint.export_safetensors(...,
backbone_config=get_backbone_config(arch))`, upload the directory, add the name here. The
backbone config matters: DINOv3 is gated on the Hub, and with `backbone_config.json` next to the
weights the model builds without that download.

**`io/images.py`** — the image counterpart of `io/videos.py`: `IMAGE_SUFFIXES` (`.png`, `.jpg`,
`.jpeg`, case-insensitive) via `is_image_file` / `list_image_files`, the one place directories
are scanned for images. `Model.predict_on_images` (single-view only) predicts on a file or
directory of images with no labels by writing a temporary all-NaN label CSV and going through
`predict_on_label_csv`, so batching, preprocessing and output format are the labeled-CSV ones; it
writes `image_preds/<dirname | image_filename>/predictions.csv` (`Model.image_preds_dir_for`
names that directory, for both the method and the CLI's `--skip_existing` check). Context models
need a frame number in every filename (neighbors are found by it; missing ones fall back to the
image itself). No labeled images are written for raw images.

**`io/videos.py`** — everything about finding and validating videos. The module docstring
groups the functions; the rules that matter when adding code:
- **One definition of "a video file"**: `VIDEO_SUFFIXES` (currently `.mp4` only, compared
  case-insensitively) via `is_video_file` / `list_video_files`. Widening supported formats should
  be a change to that constant, not to individual call sites. `list_video_files` is the one place
  directories are scanned.
- **Guards**: `has_videos` (bool) and `require_videos` (raises a descriptive
  `FileNotFoundError`). Semi-supervised training calls `require_videos` in
  `data/factory.py::get_data_module`; supervised training must never require a video directory.
  Post-training video prediction in `train.py` skips quietly when `has_videos` is false.
- **One view-matching rule**: `filename_matches_view` (view name as a token delimited by
  non-alphanumeric characters, so `cam1` does not match `sess_cam10.mp4`). All multiview filename
  parsing (`extract_view_name_from_video`, `extract_session_name_from_video`,
  `match_videos_to_views`, `group_videos_by_session`) goes through it; do not add substring or ad hoc
  regex matching.
- **One grouping function, with a `strict` flag**: `group_videos_by_session(paths, view_names,
  strict=False)` returns **sessions x views**. Lenient (default) skips sessions that are missing a
  view and videos that match no view, and logs a warning naming each; strict raises `ValueError`.
  Used lenient by `litpose predict` and post-training test-video prediction (one bad session must
  not stop the rest); used strict by `get_videos_in_dir(view_names=...)` for semi-supervised
  training, which also transposes to **views x sessions**, the only layout the DALI readers want.
- `normalize_video_paths` turns a file, list, or directory into a validated list and raises
  `ValueError` naming any file with an unsupported suffix.
- **Output filename conventions live in one place**, so writers and `--skip_existing` checks
  cannot drift: per-video outputs are `prediction_csv_name(video)` (`<stem>.csv`),
  `bbox_csv_name(video)` (`<stem>_bbox.csv`, suffix `BBOX_CSV_SUFFIX`) and
  `labeled_video_name(video)` (`<stem>_labeled.mp4`) in `io/videos.py`; per-label-CSV outputs are
  `PREDICTIONS_CSV_NAME` and `BBOX_CSV_NAME` in `io/paths.py`. Never build these names with f-strings
  at a call site.
- `data/video/utils.py::require_video_files` is the reader-side check that every path is an
  existing file; it is separate because it runs on already-resolved paths inside the readers.

The package otherwise uses `pathlib.Path` rather than `os.path` (the exceptions are `os.chdir`,
`os.environ`/`os.getenv`, and `shutil`, which have no pathlib equivalent).
