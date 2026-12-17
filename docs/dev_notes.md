# Developer notes

Design ideas and open questions that are not ready to implement. Not user documentation (see
`docs/source/`) and not an architecture reference (see `CLAUDE.md`).

## Teacher (`training.teacher`): next steps

`models/teacher.py::Teacher` and `callbacks.py::TeacherTargets` are described in `CLAUDE.md`.
Two extensions are designed for but not built.

### Hub names as a teacher source

Today `training.teacher.model_dir` must be a trained model directory (`config.yaml` plus weights).
`Teacher.from_dir` goes through `Model.from_dir`, and `hub.download(name)` already returns a
directory with that layout (`Model.from_pretrained` uses it), so the plumbing is small:

- Accept `training.teacher.name` (a `hub.known_names()` entry) as an alternative to `model_dir`,
  mutually exclusive, and resolve it to a directory in `get_teacher_callback`.
- Aliases move between releases (`mightymouse`). Log, and ideally write back to the saved
  config, `hub.canonical_name(name)`, otherwise a run cannot be reproduced.
- DINOv3 is gated; `backbone_config.json` next to the weights lets the teacher build without
  that download, but check it end to end from a clean cache.
- Under multi-GPU each rank would call `download` at once. Download on rank zero first (or in
  `train()` before the trainer starts) and let the others read the cache.
- The downloaded directory is read-only; `Teacher.from_dir` only reads it, but verify nothing
  in `Model.from_dir` / `_load` writes there.

### Student with extra keypoints (superset of the teacher's)

Already works on the target side: `Teacher.channel_map` matches by name, and `mix_targets`
leaves channels the teacher lacks on their labels (zero heatmap where unlabeled, which
`HeatmapLoss.valid_mask` drops). Covered by `test_channel_map_student_superset_skips_new_keypoints`
and `test_mix_targets_leaves_channels_the_teacher_lacks`. Not done:

- **Starting weights.** `model.checkpoint` with a larger head is a shape mismatch, so
  `checkpoint.load_into` falls back to backbone only and the head starts untrained, losing what
  the base model learned for the shared keypoints. A by-name partial head load is needed (the
  checkpoint's keypoint names come from its `config.yaml`; `load_into` would take an
  `idx_student` / `idx_checkpoint` pair like `channel_map`). Whether it is a clean slice depends
  on the head:
  - `heatmap_cnn_nonlinear`: the upsampling stack ends in a fixed `hidden_channels` and a 1x1
    readout conv to `out_channels`, so copying the readout rows (weight and bias) of the shared
    keypoints is exact. New rows keep their fresh initialization.
  - `heatmap_cnn` (linear): with more than one deconv layer the intermediate layers also have
    `out_channels` channels (`deconv_out_channels` defaults to it), so channels are entangled
    across layers and there is no exact slice. Either restrict this to the nonlinear head or
    set `deconv_out_channels` explicitly so the final layer is the only one that changes.
- **Config.** The fine-tuning guide requires `data.keypoint_names` to be the base model's list;
  that restriction (and `data.num_keypoints`) would be lifted, with a check that the label CSV
  and `keypoint_names` agree.
- **Evaluation.** Validation uses labels only, so new keypoints are scored and the old ones
  only where the dataset labels them; nothing to change, but the docs' advice to score on the
  labeled keypoints applies to both sets.
- **LoRA** is unaffected (backbone only), but the adapters and the new rows train together from
  step 0, so the head learning rate for new rows may want to be higher than for copied ones.

### Smaller open items

- Multi-GPU (DDP) and ONNX / TensorRT export are unchecked. A 2-GPU smoke test should confirm
  each rank holds its own teacher on its own device (`TeacherTargets.setup` moves it to
  `pl_module.device`). Export should contain only the student, since the teacher never
  enters the module tree.
- Semi-supervised batches are handled (`batch['labeled']` is rewritten), but unlabeled video
  batches get no teacher targets; teacher labels on unlabeled frames would need the callback to
  also rewrite `batch['unlabeled']` and a loss that consumes them.
- Blending labels and teacher (`alpha * labels + (1 - alpha) * teacher`) is exact for MSE and KL
  by averaging the targets, so it fits in `mix_targets` with no loss change.

## Consolidating scattered logic

Goal: logic for like objects or processes lives in one place; *usage* can be spread around the
repo. Candidates found by grepping, not yet implemented, ordered by payoff. Nothing here has been
run; suspected bugs are flagged below. Items that were already done this way
(the `Corpus`, `Teacher`, `cfg_for_prediction`) are the model to follow.

### 1. Optimizer param groups

All four trackers (`regression_tracker.py`, `heatmap_tracker.py`, `heatmap_tracker_mhcrnn.py`,
`heatmap_tracker_multiview.py`) hand-build `[{backbone, lr: 0, name}, {head, name}]`.
`UnfreezeBackbone` (`callbacks.py`) depends on that layout by index (`param_groups[0]` is the
backbone, `[1]` the head, enforced with an `assert` on the name).

LoRA made this worse: `lora_parameters` and `lora_lr` are used only in `HeatmapTracker`, which
adds a third `lora` group. But `models/factory.py` applies `model.lora` to any model type and no
validation (in `ModelConfig`) restricts it to heatmap models. On the other three trackers the
adapters would stay in the lr-0 backbone group. **Suspected bug, not run**: confirm with
`model.lora` on a regression or multiview model before relying on it.

Idea: `build_param_groups(backbone, head, lora_lr=None)` in `models/base.py` owning the group
names and order, plus named constants the callback reads; the callback then looks groups up by
name, not by index. Separately decide whether `model.lora` should be validated against model
types that do not support it.

### 2. Model-type predicates

`heatmap_mhcrnn` stands in for "uses temporal context" in at least 8 places: `utils/
predictions.py` (3), `data/factory.py` (3), `pipelines/cropzoom.py` (via `_CONTEXT_MODEL_TYPES`,
a half-finished attempt, used once) and `utils/recommender.py`. String probes such as
`model_type.find('heatmap')` / `.find('multiview')` appear in `data/factory.py` and
`losses/factory.py` (3), and `== 'heatmap_multiview_transformer'` in `callbacks.py` and
`model_config.py`.

"Multi-view data" is tested by hand in 5 places (`view_names` set and `len(view_names) > 1`:
`data/factory.py` (2), `utils/predictions.py`, `losses/factory.py` (2)) although
`ModelConfig.is_multi_view()` exists; the lower layers take a raw `cfg`, not a `ModelConfig`.

Idea: a small `models/model_types.py` of pure predicates working on a string or a `cfg`
(`is_heatmap`, `uses_context`, `is_multiview_model`, `is_multiview_data(cfg)`), and make
`ModelConfig` delegate to them. Keep "multi-view model type" and "multi-view data" as distinct
predicates; they are different questions that the current string probes blur.
