# Developer notes

Design ideas and open questions that are not ready to implement. Not user documentation (see
`docs/source/`) and not an architecture reference (see `CLAUDE.md`).

## Anchor teacher (`model.anchor`)

### Where it stands

`lightning_pose/models/teacher.py::AnchorTeacher` holds the frozen copy of the starting model
that anchored fine-tuning distills from. It is deliberately **not a submodule** of the student:

- `AnchorTeacher.from_model(model)` deep-copies the model with `loss_factory` /
  `loss_factory_unsup` detached (they hold the data module and, for semi-supervised models, a
  DALI pipeline that cannot be copied), freezes it and sets it to eval.
- `attach(student)` stores it with `object.__setattr__`, so it is absent from `state_dict`
  (checkpoints), `parameters()` (optimizer), `.train()` / `.eval()` propagation and DDP.
- `HeatmapTracker.get_loss_inputs_labeled` calls `AnchorTeacher.of(self)` and, if present, puts
  `heatmaps_teacher` in the output dict; `AnchorHeatmapLoss` consumes it.

This contained the hack in one documented place without changing behavior. It is not the
tidiest design, for these reasons:

- The student still knows teachers exist: `HeatmapTracker` imports `AnchorTeacher`, and the
  output dict has an optional `heatmaps_teacher` key (`_AnchorTeacherOutputField` in
  `models/datatypes.py`).
- The teacher moves to the batch's device lazily inside the forward path, because
  `student.to(device)` never reaches it.
- **Not checked for multi-GPU (DDP) training or ONNX / TensorRT export.** The teacher sits
  outside the module tree, so neither wrapper knows about it. With DDP each rank would hold its
  own copy; whether Lightning moves or wraps it correctly is untested.
- The loss supports unlabeled batches (`heatmaps_targ=None` anchors every eligible channel, "the
  self-training use of the loss"), but as far as I saw the teacher is only run in the labeled
  path. The `model.anchor.mode` key that an earlier log line printed was never read anywhere and
  has been dropped; if an unlabeled mode is wanted it needs to be designed, not revived.

### Alternatives considered

1. **Current: documented `object.__setattr__` attach (done).** Minimal change, behavior
   identical.
2. **Register the teacher as a submodule with non-persistent state.** Cleaner in that
   `.to()` / device moves would work, but its parameters would then appear in `parameters()` and
   DDP's gradient bucket, so each would need excluding. `register_buffer(persistent=False)` only
   covers buffers, not parameters. Needs a check of how Lightning and DDP treat frozen
   `requires_grad=False` parameters (DDP errors on unused parameters unless configured).
   Probably more fragile than it looks.
3. **Take the teacher out of the model: a Lightning callback.** Sketch:
   - `AnchorTeacherCallback(teacher)` owns the `AnchorTeacher`, places it on
     `trainer.strategy.root_device` in `setup()` (once, not per batch), and in
     `on_train_batch_start` (and the validation equivalent) writes
     `batch['heatmaps_teacher'] = teacher(batch['images'])`.
   - The model no longer imports the teacher, and `heatmaps_teacher` moves from model *outputs*
     to the *batch*.
   - Consequences to work out: the loss factory passes model outputs to losses (see
     `get_loss_inputs_labeled`), so `heatmaps_teacher` would have to be forwarded from the batch
     there; the batch TypedDicts get the optional key instead of the output dicts; the
     callback must be added in `train.py` only when `model.anchor` is set, and
     `load_model_from_checkpoint` / prediction would never build a teacher (which is already
     true, since the teacher is attached only in `get_model` with a `data_module`).
   - Likely multi-GPU story: a callback runs per rank on that rank's batch, so each rank holds
     one teacher on its own device with no wrapping. That is the main reason to prefer this over
     option 2, but it has not been tried.

### Suggested order if we return to it

1. Write a 2-GPU smoke test of the current design first (does anchored fine-tuning run under
   DDP, and does the teacher end up on the right device on each rank?). If it works, the design
   above is acceptable and option 3 is only a tidiness refactor.
2. If it does not, implement option 3 and add the same test.
3. Separately decide whether an unlabeled/self-training anchor mode is wanted; if so it needs a
   teacher call in `get_loss_inputs_unlabeled` (or, with option 3, in the unlabeled batch hook).
4. Check ONNX / TensorRT export: the exported graph should contain only the student. The teacher
   is not in the module tree, so it should be, but this is untested.

## Consolidating scattered logic

Goal: logic for like objects or processes lives in one place; *usage* can be spread around the
repo. Candidates found by grepping, not yet implemented, ordered by payoff. Nothing here has been
run; the first two likely contain real bugs, flagged below. Items that were already done this way
(the `Corpus`, `AnchorTeacher`, `cfg_for_prediction`) are the model to follow.

### 1. Checkpoint finding and loading

Two different rules answer "which `.ckpt`?":

- `utils/io.py::ckpt_path_from_base_path` takes the latest `version_N`, prefers `-best.ckpt`, and
  breaks ties by step count.
- `models/factory.py` (the `model.checkpoint` block, `sorted(Path(ckpt).rglob('*.ckpt'))[0]`)
  handles a *directory* checkpoint alphabetically, so it can pick an older version or a
  non-best file. This is the entry point for fine-tuning.

The `torch.load` try / fall back to `weights_only=False` / extract `state_dict` sequence is also
duplicated: once in `models/factory.py` and once in `api/model_runtime.py::
load_model_from_checkpoint`, where it sits next to the legacy upsampling-key remap and the LoRA
tensor split.

Idea: one module that owns all of this, with both call sites using it:

- `resolve(path_or_dir)`: the single selection rule (`ckpt_path_from_base_path`'s).
- `load(path)`: the `weights_only` fallback and `state_dict` extraction.
- `remap_legacy_keys(state_dict)`.
- `load_into(model, ...)`: the partial-load policy that currently lives inline in
  `models/factory.py` (warn on missing/unexpected keys, raise under `model.anchor`, backbone-only
  fallback on shape mismatch), so training and `Model.from_dir` cannot drift apart.

Probably fixes a real bug (directory checkpoint picks the wrong file), not just style.

Where it lives: this is model semantics, not file IO. The rules change whenever the model gains
something (LoRA and the anchor both did), so the module belongs next to the models
(`models/checkpoint.py`, or `utils/checkpoint.py`) rather than in an `io/` package. Worth doing
before or right after the multi-dataset PR merges: it is small.

#### Separate follow-up: an `io/` package

`utils/io.py` (459 lines) mixes three concerns (checkpoint path finding, label CSV parsing, path
resolution), and `utils/io_video.py` is another 459. A package such as `io/{labels,paths,video}.py`
would be cleaner, with checkpoint code leaving `io.py` for the module above. Not yet done because:

- Churn: about 55 import sites in the source and 18 in the tests, and users' scripts or the docs
  may import `lightning_pose.utils.io` / `io_video` directly.
- It should be its own mechanical PR after the multi-dataset PR merges (a move on top of this PR
  would make review and conflicts worse), keeping thin re-export shims at the old paths for a
  release.
- Naming: a package called `io` reads next to the stdlib `io` (fine with absolute imports, but
  confusing); consider keeping it under `utils/` or `data/io`.

### 2. Optimizer param groups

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

### 3. Model-type predicates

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
