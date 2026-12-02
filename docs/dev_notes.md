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
