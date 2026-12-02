.. _multi_dataset_training:

#######################################
Multi-dataset training and fine-tuning
#######################################

Options for training one model on a corpus merged from several labeled datasets (one canonical
keypoint list, each source labeling a subset of it) and for fine-tuning such a model on a new
dataset. Every option is off by default; a config without them trains exactly as stock
Lightning Pose.

Multi-dataset corpus
====================

The merged CSV lists images as ``labeled-data/<dataset>/<session>/<frame>``.

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - key
     - default
     - what it does
   * - ``data.dataset_names``
     - ``null``
     - Ordered list of source datasets. Every image path must name one of them; each example
       gets its dataset id (index in this list). Enables the stratified split: train/val/test
       proportions are applied within every source dataset, and the split is saved to
       ``split_manifest.json`` in the model directory.
   * - ``training.sampling_temperature``
     - ``null``
     - With ``> 1``, a sampler sets each dataset's share of supervision proportional to
       ``(frames x mean labeled keypoints per frame)^(1/T)``; ``'inf'`` gives every dataset
       the same share. ``null`` or ``1`` keeps the stock shuffled loader. Needs
       ``data.dataset_names``; supervised models only. Epoch length then varies, so use
       step-based schedules (below).
   * - ``training.rng_seed_data_pt``
     - ``0``
     - Seed of the train/val/test split, the temperature sampler's draw order, and the
       augmentations. The same merged CSV and seed always give the same split, so changing the
       seed gives a different split as well as a different sampling order. The model directory's
       ``split_manifest.json`` records the seed (``torch_seed``) and the image names of each split,
       so you can check that a new run reproduces an earlier split.
   * - ``training.imgaug_per_dataset_zoom``
     - ``null``
     - ``{dataset: upper}`` or ``{dataset: [lower, upper]}``: that dataset gets its own copy of
       the augmentation pipeline with its own ``CropAndPad`` percent range (negative = zoom
       in, positive = zoom out); other datasets use the global pipeline. Needs
       ``data.dataset_names``; single-view models. Not applied to val/test or prediction.

Model and optimization
======================

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - key
     - default
     - what it does
   * - ``model.head``
     - ``heatmap_cnn``
     - ``heatmap_cnn_nonlinear`` gives the heatmap model a nonlinear head: the last transposed
       convolution outputs 256 channels, then LayerNorm -> ReLU -> 1x1 convolution to one
       channel per keypoint. ``heatmap_cnn`` is the stock linear head.
   * - ``training.lr_scheduler_params.multisteplr.milestone_steps``
     - (unset)
     - Learning-rate milestones in optimizer steps. With ``training.sampling_temperature``
       the epoch length varies, so the milestones are applied at those exact steps. Without a
       sampler they are converted to epochs (rounded up to whole epochs) when training starts.
       Explicit epoch ``milestones`` always keep their epoch behaviour.
   * - ``training.unfreezing_ramp``
     - ``geometric``
     - How the backbone learning rate rises from 10 % to 100 % after ``training.unfreezing_step``.
       ``geometric`` (stock) multiplies it by 1.5 every step, reaching the full rate about 6
       steps after unfreezing, which can make ViT-B runs collapse at that step. ``linear`` raises
       it evenly over ``training.unfreezing_ramp_steps`` steps; it needs ``unfreezing_step``.
   * - ``training.unfreezing_ramp_steps``
     - ``null``
     - Length of the linear ramp in steps. Required with ``unfreezing_ramp: linear`` and not
       allowed with ``geometric``.
   * - ``training.gradient_clip_val``
     - ``null``
     - Clip the global gradient norm to this value.

Fine-tuning a trained model
===========================

Both options assume ``model.checkpoint`` points at the model being fine-tuned.

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - key
     - default
     - what it does
   * - ``model.lora``
     - ``null``
     - ``{rank: 16, alpha: 2*rank, targets: [q_proj, k_proj, v_proj, o_proj, up_proj,
       down_proj], lr: null}``: freeze the backbone and train low-rank adapters on the named
       linear layers (zero-initialised, so training starts from the loaded model). The
       adapters are trained from the first step at ``lr`` (default: the global rate). Saved
       checkpoints contain the adapters and reload with the same block.
   * - ``model.anchor``
     - ``null``
     - ``{weight: 1.0, keypoints: null}``: keep the keypoints the new dataset
       does not label close to the original model. Adds an MSE between the heatmaps of the
       model being trained and those of a frozen copy of ``model.checkpoint``, on channels
       without a label in the frame, restricted to ``keypoints`` if given. Each term is weighted
       by the frozen model's heatmap peak, so channels it cannot see contribute little. Labeled
       frames; single-view heatmap models.

Evaluating on held-out test sets
================================

With the usual ``train_prob`` and ``val_prob`` the split has no test frames, so the
``predictions.csv`` in the model directory only covers training and validation frames. Keep each
dataset's held-out test frames in their own CSV (same image-path convention) and predict on them
after training:

.. code-block:: python

   from pathlib import Path

   from lightning_pose.api import Model

   model = Model.from_dir("path/to/model_dir")
   for name in dataset_names:
       result = model.predict_on_label_csv(
           csv_file=f"{data_dir}/CollectedData_{name}_test.csv",
           data_dir=data_dir,
           compute_metrics=False,
       )
       out_dir = Path(model_dir) / "eval" / name
       out_dir.mkdir(parents=True, exist_ok=True)
       result.predictions.to_csv(out_dir / "predictions.csv")

Score each dataset on the keypoints it labels only; the model outputs every keypoint in the
canonical list, and those the dataset does not label have no ground truth.

Example configs
===============

Complete, working configs for the head-fixed mouse model (ViT-B DINOv3 at 384 px) live in
`scripts/configs/mighty-mouse/ <https://github.com/paninski-lab/lightning-pose/tree/main/scripts/configs/mighty-mouse>`_:

* ``config_mighty-mouse.yaml``: train the base model on a corpus merged from 14 datasets
  (stratified split, temperature sampling, per-dataset zoom, nonlinear head, unfreeze warm-up).
* ``config_mighty-mouse_finetune.yaml``: fine-tune that model on a new dataset with LoRA and the
  anchor loss.

These files are the reference for every option above, including values; edit the paths
(``data.data_dir``, ``data.csv_file``, ``model.checkpoint``) before use.
