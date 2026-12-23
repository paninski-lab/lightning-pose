.. _mighty_mouse:

Mighty Mouse
============

Mighty Mouse is a general-purpose, pre-trained pose estimation model for mice. It tracks 42
keypoints on the face, ears, whisker pad, tongue and forelimbs (paws and digits) from a single
camera view, and is trained on labeled frames pooled from 14 datasets recorded in different labs,
setups and views. You can run it directly on your own videos, with no labeling or training, or
use it as the starting point for adapting to your own data.

.. note::

  The model is described in the preprint `Mighty Mouse: a pose foundation model for head-fixed
  mice that adapts without forgetting
  <https://www.biorxiv.org/content/10.64898/2026.12.09.772775v1>`_.

**On this page:**

.. contents::
   :local:
   :depth: 1
   :backlinks: none

Run inference
-------------

.. code-block:: shell

    litpose predict mightymouse <video_file> --output-dir <output_dir>

The model is downloaded from the `Hugging Face Hub <https://huggingface.co/paninski-lab>`_ the
first time it is used and cached, so later runs work offline. Downloading it does not need any
Hugging Face account or access request. ``--output-dir`` is required: it is where the predictions
are written, since the downloaded files are never written to. Predictions are saved as
``<output_dir>/<model_name>/video_preds/<video_filename>.csv``, where ``<model_name>`` is the
full name the model resolved to (for ``mightymouse``, currently ``mightymouse-v14-base``), so
the folder records which version made them. They are in the same format as for models you train
yourself; see the :ref:`inference guide <inference>` and the :ref:`CLI reference <cli-predict>` for
the other options, and for how to read the output.

Videos must be mp4 files that use the h.264 codec; see the :ref:`FAQs <faq_video_formats>`.

Model names
~~~~~~~~~~~

``mightymouse`` always names the currently recommended version, and which version that is can
change between Lightning Pose releases. To use one model for good, pin it by its full name:

.. list-table::
   :header-rows: 1

   * - Name
     - Model
   * - ``mightymouse-v14-base``
     - the v14 base model; this is what ``mightymouse`` and ``mightymouse-base`` currently
       name
   * - ``mightymouse-v14-small``
     - the v14 small model (ViT-S backbone, about a quarter of the size of base); this is what
       ``mightymouse-small`` currently names

The last part of the name is the model size.

Use it in Python
----------------

To build Mighty Mouse into your own pipeline, load it with
:meth:`~lightning_pose.api.Model.from_pretrained`:

.. code-block:: python

    from lightning_pose.api import Model

    model = Model.from_pretrained("mightymouse", output_dir="predictions")

    # one frame at a time, no files written
    result = model.predict_frame(frame_rgb)  # (H, W, 3) uint8 RGB array
    result["keypoints"]    # (42, 2): x, y in the frame's coordinates
    result["confidence"]   # (42,)

    # or a whole video, written to predictions/mightymouse-v14-base/video_preds/
    model.predict_on_video_file("video.mp4")

``predict_frame`` needs no ``output_dir``; without one, ``from_pretrained`` warns, and methods
that write files raise unless they are given an ``output_dir`` of their own (used as given, with
no model name added). The numbers from
``predict_frame`` differ slightly from those of ``predict_on_video_file``, which reads video
differently, so do not mix the two in quantitative analysis.

Model details
-------------

* **Architecture:** a DINOv3 ViT-B backbone with a heatmap head, on 384 x 384 inputs.
* **Keypoints:** 42; the names are listed in the model's ``config.yaml``.
* **Best suited to:** head-fixed mice filmed from the side or the front of the face.
  Expect lower accuracy on freely moving animals, other species, or camera views that differ
  a lot from the training datasets.
* **License:** the weights are released under
  `CC BY-NC 4.0 <https://creativecommons.org/licenses/by-nc/4.0/>`_ (non-commercial use). The
  DINOv3 license also applies to the DINOv3-derived parts of the model.
  Both are included in the model's Hugging Face repository.

Fine-tune on your own labels
----------------------------

Information on adapting Mighty Mouse to new labeled data is coming soon.
