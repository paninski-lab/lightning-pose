.. _os_comparison:

====================================
Feature support by operating system
====================================

This page compares Lightning Pose and the app on Windows (native), macOS, and Linux / WSL2.
To install, see the :doc:`installation guide <installation_guide>`.

* ✅ **Yes**: ran in our tests. On Linux / WSL2, rows not retested for this page (see
  `What was tested`_) mean supported.
* 🟡 **CPU**: ran in our tests, on the CPU only.
* ⚠️ **Limited**: works in part, or needs a workaround; see the notes.
* ❌ **No**: does not work. Hover over it to see why.
* ❓ **Not tested**: may work, but we have not tried it.

The Windows and Linux / WSL2 columns assume an NVIDIA GPU. Without one, Lightning Pose uses the CPU,
and semi-supervised training is not available: it needs NVIDIA DALI, a library that loads video on
the GPU and is available only for Linux on x86_64.

On macOS, Lightning Pose runs on the CPU, also on Apple Silicon: it does not use the Apple GPU
(MPS), even when PyTorch reports that MPS is available.

-----------------
Lightning Pose
-----------------

.. list-table::
   :widths: 40 20 20 20
   :header-rows: 1

   * - Feature
     - Linux / WSL2
     - macOS
     - Windows
   * - Hardware used
     - NVIDIA GPU
     - CPU
     - NVIDIA GPU
   * - Supervised: heatmap, regression, context
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Supervised: ViT, single view
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Supervised: multiview transformer
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Semi-supervised training [1]_
     - ✅ Yes
     - ❌ :abbr:`No (Requires an NVIDIA GPU and NVIDIA DALI, which are not available on macOS)`
     - ❌ :abbr:`No (Requires NVIDIA DALI, which is not available for Windows)`
   * - Multi-dataset training and fine-tuning [12]_
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Prediction on videos [13]_
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Prediction on a label file, single view [13]_
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Prediction with ``--precision bf16`` [2]_
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Video reader: OpenCV
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - Video reader: DALI
     - ✅ Yes
     - ❌ :abbr:`No (NVIDIA DALI is not available for macOS)`
     - ❌ :abbr:`No (NVIDIA DALI is not available for Windows)`
   * - Video reader: PyNvVideoCodec [11]_
     - ✅ Yes
     - ❌ :abbr:`No (Requires an NVIDIA GPU)`
     - ✅ Yes
   * - ``create_bbox``, ``smooth_bbox``, ``remap``
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - ``crop``
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - ``recommend`` [3]_
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - ``export`` to ONNX [4]_
     - ⚠️ Limited
     - ⚠️ Limited
     - ⚠️ Limited
   * - ``export`` to TensorRT
     - ✅ Yes
     - ❌ :abbr:`No (Requires an NVIDIA GPU)`
     - ❓ Not tested
   * - ``convert`` [7]_
     - ⚠️ Limited
     - ⚠️ Limited
     - ⚠️ Limited

-------------------
Lightning Pose App
-------------------

.. list-table::
   :widths: 40 20 20 20
   :header-rows: 1

   * - Feature
     - Linux / WSL2
     - macOS
     - Windows
   * - Create projects, extract frames, save labels
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - Upload videos
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - File Manager [5]_
     - ✅ Yes
     - ✅ Yes
     - ⚠️ Limited
   * - Supervised training [8]_
     - ✅ Yes
     - 🟡 CPU
     - ⚠️ Limited
   * - Semi-supervised training [1]_
     - ✅ Yes
     - ❌ :abbr:`No (Requires an NVIDIA GPU and NVIDIA DALI, which are not available on macOS)`
     - ❌ :abbr:`No (Requires NVIDIA DALI, which is not available for Windows)`
   * - Inference [6]_ [8]_ [9]_
     - ✅ Yes
     - 🟡 CPU
     - ⚠️ Limited
   * - Play videos in the Viewer [10]_
     - ✅ Yes
     - ✅ Yes
     - ✅ Yes
   * - Show predictions in the Viewer [5]_ [10]_
     - ✅ Yes
     - ✅ Yes
     - ❌ :abbr:`No (The app does not handle Windows paths correctly, so the Viewer does not find the predictions)`
   * - EKS (Ensemble Kalman Smoother) [8]_
     - ✅ Yes
     - ✅ Yes
     - ⚠️ Limited
   * - EKS with calibration (3D) [8]_
     - ✅ Yes
     - ✅ Yes
     - ⚠️ Limited
   * - Refine calibration (bundle adjustment)
     - ✅ Yes
     - ❓ Not tested
     - ❌ :abbr:`No (Fails with a permission error on Windows; issue 218 in the app repository)`

------
Notes
------

.. [1] Requires an NVIDIA GPU and NVIDIA DALI, which is only available for Linux x86_64.
   Lightning Pose stops with an error on other systems.
.. [2] On the CPU, predictions in bf16 differ slightly from fp32 (under 1 pixel on average, more for
   a few keypoints; `issue 527 <https://github.com/paninski-lab/lightning-pose/issues/527>`_), and
   on Linux / WSL2 they took about 27 times longer than fp32. On the CPU, use fp32. On the GPU,
   bf16 ran on Linux / WSL2 and Windows.
.. [3] With an NVIDIA GPU and NVIDIA DALI, ``recommend`` suggests semi-supervised losses. Without
   either, it sets losses_to_use (the semi-supervised losses to train with) to an empty list and
   says why. Ran on all three systems, with and without a GPU on Linux / WSL2 and Windows.
.. [4] Export needs the onnx and onnxscript packages, and running the exported model needs
   onnxruntime or onnxruntime-gpu (see the :doc:`installation guide <installation_guide>`);
   without them, export stops with an error that names the missing package. On all three systems,
   heatmap and ViT models exported as fp32 predicted at batch sizes 1 and 8 (on the GPU on
   Linux / WSL2 and Windows, on the CPU on macOS and Windows); on macOS an fp16 heatmap export also
   ran.
   Context models export, but predicting with an exported context model fails, on videos and on
   labeled frames, on all three systems
   (`issue 538 <https://github.com/paninski-lab/lightning-pose/issues/538>`_).

   On Linux / WSL2, ``pip install onnxruntime-gpu`` alone does not find the CUDA libraries, and
   prediction stops with an error that blames a CUDA version mismatch. Install
   ``pip install "onnxruntime-gpu[cuda,cudnn]"`` instead, and either add the ``nvidia/cu13/lib``
   and ``nvidia/cudnn/lib`` folders of your environment's ``site-packages`` to ``LD_LIBRARY_PATH``,
   or call ``onnxruntime.preload_dlls()`` before predicting
   (`issue 540 <https://github.com/paninski-lab/lightning-pose/issues/540>`_).

   On Windows, export crashes when its output is redirected to a file or piped, unless the
   environment variable PYTHONUTF8=1 is set; ``litpose <command> --help`` does the same
   (`issue 539 <https://github.com/paninski-lab/lightning-pose/issues/539>`_).
.. [5] The app does not handle Windows paths correctly: File Manager reports valid video names as
   invalid, and the Viewer does not find the predictions for a video
   (`app issue 219 <https://github.com/paninski-lab/lightning-pose-app/issues/219>`_).
.. [6] On Windows, fails on longer videos unless the environment variable PYTHONUTF8=1 is set before
   starting the app (`app issue 220 <https://github.com/paninski-lab/lightning-pose-app/issues/220>`_).
.. [7] Not specific to an operating system: converting from SLEAP puts labels on the wrong frames
   when the frames were not labeled in frame order, with no warning, and stops with an IndexError
   when some labeled frames have no image in the package
   (`issue 536 <https://github.com/paninski-lab/lightning-pose/issues/536>`_). Check a few converted frames
   against SLEAP. Keypoint names are correct. DeepLabCut projects with only .h5 label files need the
   PyTables package (see the :doc:`installation guide <installation_guide>`); without it, convert
   stops with an error that says so. Tested on all three systems, with SLEAP projects and with
   DeepLabCut .h5 files (a real DeepLabCut example project on macOS, generated files on Linux /
   WSL2 and Windows).
.. [8] On Windows, the app needs a \\tmp folder on the drive you start the app from (for example
   C:\\tmp if you start it from C:), and a job queued while another is running can fail instead of
   waiting (`app issue 221 <https://github.com/paninski-lab/lightning-pose-app/issues/221>`_).
.. [9] Without an NVIDIA GPU, the app can run out of memory on multiview projects
   (`app issue 224 <https://github.com/paninski-lab/lightning-pose-app/issues/224>`_).
.. [10] Not specific to an operating system: at frame rates that are not whole numbers (for example
   29.97), the Viewer can show the wrong frame (`app issue 222 <https://github.com/paninski-lab/lightning-pose-app/issues/222>`_). Tested on macOS only.
.. [11] Worked on Windows in our test, with one single-view H.264 video, although the Lightning
   Pose API documentation describes this reader as Linux only. Install it with
   ``pip install pynvvideocodec`` (2.2.4 in our test).
.. [12] Training one model on several labeled datasets, and fine-tuning it (LoRA and teacher-supervised
   fine-tuning); see :doc:`user_guide_advanced/multi_dataset_training`. Single view only. On
   Linux / WSL2 and Windows (GPU) and macOS (CPU), a short multi-dataset training run and a LoRA
   fine-tune from it both finished, and both models predicted a video.
.. [13] Without an NVIDIA GPU (macOS, or Linux / WSL2 and Windows without CUDA), predicting with a
   model trained with semi-supervised losses fails with an error that semi-supervised training
   requires an NVIDIA GPU (`issue 537 <https://github.com/paninski-lab/lightning-pose/issues/537>`_). To predict on
   the CPU, add ``--overrides 'model.losses_to_use=[]'`` to ``litpose predict``. Models trained with supervised losses only are not affected.

-----------------
What was tested
-----------------

The Windows and macOS columns come from short training runs (2 to 10 epochs) in November and
December 2026, with Lightning Pose 2.4.4, the app 2.4.4.0, Python 3.12, and PyTorch 2.15.0. They
show whether a feature runs. We did not compare accuracy between operating systems.

* **Windows**: NVIDIA RTX 4070, native Windows 11 (not WSL2), CUDA build of PyTorch. EKS was tested
  on a multiview project only. PyNvVideoCodec and ONNX were tested in a clone of the conda
  environment, with the extra packages installed there.
* **macOS**: Apple M2 with 8 GB memory, macOS 26.2, Chrome. Intel Macs and Safari have not been
  tested.
* **Linux / WSL2**: NVIDIA RTX 4070, Ubuntu 24.04 on WSL2, CUDA build of PyTorch, NVIDIA DALI.
  Only the rows in the next item were tested; the other Linux / WSL2 rows were not retested for
  this page.
* **Lightning Pose 2.5.0**: on 2 December 2026, bf16 prediction, prediction on the CPU,
  ``recommend``, ONNX export, ``convert``, ``crop`` and multi-dataset training were run with
  Lightning Pose 2.5.0 on all three systems, with small models trained on the example dataset. Those rows show 2.5.0. Until 2.5.0 is on
  PyPI, install from source to get that version.
* Parts of the app were tested by clicking through the interface (including uploading videos on
  Windows), and other parts through its API.
