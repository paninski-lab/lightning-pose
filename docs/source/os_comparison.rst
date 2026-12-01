.. _os_comparison:

====================================
Feature support by operating system
====================================

This page compares Lightning Pose and the app on Windows (native), macOS, and Linux / WSL2.
To install, see the :doc:`installation guide <installation_guide>`.

* ✅ **Yes**: ran in our tests (Windows, macOS), or supported (Linux / WSL2).
* 🟡 **CPU**: ran in our tests, on the CPU only.
* ⚠️ **Limited**: works in part, or needs a workaround; see the notes.
* ❌ **No**: does not work. Hover over it to see why.
* ❓ **Not tested**: may work, but we have not tried it.

The Windows and Linux / WSL2 columns assume an NVIDIA GPU. Without one, Lightning Pose uses the CPU,
and semi-supervised training is not available.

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
   * - Prediction on videos
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Prediction on a label file, single view
     - ✅ Yes
     - 🟡 CPU
     - ✅ Yes
   * - Prediction with ``--precision bf16`` [2]_
     - ✅ Yes
     - ❌ :abbr:`No (Fails on the CPU with the heatmap model we tried; see note 2)`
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
     - ⚠️ Limited
     - ⚠️ Limited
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
   * - EKS [8]_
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
.. [2] Failed on the CPU with the heatmap model we tried
   (`issue 522 <https://github.com/paninski-lab/lightning-pose/issues/522>`_).
   On Windows, it ran on the GPU with a heatmap model and a ViT.
.. [3] May recommend semi-supervised losses on machines that cannot use them
   (`issue 523 <https://github.com/paninski-lab/lightning-pose/issues/523>`_).
   Leave losses_to_use empty.
.. [4] Not specific to an operating system: the onnxscript package must be installed separately
   (`issue 520 <https://github.com/paninski-lab/lightning-pose/issues/520>`_), and an exported ViT
   model failed at batch sizes above 1
   (`issue 521 <https://github.com/paninski-lab/lightning-pose/issues/521>`_).
   On Windows, export worked after installing onnxscript, but with its output redirected it crashed
   unless the environment variable PYTHONUTF8=1 was set. Predictions with a heatmap model
   exported as fp32 ran at batch sizes 1, 8, and 64; we did not record whether they used the GPU.
   Predictions with an exported ViT model have not been run on Windows. Linux was not retested.
.. [5] The app does not handle Windows paths correctly: File Manager reports valid video names as
   invalid, and the Viewer does not find the predictions for a video
   (`app issue 219 <https://github.com/paninski-lab/lightning-pose-app/issues/219>`_).
.. [6] On Windows, fails on longer videos unless the environment variable PYTHONUTF8=1 is set before
   starting the app (`app issue 220 <https://github.com/paninski-lab/lightning-pose-app/issues/220>`_).
.. [7] Not specific to an operating system: SLEAP keypoints can be saved under the wrong names
   (`issue 524 <https://github.com/paninski-lab/lightning-pose/issues/524>`_), and DLC projects with only .h5 labels need the pytables package
   (`issue 525 <https://github.com/paninski-lab/lightning-pose/issues/525>`_). Tested on macOS and
   Windows, on Windows with small generated sources and not real exports. Linux was not retested.
.. [8] On Windows, the app needs a \\tmp folder on the current drive (for example C:\\tmp), and a job
   queued while another is running can fail instead of waiting
   (`app issue 221 <https://github.com/paninski-lab/lightning-pose-app/issues/221>`_).
.. [9] Without an NVIDIA GPU, the app can run out of memory on multiview projects
   (`app issue 224 <https://github.com/paninski-lab/lightning-pose-app/issues/224>`_).
.. [10] Not specific to an operating system: at frame rates that are not whole numbers (for example
   29.97), the Viewer can show the wrong frame (`app issue 222 <https://github.com/paninski-lab/lightning-pose-app/issues/222>`_). Tested on macOS only.
.. [11] On Windows, install it with ``pip install pynvvideocodec`` (2.2.4 in our test). The Lightning
   Pose API documentation describes this reader as Linux only. Tested on Windows with one single-view
   H.264 video.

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
* **Linux / WSL2**: not retested for this page.
* Parts of the app were tested by clicking through the interface (including uploading videos on
  Windows), and other parts through its API.
