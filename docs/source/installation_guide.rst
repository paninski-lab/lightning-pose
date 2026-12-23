===================
Installation
===================

Select your operating system. Linux (or WSL2 on Windows) with an NVIDIA GPU supports all features,
and is what we recommend for training models. For details, see
:doc:`feature support by operating system <os_comparison>`.

----------------------------------
Install on your operating system
----------------------------------

.. tab-set::

   .. tab-item:: Linux / WSL2
      :selected:

      .. rubric:: What to expect

      * All features, with an NVIDIA GPU and a driver supporting CUDA 12.0 or higher.
      * Without an NVIDIA GPU: CPU only, and no semi-supervised training.
      * On Windows, first `install WSL2 <https://learn.microsoft.com/en-us/windows/wsl/install>`_,
        then run the commands below in the WSL terminal.

      .. rubric:: 1. Install FFmpeg

      .. code-block:: bash

         # Ubuntu/WSL
         sudo apt update && sudo apt install ffmpeg

         # Verify installation
         ffmpeg -version

      .. rubric:: 2. Check the NVIDIA driver

      .. code-block:: bash

         nvidia-smi

      The output should display a table showing your GPU model, Driver Version, and CUDA Version.

      .. rubric:: 3. Create a conda environment

      If you don't already have ``conda``, download and install it from
      `here <https://conda-forge.org/download/>`_.

      .. code-block:: bash

         conda create -n lp python=3.12
         conda activate lp

      .. rubric:: 4. Install Lightning Pose

      .. code-block:: bash

         pip install lightning-pose lightning-pose-app

   .. tab-item:: macOS

      .. rubric:: What to expect

      * Good for labeling and reviewing. Tested on Apple silicon.
      * Training and prediction run on the CPU only, also on Apple silicon (Lightning Pose does not
        use the Apple GPU), so training full models is very slow.
      * No semi-supervised training: it requires an NVIDIA GPU and NVIDIA DALI.

      .. rubric:: 1. Create a conda environment with FFmpeg

      Install `Miniforge <https://conda-forge.org/download/>`_, open a new terminal, and run:

      .. code-block:: bash

         conda create -n lp -c conda-forge python=3.12 ffmpeg
         conda activate lp

      .. rubric:: 2. Install Lightning Pose

      .. code-block:: bash

         pip install lightning-pose lightning-pose-app

   .. tab-item:: Windows

      .. rubric:: What to expect

      * Supervised training and prediction can use an NVIDIA GPU.
      * No semi-supervised training: it requires NVIDIA DALI, which is not available on Windows.
      * Some app features do not work yet, including viewing predictions.
      * For all features, use WSL2 (see the Linux / WSL2 tab).

      .. rubric:: 1. Create a conda environment with FFmpeg

      Install `Miniforge <https://conda-forge.org/download/>`_, open the **Miniforge Prompt**,
      and run:

      .. code-block:: bat

         conda create -n lp -c conda-forge python=3.12 ffmpeg
         conda activate lp

      .. rubric:: 2. Install PyTorch with CUDA

      The default PyTorch on Windows is CPU-only, so install a CUDA build first. Choose the
      command for your system from the
      `PyTorch Installation Guide <https://pytorch.org/get-started/locally/>`_, for example:

      .. code-block:: bat

         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

      .. rubric:: 3. Install Lightning Pose

      .. code-block:: bat

         pip install lightning-pose lightning-pose-app

      .. rubric:: 4. Run the app

      Before starting the app, create ``C:\tmp`` (once) and set ``PYTHONUTF8``. Without them,
      training or inference from the app can fail.

      .. code-block:: bat

         cd /d C:\
         if not exist tmp mkdir tmp
         set PYTHONUTF8=1
         litpose run_app

.. tip::

   **Check your environment**: Always ensure your terminal prompt is prefixed with ``(lp)`` before running installation or training commands. This confirms you are working within the isolated environment and not your system's global Python.

-------------------
Optional packages
-------------------

Some commands need packages that are not installed by default. Install them in the same
environment when you need them:

* ``litpose export`` to ONNX: ``pip install onnx onnxscript``, plus ``onnxruntime`` or
  ``onnxruntime-gpu`` to run the exported model; see :doc:`user_guide_advanced/increasing_inference_speed`.
* ``litpose convert`` for DeepLabCut projects that have only ``.h5`` label files:
  ``pip install tables``.

From Lightning Pose 2.5.0 (not yet on PyPI), ``pip install "lightning-pose[onnx]"`` installs onnx
and onnxscript, and ``pip install "lightning-pose[dlc]"`` installs tables. With earlier versions,
use the commands above.
For which features work on your system, see :doc:`os_comparison`.

----------------------------------
Install from source (development)
----------------------------------

Use this if you plan to modify the source code. This requires cloning the repositories for an **editable** install.

If you want to edit the core training/inference logic:

.. code-block:: bash

   # Clone the core repo and install
   git clone https://github.com/paninski-lab/lightning-pose.git
   cd lightning-pose
   pip install -e ".[dev]"
   cd ..

If you want to edit the app/UI code:

.. code-block:: bash

   # Clone the app repo and install
   git clone https://github.com/paninski-lab/lightning-pose-app.git
   cd lightning-pose-app/app_server
   pip install -e .
   cd ..

   # Install node.js via nvm to be able to compile and run the web UI.
   # Follow the directions here: https://github.com/nvm-sh/nvm
   # Then:
   npm install -g @angular/cli
   cd web_ui
   npm install
   cd ..
   honcho -f Procfile.dev

.. note::

   In case of a PyTorch installation issue, you may need to install the PyTorch matching your CUDA version by following the `PyTorch Installation Guide <https://pytorch.org/get-started/locally/>`_.

-----------------
PyPI or source?
-----------------

.. list-table:: Installation Methods
   :widths: 25 25 50
   :header-rows: 1

   * - Goal
     - Method
     - Benefit
   * - Standard Usage
     - **PyPI (Pip)**
     - Simple setup; stable release versions.
   * - Development/Research
     - **Source (Git)**
     - Access to unreleased features; ability to edit code.

You can migrate from one to the other, just ``pip uninstall`` and then re-install using the new method.

----------------------------
Verification
----------------------------

Verify the installation by checking the Command Line Interface (CLI):

.. code-block:: bash

   litpose --help

If successful, you will see a list of available commands for the Lightning Pose suite.
