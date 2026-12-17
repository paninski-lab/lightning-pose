import contextlib
import copy
import json
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from omegaconf import open_dict

from lightning_pose.callbacks import (
    AnnealWeight,
    JSONInferenceProgressTracker,
    JSONTrainingProgressTracker,
    PatchMasker,
    PatchMasking,
    TeacherTargets,
    UnfreezeBackbone,
    get_callbacks,
)
from lightning_pose.data.datatypes import HeatmapLabeledBatchDict
from lightning_pose.models.teacher import Teacher


def test_unfreeze_backbone_epoch():
    unfreeze_backbone = UnfreezeBackbone(unfreeze_epoch=2, initial_ratio=0.1, warm_up_ratio=1.5)

    # Test unfreezing at epoch 2.
    assert unfreeze_backbone._get_backbone_lr(None, 0, 1e-3) == 0.0
    assert unfreeze_backbone._get_backbone_lr(None, 1, 1e-3) == 0.0
    assert (
        unfreeze_backbone._get_backbone_lr(None, 2, 1e-3) == 1e-3 * 0.1
    )  # upsampling_lr * initial_ratio

    # Test warming up.
    # We thawed at upsampling_lr = 1e-3. Henceforth, backbone_lr should be
    # agnostic to changes in upsampling_lr so long as we are not fully
    # "warmed up".
    assert unfreeze_backbone._get_backbone_lr(None, 3, 1e-3) == 1e-3 * 0.1 * 1.5
    assert unfreeze_backbone._get_backbone_lr(None, 3, 1.5e-3) == 1e-3 * 0.1 * 1.5

    assert unfreeze_backbone._get_backbone_lr(None, 4, 1e-3) == 1e-4 * 1.5 * 1.5
    assert unfreeze_backbone._get_backbone_lr(None, 4, 1.5e-3) == 1e-4 * 1.5 * 1.5

    # Once we hit upsampling_lr, set the _warmed_up bit to stop this callback
    # from setting backbone lr in the future, allowing the normal scheduler to take over.
    assert not unfreeze_backbone._warmed_up
    # current_epoch set to some high value to trigger "warmed up" condition
    assert unfreeze_backbone._get_backbone_lr(None, 15, 1e-3) == 1e-3
    assert unfreeze_backbone._warmed_up


class TestPatchMasking:
    """Test PatchMasking callback curriculum schedule for both enabled and disabled states."""

    @pytest.fixture
    def patch_masking_enabled(self):

        patch_mask_config_enabled = {
            "init_step": 100,
            "final_step": 500,
            "init_ratio": 0.1,
            "final_ratio": 0.5,
        }

        patch_masking_enabled = PatchMasking(
            patch_mask_config=patch_mask_config_enabled,
            patch_seed=42,
        )

        return patch_masking_enabled

    @pytest.fixture
    def patch_masking_disabled(self):

        patch_mask_config_disabled = {
            "init_step": 100,
            "final_step": 500,
            "init_ratio": 0.1,
            "final_ratio": 0.0,  # Disabled
        }

        patch_masking_disabled = PatchMasking(
            patch_mask_config=patch_mask_config_disabled,
            patch_seed=42,
        )

        return patch_masking_disabled

    def test_initialization_enabled(self, patch_masking_enabled):
        """Test initialization - access through curriculum_masking attribute"""
        assert patch_masking_enabled.curriculum_masking.use_patch_masking is True
        assert patch_masking_enabled.curriculum_masking.patch_seed == 42

    def test_schedule_at_different_steps(self, patch_masking_enabled):
        """Test curriculum schedule at different steps"""

        # before masking starts
        schedule_info = patch_masking_enabled.curriculum_masking.get_training_schedule_info(50)
        assert schedule_info["mask_ratio"] == 0.0
        assert schedule_info["curriculum_progress"] == "0.0%"

        # at masking start
        schedule_info = patch_masking_enabled.curriculum_masking.get_training_schedule_info(100)
        assert schedule_info["mask_ratio"] == 0.1
        assert schedule_info["curriculum_progress"] == "0.0%"

        # mid-way through curriculum
        schedule_info = patch_masking_enabled.curriculum_masking.get_training_schedule_info(300)
        expected_ratio = 0.1 + (300 - 100) / (500 - 100) * (0.5 - 0.1)  # 0.3
        assert abs(schedule_info["mask_ratio"] - expected_ratio) < 1e-6
        assert schedule_info["curriculum_progress"] == "50.0%"

        # at final step
        schedule_info = patch_masking_enabled.curriculum_masking.get_training_schedule_info(500)
        assert schedule_info["mask_ratio"] == 0.5
        assert schedule_info["curriculum_progress"] == "100.0%"

        # after final step
        schedule_info = patch_masking_enabled.curriculum_masking.get_training_schedule_info(700)
        assert schedule_info["mask_ratio"] == 0.5
        assert schedule_info["curriculum_progress"] == "100.0%"

    def test_should_start_patch_masking(self, patch_masking_enabled):
        assert not patch_masking_enabled.curriculum_masking.should_start_patch_masking(99)
        assert patch_masking_enabled.curriculum_masking.should_start_patch_masking(100)
        assert not patch_masking_enabled.curriculum_masking.should_start_patch_masking(101)

    def test_initialization_disabled(self, patch_masking_disabled):
        """Test that curriculum masking is properly disabled"""
        assert patch_masking_disabled.curriculum_masking.use_patch_masking is False

    def test_schedule_disabled(self, patch_masking_disabled):
        """Test that schedule info returns default values when disabled"""
        schedule_info = patch_masking_disabled.curriculum_masking.get_training_schedule_info(300)
        assert schedule_info["mask_ratio"] == 0.0
        assert schedule_info["curriculum_progress"] == "0.0%"
        assert schedule_info["steps_to_max_masking"] == 0
        assert schedule_info["steps_to_patch_masking"] == 0

    def test_on_train_batch_start_disabled_does_not_modify_batch(
        self, patch_masking_disabled,
    ):
        """Batch is not modified and current_patch_mask is not set when masking disabled."""
        trainer = MagicMock()
        trainer.global_step = 300
        pl_module = MagicMock()
        images = torch.ones(2, 2, 3, 64, 64)
        batch = {'images': images.clone()}

        patch_masking_disabled.on_train_batch_start(trainer, pl_module, batch, batch_idx=0)

        assert torch.equal(batch['images'], images)

    def test_on_train_batch_start_images_key_is_masked(self, patch_masking_enabled):
        """Batch 'images' tensor is replaced with masked version and patch mask is stored."""
        trainer = MagicMock()
        trainer.global_step = 200  # past init_step=100 so masking is active
        pl_module = MagicMock()
        images = torch.ones(2, 2, 3, 64, 64)
        batch = {'images': images.clone()}

        patch_masking_enabled.on_train_batch_start(trainer, pl_module, batch, batch_idx=0)

        assert not torch.equal(batch['images'], images)
        assert pl_module.current_patch_mask is not None

    def test_on_train_batch_start_frames_key_is_masked(self, patch_masking_enabled):
        """Batch 'frames' tensor is replaced with masked version when 'images' key absent."""
        trainer = MagicMock()
        trainer.global_step = 200
        pl_module = MagicMock()
        frames = torch.ones(2, 2, 3, 64, 64)
        batch = {'frames': frames.clone()}

        patch_masking_enabled.on_train_batch_start(trainer, pl_module, batch, batch_idx=0)

        assert not torch.equal(batch['frames'], frames)
        assert pl_module.current_patch_mask is not None

    def test_on_train_batch_start_no_valid_key_returns_early(self, patch_masking_enabled):
        """Batch dict without 'images' or 'frames' key leaves pl_module unchanged."""
        trainer = MagicMock()
        trainer.global_step = 200
        pl_module = MagicMock(spec=[])  # no attributes at all
        batch = {'labels': torch.ones(2)}

        patch_masking_enabled.on_train_batch_start(trainer, pl_module, batch, batch_idx=0)

        assert not hasattr(pl_module, 'current_patch_mask')

    def test_on_train_epoch_end_disabled_does_not_log(self, patch_masking_disabled):
        """pl_module.log is not called when masking is disabled."""
        trainer = MagicMock()
        trainer.global_step = 300
        pl_module = MagicMock()

        patch_masking_disabled.on_train_epoch_end(trainer, pl_module)

        pl_module.log.assert_not_called()

    def test_on_train_epoch_end_logs_mask_ratio(self, patch_masking_enabled):
        """pl_module.log is called with 'patch_mask_ratio' when masking is enabled."""
        trainer = MagicMock()
        trainer.global_step = 300
        pl_module = MagicMock()

        patch_masking_enabled.on_train_epoch_end(trainer, pl_module)

        pl_module.log.assert_called_once()
        call_args = pl_module.log.call_args
        assert call_args[0][0] == 'patch_mask_ratio'


class TestPatchMasker:

    @pytest.fixture
    def basic_masker(self):
        """Create a basic PatchMasker instance for testing."""
        return PatchMasker(
            patch_mask_config={
                "init_step": 100,
                "final_step": 1000,
                "init_ratio": 0.1,
                "final_ratio": 0.5,
            },
            patch_seed=42,
        )

    def test_initialization_with_config(self, basic_masker):
        """Test that PatchMasker initializes with correct attributes."""
        assert basic_masker.patch_seed == 42
        assert basic_masker.patch_init_step == 100
        assert basic_masker.patch_final_step == 1000
        assert basic_masker.patch_init_ratio == 0.1
        assert basic_masker.patch_final_ratio == 0.5
        assert basic_masker.use_patch_masking is True

    def test_initialization_without_config(self):
        """Test that PatchMasker uses default values when config is None."""
        masker = PatchMasker()
        assert masker.patch_seed == 0
        assert masker.patch_init_step == 700
        assert masker.patch_final_step == 5000
        assert masker.patch_init_ratio == 0.1
        assert masker.patch_final_ratio == 0.5

    def test_initialization_empty_config(self):
        """Test that PatchMasker uses default values with empty config."""
        masker = PatchMasker(patch_mask_config={}, patch_seed=0)
        assert masker.patch_init_step == 700
        assert masker.patch_final_step == 5000
        assert masker.patch_init_ratio == 0.1
        assert masker.patch_final_ratio == 0.5

    def test_masking_disabled_when_final_ratio_zero(self):
        """Test that masking is disabled when final_ratio is 0."""
        masker = PatchMasker(
            patch_mask_config={"final_ratio": 0.0},
            patch_seed=0,
        )
        assert masker.use_patch_masking is False

    def test_apply_masking_disabled(self):
        """Test apply_masking returns original images when masking disabled."""
        masker = PatchMasker(
            patch_mask_config={"final_ratio": 0.0},
            patch_seed=0,
        )
        batch_size, num_views = 2, 3
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        masked_images, mask = masker.apply_masking(images, training_step=500)

        assert torch.equal(masked_images, images)
        assert mask.shape == (batch_size, num_views)
        assert torch.all(mask == 1)

    def test_apply_patch_masking_not_training(self, basic_masker):
        """Test that no masking is applied when not in training mode."""
        batch_size, num_views = 2, 3
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        masked_images, patch_mask = basic_masker.apply_patch_masking(
            images,
            training_step=500,
            is_training=False,
        )

        assert torch.equal(masked_images, images)
        assert torch.all(patch_mask == 1)

    def test_apply_patch_masking_before_init_step(self, basic_masker):
        """Test that no masking is applied before init_step."""
        batch_size, num_views = 2, 3
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        masked_images, patch_mask = basic_masker.apply_patch_masking(
            images,
            training_step=50,
            is_training=True,
        )

        assert torch.equal(masked_images, images)
        assert torch.all(patch_mask == 1)

    def test_apply_patch_masking_at_init_step(self, basic_masker):
        """Test that masking starts at init_step."""
        batch_size, num_views = 2, 3
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        masked_images, patch_mask = basic_masker.apply_patch_masking(
            images, training_step=100, is_training=True
        )

        assert not torch.equal(masked_images, images)
        assert torch.any(patch_mask == 0)

    def test_apply_patch_masking_at_final_step(self, basic_masker):
        """Test that masking reaches maximum at final_step."""
        batch_size, num_views = 1, 2
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        masked_images, patch_mask = basic_masker.apply_patch_masking(
            images,
            training_step=1000,
            is_training=True,
        )

        num_patches = (224 // 16) * (224 // 16)
        expected_masked = int(0.5 * num_patches)

        for b in range(batch_size):
            for v in range(num_views):
                num_masked = (patch_mask[b, v] == 0).sum().item()
                assert num_masked == expected_masked

    def test_deterministic_masking(self, basic_masker):
        """Test that masking is deterministic with same seed and step."""
        batch_size, num_views = 2, 2
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        masked_images_1, patch_mask_1 = basic_masker.apply_patch_masking(
            images.clone(),
            training_step=500,
            is_training=True,
        )
        masked_images_2, patch_mask_2 = basic_masker.apply_patch_masking(
            images.clone(),
            training_step=500,
            is_training=True,
        )

        assert torch.equal(masked_images_1, masked_images_2)
        assert torch.equal(patch_mask_1, patch_mask_2)

    def test_different_masking_per_step(self, basic_masker):
        """Test that different steps produce different masks."""
        batch_size, num_views = 2, 2
        images = torch.randn(batch_size, num_views, 3, 224, 224)

        _, patch_mask_1 = basic_masker.apply_patch_masking(
            images.clone(), training_step=500, is_training=True
        )
        _, patch_mask_2 = basic_masker.apply_patch_masking(
            images.clone(), training_step=501, is_training=True
        )

        assert not torch.equal(patch_mask_1, patch_mask_2)

    def test_get_training_schedule_info_before_init(self, basic_masker):
        """Test training schedule info before init_step."""
        info = basic_masker.get_training_schedule_info(current_step=50)

        assert info["step"] == 50
        assert info["mask_ratio"] == 0.0
        assert info["curriculum_progress"] == "0.0%"
        assert info["steps_to_patch_masking"] == 50
        assert info["steps_to_max_masking"] == 950

    def test_get_training_schedule_info_at_init(self, basic_masker):
        """Test training schedule info at init_step."""
        info = basic_masker.get_training_schedule_info(current_step=100)

        assert info["step"] == 100
        assert info["mask_ratio"] == 0.1
        assert info["curriculum_progress"] == "0.0%"
        assert info["steps_to_patch_masking"] == 0
        assert info["steps_to_max_masking"] == 900

    def test_get_training_schedule_info_at_final(self, basic_masker):
        """Test training schedule info at final_step."""
        info = basic_masker.get_training_schedule_info(current_step=1000)

        assert info["step"] == 1000
        assert info["mask_ratio"] == 0.5
        assert info["curriculum_progress"] == "100.0%"
        assert info["steps_to_patch_masking"] == 0
        assert info["steps_to_max_masking"] == 0

    def test_get_training_schedule_info_midway(self, basic_masker):
        """Test training schedule info midway through curriculum."""
        info = basic_masker.get_training_schedule_info(current_step=550)

        assert info["step"] == 550
        assert 0.1 < info["mask_ratio"] < 0.5
        assert info["steps_to_patch_masking"] == 0
        assert info["steps_to_max_masking"] == 450

    def test_should_start_patch_masking(self, basic_masker):
        """Test should_start_patch_masking returns correct values."""
        assert basic_masker.should_start_patch_masking(99) is False
        assert basic_masker.should_start_patch_masking(100) is True
        assert basic_masker.should_start_patch_masking(101) is False

    def test_should_start_patch_masking_disabled(self):
        """Test should_start_patch_masking when masking is disabled."""
        masker = PatchMasker(
            patch_mask_config={"final_ratio": 0.0},
            patch_seed=0,
        )
        assert masker.should_start_patch_masking(700) is False

    def test_masked_patches_are_zeroed(self, basic_masker):
        """Test that masked patches have zero values."""
        batch_size, num_views = 1, 1
        images = torch.ones(batch_size, num_views, 3, 224, 224)

        masked_images, patch_mask = basic_masker.apply_patch_masking(
            images,
            training_step=500,
            is_training=True,
        )

        patch_size = 16
        num_patches_w = 224 // patch_size

        for b in range(batch_size):
            for v in range(num_views):
                masked_patch_indices = (patch_mask[b, v] == 0).nonzero(as_tuple=True)[0]
                for patch_idx in masked_patch_indices:
                    patch_h = (patch_idx // num_patches_w) * patch_size
                    patch_w = (patch_idx % num_patches_w) * patch_size
                    patch_region = masked_images[
                        b, v, :, patch_h : patch_h + patch_size, patch_w : patch_w + patch_size
                    ]
                    assert torch.all(patch_region == 0)


# Fixtures just for JSON*ProgressTracker


@pytest.fixture
def mock_trainer_infer(mocker):
    """Mock a Trainer instance for INFERENCE tests."""
    mock = mocker.Mock(spec=Trainer)
    mock.num_predict_batches = [10]
    return mock


@pytest.fixture
def mock_trainer_epoch(mocker):
    """Mock a Trainer instance for EPOCH TRAINING tests (max_epochs set)."""
    mock = mocker.Mock(spec=Trainer)
    mock.max_epochs = 3
    mock.max_steps = -1  # Set to default 'unlimited' for epoch mode
    mock.current_epoch = 0
    mock.global_step = 0
    return mock


@pytest.fixture
def mock_trainer_step(mocker):
    """Mock a Trainer instance for STEP TRAINING tests (max_epochs set to 0)."""
    mock = mocker.Mock(spec=Trainer)
    mock.max_epochs = 0  # Forces step mode
    mock.max_steps = 100
    mock.current_epoch = 0
    mock.global_step = 0
    return mock


@pytest.fixture
def mock_module(mocker):
    """Mock a minimal LightningModule."""
    return mocker.Mock(spec=LightningModule)


@pytest.fixture
def progress_filepath(tmp_path) -> Path:
    """Create a temporary path for the JSON file."""
    # Ensure a directory is used to test the os.path.dirname logic
    return tmp_path / "temp_dir" / "progress.json"


class BaseTestProgressTracker:
    def _read_progress(self, filepath: Path | str):
        """Helper to read the JSON file content."""
        with open(filepath) as f:
            return json.load(f)


class TestJSONInferenceProgressTracker(BaseTestProgressTracker):

    def test_initialization_creates_file_and_directory(self, progress_filepath):
        """Test that the callback creates the file path and initializes content."""
        tracker = JSONInferenceProgressTracker(filepath=progress_filepath)

        assert Path(tracker.filepath).exists()

        data = self._read_progress(tracker.filepath)

        # Check initial state (0 completed, 1 total placeholder)
        assert data["completed"] == 0
        assert data["total"] == 1
        assert "timestamp" in data

    def test_on_predict_start_sets_total_steps(
        self, mock_trainer_infer, mock_module, progress_filepath
    ):
        """Test that on_predict_start correctly calculates and saves total steps."""
        tracker = JSONInferenceProgressTracker(filepath=progress_filepath)

        tracker.on_predict_start(mock_trainer_infer, mock_module)

        # Check internal state
        assert tracker.total_steps == 10
        assert tracker.current_step == 0

        # Check file content
        data = self._read_progress(tracker.filepath)
        assert data["completed"] == 0
        assert data["total"] == 10  # Total steps should now be 10

    def test_on_predict_batch_end_updates_progress(
        self, mock_trainer_infer, mock_module, progress_filepath
    ):
        """Test progress updates after processing a few batches."""
        tracker = JSONInferenceProgressTracker(filepath=progress_filepath)

        # Simulate start
        tracker.on_predict_start(mock_trainer_infer, mock_module)

        # Simulate 3 batch ends
        for i in range(1, 4):
            tracker.on_predict_batch_end(mock_trainer_infer, mock_module, None, None, i - 1)

            # Check internal step count
            assert tracker.current_step == i

            # Check file content
            data = self._read_progress(tracker.filepath)
            assert data["completed"] == i
            assert data["total"] == 10
            assert "timestamp" in data

    def test_on_predict_end_finalizes_progress(
        self, mock_trainer_infer, mock_module, progress_filepath
    ):
        """Test that on_predict_end sets completed count equal to total steps."""
        tracker = JSONInferenceProgressTracker(filepath=progress_filepath)

        # Simulate start (total=10)
        tracker.on_predict_start(mock_trainer_infer, mock_module)

        # Simulate full progress (10 batches)
        for i in range(10):
            tracker.on_predict_batch_end(mock_trainer_infer, mock_module, None, None, i)

        # Simulate end
        tracker.on_predict_end(mock_trainer_infer, mock_module)

        # Check internal state (should be 10/10)
        assert tracker.current_step == 10

        # Check file content (should be 10/10)
        data = self._read_progress(tracker.filepath)
        assert data["completed"] == 10
        assert data["total"] == 10


class TestJSONTrainingProgressTracker:

    def _read_progress_train(self, filepath: Path | str):
        """Helper to read the JSON file content and extract progress and status."""
        with open(filepath) as f:
            data = json.load(f)
        # Return the progress dict for easier checking, but also check status
        return data["progress"], data["status"]

    def test_initialization_creates_file_and_directory(self, progress_filepath):
        """Test that the callback creates the file path and initializes content."""
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)

        assert Path(tracker.filepath).exists()

        progress_data, status = self._read_progress_train(tracker.filepath)

        # Check initial state (0 completed out of 1 total placeholder)
        assert progress_data["completed"] == 0
        assert progress_data["total"] == 1
        assert "timestamp" in progress_data
        # Status check for initialization (0 < 1)
        assert status == "TRAINING"

    # -------------------------------------
    # Epoch Mode Tests (max_epochs > 0)
    # -------------------------------------

    def test_on_train_start_epoch_mode(self, mock_trainer_epoch, mock_module, progress_filepath):
        """Test that on_train_start correctly sets epoch mode and initial file state."""
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)
        tracker.on_train_start(mock_trainer_epoch, mock_module)

        # Check file content
        progress_data, status = self._read_progress_train(tracker.filepath)

        assert progress_data["completed"] == 0
        assert progress_data["total"] == 3
        assert status == "TRAINING"  # 0 < 3

    def test_on_train_epoch_end_updates_progress_epoch_mode(
        self, mock_trainer_epoch, mock_module, progress_filepath
    ):
        """Test progress updates after each epoch in epoch mode."""
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)
        tracker.on_train_start(mock_trainer_epoch, mock_module)  # total=3, mode=epoch

        # Simulate Epoch 0 completion (updates to completed 1)
        mock_trainer_epoch.current_epoch = 0
        tracker.on_train_epoch_end(mock_trainer_epoch, mock_module)

        progress_data, status = self._read_progress_train(tracker.filepath)
        assert progress_data["completed"] == 1
        assert progress_data["total"] == 3
        assert status == "TRAINING"  # 1 < 3

        # Simulate Epoch 1 completion (updates to completed 2)
        mock_trainer_epoch.current_epoch = 1
        tracker.on_train_epoch_end(mock_trainer_epoch, mock_module)

        progress_data, status = self._read_progress_train(tracker.filepath)
        assert progress_data["completed"] == 2
        assert progress_data["total"] == 3
        assert status == "TRAINING"  # 2 < 3

    def test_on_train_end_finalizes_progress_epoch_mode(
        self, mock_trainer_epoch, mock_module, progress_filepath
    ):
        """Test that on_train_end sets completed count equal to total epochs AND sets status
        to EVALUATING.
        """
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)
        tracker.on_train_start(mock_trainer_epoch, mock_module)

        # Simulate all epochs completing up to the last update before end hook
        mock_trainer_epoch.current_epoch = 2
        tracker.on_train_epoch_end(mock_trainer_epoch, mock_module)

        # Call on_train_end hook
        tracker.on_train_end(mock_trainer_epoch, mock_module)

        progress_data, status = self._read_progress_train(tracker.filepath)
        assert progress_data["completed"] == 3
        assert progress_data["total"] == 3
        assert status == "EVALUATING"  # 3 == 3

    # -------------------------------------
    # Step Mode Tests (max_epochs = 0)
    # -------------------------------------

    def test_on_train_start_step_mode(self, mock_trainer_step, mock_module, progress_filepath):
        """Test that on_train_start correctly sets step mode and initial file state."""
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)
        tracker.on_train_start(mock_trainer_step, mock_module)

        # Check file content
        progress_data, status = self._read_progress_train(tracker.filepath)

        assert progress_data["completed"] == 0
        assert progress_data["total"] == 100
        assert status == "TRAINING"  # 0 < 100

    def test_on_train_batch_end_updates_progress_step_mode(
        self, mock_trainer_step, mock_module, progress_filepath
    ):
        """Test progress updates after batches in step mode."""
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)
        tracker.on_train_start(mock_trainer_step, mock_module)  # total=100, mode=step

        # Simulate batch 10 completion (global_step=9 -> completed=10)
        mock_trainer_step.global_step = 9
        tracker.on_train_batch_end(mock_trainer_step, mock_module, None, None, 9)

        progress_data, status = self._read_progress_train(tracker.filepath)
        assert progress_data["completed"] == 10
        assert progress_data["total"] == 100
        assert status == "TRAINING"  # 10 < 100

        # Simulate batch 50 completion (global_step=49 -> completed=50)
        mock_trainer_step.global_step = 49
        tracker.on_train_batch_end(mock_trainer_step, mock_module, None, None, 49)

        progress_data, status = self._read_progress_train(tracker.filepath)
        assert progress_data["completed"] == 50
        assert progress_data["total"] == 100
        assert status == "TRAINING"  # 50 < 100

    def test_on_train_end_finalizes_progress_step_mode(
        self, mock_trainer_step, mock_module, progress_filepath
    ):
        """Test that on_train_end sets completed count equal to total steps AND sets status
        to EVALUATING.
        """
        tracker = JSONTrainingProgressTracker(filepath=progress_filepath)
        tracker.on_train_start(mock_trainer_step, mock_module)

        # Set current step to almost finished state
        tracker.current = 99

        # Call on_train_end hook
        tracker.on_train_end(mock_trainer_step, mock_module)

        progress_data, status = self._read_progress_train(tracker.filepath)
        assert progress_data["completed"] == 100
        assert progress_data["total"] == 100
        assert status == "EVALUATING"  # 100 == 100


class TestGetCallbacks:
    """Test the get_callbacks function."""

    def test_get_callbacks_default(self, cfg):
        """Default args produce UnfreezeBackbone, LearningRateMonitor, and ModelCheckpoint."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        callbacks = get_callbacks(cfg_tmp)
        types = [type(cb) for cb in callbacks]
        assert UnfreezeBackbone in types
        assert LearningRateMonitor in types
        assert ModelCheckpoint in types

    def test_get_callbacks_with_early_stopping(self, cfg):
        """early_stopping=True adds an EarlyStopping callback."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        callbacks = get_callbacks(cfg_tmp, early_stopping=True)
        types = [type(cb) for cb in callbacks]
        assert EarlyStopping in types

    def test_get_callbacks_without_backbone_unfreeze(self, cfg):
        """backbone_unfreeze=False omits UnfreezeBackbone."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        callbacks = get_callbacks(cfg_tmp, backbone_unfreeze=False)
        types = [type(cb) for cb in callbacks]
        assert UnfreezeBackbone not in types

    def test_get_callbacks_without_lr_monitor(self, cfg):
        """lr_monitor=False omits LearningRateMonitor."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        callbacks = get_callbacks(cfg_tmp, lr_monitor=False)
        types = [type(cb) for cb in callbacks]
        assert LearningRateMonitor not in types

    def test_get_callbacks_without_checkpointing(self, cfg):
        """checkpointing=False omits the best-model ModelCheckpoint."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        callbacks = get_callbacks(cfg_tmp, checkpointing=False)
        types = [type(cb) for cb in callbacks]
        assert ModelCheckpoint not in types

    def test_get_callbacks_with_ckpt_every_n_epochs(self, cfg):
        """ckpt_every_n_epochs adds a second ModelCheckpoint that fires periodically."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        callbacks = get_callbacks(cfg_tmp, ckpt_every_n_epochs=5)
        ckpt_callbacks = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
        assert len(ckpt_callbacks) == 2

    def test_get_callbacks_with_unsupervised_losses(self, cfg):
        """Non-empty losses_to_use adds an AnnealWeight callback."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = ['temporal']
        callbacks = get_callbacks(cfg_tmp)
        types = [type(cb) for cb in callbacks]
        assert AnnealWeight in types

    def test_get_callbacks_with_status_file(self, cfg, tmp_path):
        """Passing status_file adds a JSONTrainingProgressTracker callback."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        status_file = tmp_path / 'status.json'
        callbacks = get_callbacks(cfg_tmp, status_file=status_file)
        types = [type(cb) for cb in callbacks]
        assert JSONTrainingProgressTracker in types

    def test_get_callbacks_patch_masking(self, cfg):
        """Patch masking is added for multiview transformer when final_ratio > 0."""
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'heatmap_multiview_transformer'
        cfg_tmp.training.patch_mask = {'final_ratio': 0.5}
        callbacks = get_callbacks(cfg_tmp)
        types = [type(cb) for cb in callbacks]
        assert PatchMasking in types


class TestUnfreezeBackboneArgs:
    """Test that UnfreezeBackbone requires exactly one of unfreeze_epoch and unfreeze_step."""

    def test_neither_given_raises(self):
        with pytest.raises(ValueError, match='neither was'):
            UnfreezeBackbone()

    def test_both_given_raises(self):
        with pytest.raises(ValueError, match='both were'):
            UnfreezeBackbone(unfreeze_epoch=2, unfreeze_step=100)

    def test_error_names_config_keys(self):
        with pytest.raises(ValueError, match='training.unfreezing_step'):
            UnfreezeBackbone()


class TestUnfreezeBackboneLinearRamp:
    """Test the linear ramp of UnfreezeBackbone."""

    def test_unfreeze_backbone_linear_warmup_ramp(self):
        from lightning_pose.callbacks import UnfreezeBackbone
        cb = UnfreezeBackbone(
            unfreeze_step=100, ramp='linear', ramp_steps=1000, initial_ratio=0.1,
        )
        lr = 5e-5
        assert cb._get_backbone_lr(99, 0, lr) == 0.0
        assert cb._get_backbone_lr(100, 0, lr) == pytest.approx(0.1 * lr)
        assert cb._get_backbone_lr(600, 0, lr) == pytest.approx(0.55 * lr)   # halfway
        assert not cb._warmed_up
        assert cb._get_backbone_lr(1100, 0, lr) == pytest.approx(lr)
        assert cb._warmed_up

    def test_unfreeze_backbone_geometric_default_reaches_full_lr_in_six_steps(self):
        from lightning_pose.callbacks import UnfreezeBackbone
        cb = UnfreezeBackbone(unfreeze_step=100)
        lr = 5e-5
        cb._get_backbone_lr(100, 0, lr)
        lrs = [cb._get_backbone_lr(100 + k, 0, lr) for k in range(1, 7)]
        assert lrs[-1] == pytest.approx(lr)   # the stock ramp: full LR 6 steps after unfreezing

    def test_unfreeze_backbone_linear_ramp_needs_step_mode(self):
        from lightning_pose.callbacks import UnfreezeBackbone
        with pytest.raises(ValueError, match='needs unfreeze_step'):
            UnfreezeBackbone(unfreeze_epoch=20, ramp='linear', ramp_steps=1000)

    @pytest.mark.parametrize('ramp_steps', [None, 0])
    def test_unfreeze_backbone_linear_ramp_needs_ramp_steps(self, ramp_steps):
        from lightning_pose.callbacks import UnfreezeBackbone
        with pytest.raises(ValueError, match='positive ramp_steps'):
            UnfreezeBackbone(unfreeze_step=100, ramp='linear', ramp_steps=ramp_steps)

    def test_unfreeze_backbone_geometric_rejects_ramp_steps(self):
        from lightning_pose.callbacks import UnfreezeBackbone
        with pytest.raises(ValueError, match="only used with ramp='linear'"):
            UnfreezeBackbone(unfreeze_step=100, ramp_steps=1000)

    def test_unfreeze_backbone_unknown_ramp(self):
        from lightning_pose.callbacks import UnfreezeBackbone
        with pytest.raises(ValueError, match='ramp must be'):
            UnfreezeBackbone(unfreeze_step=100, ramp='cosine')  # type: ignore[arg-type]

    def test_get_callbacks_linear_ramp_from_config(self, cfg):
        cfg_tmp = copy.deepcopy(cfg)
        with open_dict(cfg_tmp):
            cfg_tmp.training.pop('unfreezing_epoch', None)
            cfg_tmp.training.unfreezing_step = 100
            cfg_tmp.training.unfreezing_ramp = 'linear'
            cfg_tmp.training.unfreezing_ramp_steps = 50
        callbacks = get_callbacks(cfg_tmp)
        unfreeze = next(cb for cb in callbacks if isinstance(cb, UnfreezeBackbone))
        assert (unfreeze.ramp, unfreeze.ramp_steps) == ('linear', 50)


class TestTeacherTargets:
    """Test the callback TeacherTargets."""

    class _Net(torch.nn.Module):
        """Stands in for a trained heatmap model: images -> (batch, 2, h, w) heatmaps."""

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return images[:, :2].abs() + 0.1

    @staticmethod
    def _trainer() -> MagicMock:
        trainer = MagicMock()
        trainer.precision_plugin.forward_context.return_value = contextlib.nullcontext()
        return trainer

    def _callback(self, **kwargs) -> TeacherTargets:
        teacher = Teacher(self._Net(), ['a', 'b'])
        return TeacherTargets(teacher, ['a', 'b', 'c'], **kwargs)

    @staticmethod
    def _batch() -> dict:
        heatmaps = torch.rand(2, 3, 4, 4)
        heatmaps[:, 0] = 0.0  # keypoint a is unlabeled
        return {'images': torch.rand(2, 3, 4, 4), 'heatmaps': heatmaps}

    def test_teacher_targets_rewrites_batch_for_adaptation(self):
        callback = self._callback()
        batch = self._batch()
        labels = batch['heatmaps'].clone()
        callback.on_train_batch_start(self._trainer(), MagicMock(), batch, 0)
        expected = self._Net()(batch['images'])
        assert torch.equal(batch['heatmaps'][:, 0], expected[:, 0])  # filled by the teacher
        assert torch.equal(batch['heatmaps'][:, 1], labels[:, 1])  # label kept
        assert torch.equal(batch['heatmaps'][:, 2], labels[:, 2])  # not the teacher's channel
        assert batch['heatmaps_weights'].shape == (2, 3)

    def test_teacher_targets_rewrites_batch_for_distillation(self):
        callback = self._callback(use_labels=False)
        batch = self._batch()
        callback.on_train_batch_start(self._trainer(), MagicMock(), batch, 0)
        expected = self._Net()(batch['images'])
        assert torch.equal(batch['heatmaps'][:, :2], expected)

    def test_teacher_targets_handles_semi_supervised_batch(self):
        callback = self._callback(use_labels=False)
        batch = {'labeled': self._batch(), 'unlabeled': {'frames': torch.rand(1)}}
        callback.on_train_batch_start(self._trainer(), MagicMock(), batch, 0)
        assert 'heatmaps_weights' in batch['labeled']
        assert 'heatmaps_weights' not in batch['unlabeled']

    def test_teacher_targets_nonpositive_weight_raises(self):
        with pytest.raises(ValueError, match='must be > 0'):
            self._callback(weight=0.0)

    def test_teacher_targets_weights_reach_the_loss_inputs(self):
        """HeatmapTracker passes the batch's weights on, and only when it has them."""
        from lightning_pose.models.heatmap_tracker import HeatmapTracker

        student = HeatmapTracker(num_keypoints=3, backbone='resnet18', pretrained=False)
        batch = cast(HeatmapLabeledBatchDict, {
            'images': torch.rand(2, 3, 128, 128),
            'keypoints': torch.rand(2, 6),
            'bbox': torch.tensor([[0, 0, 128, 128]] * 2),
            'heatmaps': torch.zeros(2, 3, 32, 32),
        })
        out = student.get_loss_inputs_labeled(batch)
        assert 'heatmaps_weights' not in out
        batch['heatmaps_weights'] = torch.ones(2, 3)
        out = student.get_loss_inputs_labeled(batch)
        assert out.get('heatmaps_weights') is batch['heatmaps_weights']


class TestTeacherTargetsFit:
    """Test TeacherTargets inside a real Trainer."""

    def test_teacher_targets_training_step_sees_teacher_targets(
        self, cfg, heatmap_data_module, tmp_path,
    ):
        """The student's loss runs on the teacher's heatmaps and weights, not the labels."""
        from lightning_pose.losses import get_loss_factories
        from lightning_pose.models import get_model

        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'heatmap'
        cfg_tmp.model.backbone = 'resnet18'
        cfg_tmp.model.backbone_pretrained = False
        loss_factories = get_loss_factories(cfg_tmp, data_module=heatmap_data_module)
        student = get_model(cfg_tmp, data_module=heatmap_data_module,
                            loss_factories=loss_factories)
        teacher_net = get_model(cfg_tmp, data_module=heatmap_data_module,
                                loss_factories=loss_factories)
        names = list(cfg_tmp.data.keypoint_names)
        callback = TeacherTargets(Teacher(teacher_net, names), names, use_labels=False)

        seen: list = []
        original = student.get_loss_inputs_labeled

        def spy(batch_dict):
            seen.append(batch_dict)
            return original(batch_dict)

        student.get_loss_inputs_labeled = spy  # type: ignore[method-assign]
        trainer = Trainer(
            accelerator='cpu', max_steps=1, limit_train_batches=1, limit_val_batches=0,
            callbacks=[callback], logger=False, enable_checkpointing=False,
            enable_progress_bar=False, default_root_dir=tmp_path,
        )
        trainer.fit(student, datamodule=heatmap_data_module)

        batch = seen[0]
        assert 'heatmaps_weights' in batch
        assert batch['heatmaps_weights'].shape == batch['heatmaps'].shape[:2]
        expected = teacher_net.eval()(batch['images'])
        assert torch.allclose(batch['heatmaps'], expected)


    def test_teacher_targets_distills_a_different_backbone(
        self, cfg, heatmap_data_module, tmp_path,
    ):
        """A student with another backbone trains on the teacher's heatmaps; teacher stays put."""
        from lightning_pose.losses import get_loss_factories
        from lightning_pose.models import get_model

        def build(backbone: str):
            cfg_tmp = copy.deepcopy(cfg)
            cfg_tmp.model.losses_to_use = []
            cfg_tmp.model.model_type = 'heatmap'
            cfg_tmp.model.backbone = backbone
            cfg_tmp.model.backbone_pretrained = False
            factories = get_loss_factories(cfg_tmp, data_module=heatmap_data_module)
            return get_model(cfg_tmp, data_module=heatmap_data_module, loss_factories=factories)

        teacher_net, student = build('resnet34'), build('resnet18')
        names = list(cfg.data.keypoint_names)
        callback = TeacherTargets(Teacher(teacher_net, names), names, use_labels=False)
        teacher_before = {k: v.clone() for k, v in teacher_net.state_dict().items()}
        student_before = {k: v.clone() for k, v in student.state_dict().items()}

        trainer = Trainer(
            accelerator='cpu', max_steps=2, limit_train_batches=2, limit_val_batches=0,
            callbacks=[callback], logger=False, enable_checkpointing=False,
            enable_progress_bar=False, default_root_dir=tmp_path,
        )
        trainer.fit(student, datamodule=heatmap_data_module)

        assert all(torch.equal(v, teacher_net.state_dict()[k]) for k, v in teacher_before.items())
        assert any(not torch.equal(v, student.state_dict()[k]) for k, v in student_before.items())
        # the teacher never became part of the student
        assert not any(k.startswith('teacher') for k in student.state_dict())


class TestGetTeacherCallback:
    """Test the function get_teacher_callback via get_callbacks."""

    def test_get_callbacks_without_teacher_has_no_teacher_callback(self, cfg):
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        assert not any(isinstance(cb, TeacherTargets) for cb in get_callbacks(cfg_tmp))

    def test_get_callbacks_teacher_comes_first(self, cfg):
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.losses_to_use = []
        cfg_tmp.model.model_type = 'heatmap'
        with open_dict(cfg_tmp):
            cfg_tmp.training.teacher = {'model_dir': '/some/dir', 'use_labels': False}
        names = list(cfg_tmp.data.keypoint_names)
        teacher = Teacher(torch.nn.Linear(1, 1), names)
        with patch('lightning_pose.callbacks.Teacher.from_dir', return_value=teacher):
            callbacks = get_callbacks(cfg_tmp)
        assert isinstance(callbacks[0], TeacherTargets)
        assert callbacks[0].use_labels is False

    def test_get_callbacks_teacher_requires_model_dir(self, cfg):
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.model_type = 'heatmap'
        with open_dict(cfg_tmp):
            cfg_tmp.training.teacher = {'weight': 1.0}
        with pytest.raises(ValueError, match='requires model_dir'):
            get_callbacks(cfg_tmp)

    def test_get_callbacks_teacher_requires_single_view_heatmap(self, cfg):
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.model.model_type = 'regression'
        with open_dict(cfg_tmp):
            cfg_tmp.training.teacher = {'model_dir': '/some/dir'}
        with pytest.raises(ValueError, match='single-view heatmap'):
            get_callbacks(cfg_tmp)
