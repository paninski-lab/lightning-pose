"""Test the initialization and training of heatmap models."""

import copy

import pytest
import torch


@pytest.mark.gpu
def test_supervised_heatmap(
    cfg,
    heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_supervised_heatmap_vitb_sam(
    cfg,
    heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.backbone = "vitb_sam"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_supervised_heatmap_vits_sam2(
    cfg,
    heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.backbone = "vits_sam2"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_supervised_heatmap_vitb_imagenet(
    cfg,
    heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.backbone = "vitb_imagenet"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_supervised_heatmap_vits_dino(
    cfg,
    heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.backbone = "vits_dino"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_supervised_heatmap_vits_dinov2(
    cfg,
    heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.backbone = "vits_dinov2"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_supervised_heatmap_vits_dinov3(
        cfg,
        heatmap_data_module,
        video_dataloader,
        trainer,
        run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.backbone = "vits_dinov3"
    cfg_tmp.model.losses_to_use = []

    # Check if we have HuggingFace auth
    has_hf_auth = False
    try:
        from huggingface_hub import get_token
        has_hf_auth = get_token() is not None
    except ImportError:
        # huggingface_hub not installed (e.g., in CI)
        has_hf_auth = False

    if has_hf_auth:
        # with auth - should run normally
        run_model_test(
            cfg=cfg_tmp,
            data_module=heatmap_data_module,
            video_dataloader=video_dataloader,
            trainer=trainer,
        )
    else:
        # CI or no auth - should raise proper error
        with pytest.raises(RuntimeError, match="Cannot access gated model"):
            run_model_test(
                cfg=cfg_tmp,
                data_module=heatmap_data_module,
                video_dataloader=video_dataloader,
                trainer=trainer,
            )


@pytest.mark.gpu
def test_supervised_multiview_heatmap(
    cfg_multiview,
    multiview_heatmap_data_module,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg_multiview)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.losses_to_use = []

    run_model_test(
        cfg=cfg_tmp,
        data_module=multiview_heatmap_data_module,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_semisupervised_heatmap_temporal_pcasingleview(
    cfg,
    heatmap_data_module_combined,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a semi-supervised heatmap model."""

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.losses_to_use = ["temporal", "pca_singleview"]

    run_model_test(
        cfg=cfg_tmp,
        data_module=heatmap_data_module_combined,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


@pytest.mark.gpu
def test_semisupervised_multiview_heatmap_multiview(
    cfg_multiview,
    multiview_heatmap_data_module_combined,
    video_dataloader,
    trainer,
    run_model_test,
):
    """Test the initialization and training of a semi-supervised multiview heatmap model."""

    cfg_tmp = copy.deepcopy(cfg_multiview)
    cfg_tmp.model.model_type = "heatmap"
    cfg_tmp.model.losses_to_use = ["pca_multiview"]

    run_model_test(
        cfg=cfg_tmp,
        data_module=multiview_heatmap_data_module_combined,
        video_dataloader=video_dataloader,
        trainer=trainer,
    )


def test_anchor_teacher_stays_in_eval_mode():
    """The teacher is outside the module tree, so student.train() must not reach it."""
    from lightning_pose.models.heatmap_tracker import HeatmapTracker

    student = HeatmapTracker(num_keypoints=3, backbone='resnet18', pretrained=False)
    teacher = HeatmapTracker(num_keypoints=3, backbone='resnet18', pretrained=False)
    teacher.train()
    object.__setattr__(student, '_anchor_teacher', teacher)
    student.train()
    heatmaps = student._teacher_heatmaps(torch.zeros(1, 3, 64, 64))
    assert heatmaps is not None
    assert not teacher.training
