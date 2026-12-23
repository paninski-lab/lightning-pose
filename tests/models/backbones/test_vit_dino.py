"""Test the DINO vision encoder wrapper."""

import pytest
import torch
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from lightning_pose.models.backbones.vit_dino import VisionEncoderDino


def tiny_dinov3_config() -> dict:
    """Architecture of a DINOv3 ViT small enough to build in a test."""
    return AutoConfig.for_model(
        'dinov3_vit',
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
    ).to_dict()


@pytest.fixture
def no_hub(mocker):
    """Fail the test if anything tries to reach the pre-trained repo."""
    def fail(*args, **kwargs):
        raise AssertionError('tried to download from the hub')

    mocker.patch('transformers.AutoModel.from_pretrained', side_effect=fail)
    mocker.patch('transformers.AutoConfig.from_pretrained', side_effect=fail)


class TestVisionEncoderDino:

    def test_builds_from_config_without_the_hub(self, no_hub):
        encoder = VisionEncoderDino(
            'facebook/dinov3-vitb16-pretrain-lvd1689m', pretrained_patch_size=16,
            pretrained=False, config=tiny_dinov3_config(),
        )
        out = encoder(torch.randn(1, 3, 64, 64))
        # patch size 16: a 4 x 4 grid of 16-dim features
        assert out.shape == (1, 16, 4, 4)

    def test_config_round_trip_gives_same_architecture(self, no_hub):
        first = VisionEncoderDino(
            'x', pretrained_patch_size=16, pretrained=False, config=tiny_dinov3_config(),
        )
        second = VisionEncoderDino(
            'x', pretrained_patch_size=16, pretrained=False, config=first.get_config(),
        )
        assert first.state_dict().keys() == second.state_dict().keys()
        assert all(
            v.shape == second.state_dict()[k].shape for k, v in first.state_dict().items()
        )

    def test_pretrained_downloads_from_the_hub(self, mocker):
        config_class = CONFIG_MAPPING['dinov3_vit']
        from transformers import AutoModel

        tiny = AutoModel.from_config(config_class.from_dict(tiny_dinov3_config()))
        from_pretrained = mocker.patch(
            'transformers.AutoModel.from_pretrained', return_value=tiny,
        )
        VisionEncoderDino('facebook/dinov3-vitb16-pretrain-lvd1689m', pretrained_patch_size=16)
        from_pretrained.assert_called_once_with('facebook/dinov3-vitb16-pretrain-lvd1689m')
