"""Test finding, reading, writing and loading model weights."""

import logging
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lightning_pose.models import checkpoint


class TestResolve:
    """Test finding the weights file of a model."""

    def test_no_checkpoints(self, tmp_path: Path):
        """No checkpoint files found."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "tb_logs"

        (base_path / logging_dir_name / model_name / "version_0" / "checkpoints").mkdir(
            parents=True
        )

        result = checkpoint.resolve(base_path, model_name, logging_dir_name)
        assert result is None

    def test_one_best_checkpoint(self, tmp_path: Path):
        """Exactly one "best" checkpoint found in the latest version."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "tb_logs"

        # Create older version checkpoints
        (base_path / logging_dir_name / model_name / "version_0" / "checkpoints").mkdir(
            parents=True
        )
        (base_path / logging_dir_name / model_name / "version_0"
         / "checkpoints" / "epoch=10-step=100.ckpt").touch()

        # Create latest version checkpoints with one best
        latest_version_path = (
            base_path / logging_dir_name / model_name / "version_1" / "checkpoints"
        )
        latest_version_path.mkdir(parents=True)
        (latest_version_path / "epoch=5-step=50.ckpt").touch()
        expected_ckpt = latest_version_path / "epoch=12-step=120-best.ckpt"
        expected_ckpt.touch()

        result = checkpoint.resolve(base_path, model_name, logging_dir_name)
        assert result == expected_ckpt

    def test_multiple_best_checkpoints(self, tmp_path: Path, caplog):
        """Multiple "best" checkpoints found in the latest version."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "tb_logs"

        latest_version_path = (
            base_path / logging_dir_name / model_name / "version_1" / "checkpoints"
        )
        latest_version_path.mkdir(parents=True)
        (latest_version_path / "epoch=5-step=50-best.ckpt").touch()
        expected_ckpt = latest_version_path / "epoch=12-step=120-best.ckpt"
        expected_ckpt.touch()

        with caplog.at_level(logging.WARNING):
            result = checkpoint.resolve(base_path, model_name, logging_dir_name)

        assert result == expected_ckpt
        assert any("Multiple 'best' checkpoint files found" in r.message for r in caplog.records)

    def test_highest_step_count(self, tmp_path: Path, caplog):
        """No "best" checkpoint, but multiple checkpoints, pick the one with highest step."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "tb_logs"

        # Create older version checkpoints
        (base_path / logging_dir_name / model_name / "version_0" / "checkpoints").mkdir(
            parents=True
        )
        (base_path / logging_dir_name / model_name / "version_0"
         / "checkpoints" / "epoch=10-step=100.ckpt").touch()

        # Create latest version checkpoints without a best, but with varying steps
        latest_version_path = (
            base_path / logging_dir_name / model_name / "version_1" / "checkpoints"
        )
        latest_version_path.mkdir(parents=True)
        (latest_version_path / "epoch=5-step=50.ckpt").touch()
        expected_ckpt = latest_version_path / "epoch=12-step=120.ckpt"
        (latest_version_path / "epoch=12-step=120.ckpt").touch()
        (latest_version_path / "epoch=11-step=110.ckpt").touch()

        with caplog.at_level(logging.WARNING):
            result = checkpoint.resolve(base_path, model_name, logging_dir_name)
        assert result == expected_ckpt
        assert any("No 'best' checkpoint found" in r.message for r in caplog.records)

    def test_single_checkpoint_no_best(self, tmp_path: Path, caplog):
        """No "best" checkpoint, and only one checkpoint file in the latest version."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "tb_logs"

        # Create older version checkpoints
        (base_path / logging_dir_name / model_name / "version_0" / "checkpoints").mkdir(
            parents=True
        )
        (base_path / logging_dir_name / model_name / "version_0"
         / "checkpoints" / "epoch=10-step=100.ckpt").touch()

        # Create latest version with only one checkpoint, no best
        latest_version_path = (
            base_path / logging_dir_name / model_name / "version_1" / "checkpoints"
        )
        latest_version_path.mkdir(parents=True)
        expected_ckpt = latest_version_path / "epoch=5-step=50.ckpt"
        expected_ckpt.touch()

        with caplog.at_level(logging.WARNING):
            result = checkpoint.resolve(base_path, model_name, logging_dir_name)
        assert result == expected_ckpt
        assert any("No 'best' checkpoint found" in r.message for r in caplog.records)

    def test_cannot_parse_step(self, tmp_path: Path, caplog):
        """No "best" checkpoint, multiple checkpoints, but step count cannot be parsed."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "tb_logs"

        # Create latest version with multiple checkpoints, no best, and unparsable steps
        latest_version_path = (
            base_path / logging_dir_name / model_name / "version_1" / "checkpoints"
        )
        latest_version_path.mkdir(parents=True)
        (latest_version_path / "model_v1_A.ckpt").touch()
        (latest_version_path / "model_v1_B.ckpt").touch()

        with caplog.at_level(logging.WARNING):
            with pytest.raises(ValueError, match="cannot parse step counts to determine latest"):
                checkpoint.resolve(base_path, model_name, logging_dir_name)
        assert any("No 'best' checkpoint found" in r.message for r in caplog.records)

    def test_custom_logging_dir_name(self, tmp_path: Path):
        """Different `logging_dir_name`."""
        base_path = tmp_path / "project"
        model_name = "my_model"
        logging_dir_name = "my_custom_logs"

        # Create directory structure with custom logging_dir_name
        latest_version_path = (
            base_path / logging_dir_name / model_name / "version_0" / "checkpoints"
        )
        latest_version_path.mkdir(parents=True)
        expected_ckpt = latest_version_path / "epoch=1-step=10-best.ckpt"
        expected_ckpt.touch()

        result = checkpoint.resolve(base_path, model_name, logging_dir_name)
        assert result == expected_ckpt

    def test_file_returned_as_is(self, tmp_path: Path):
        ckpt = tmp_path / 'weights.ckpt'
        ckpt.touch()
        assert checkpoint.resolve(ckpt) == ckpt

    def test_exported_model_dir(self, tmp_path: Path):
        (tmp_path / checkpoint.SAFETENSORS_NAME).touch()
        assert checkpoint.resolve(tmp_path) == tmp_path / checkpoint.SAFETENSORS_NAME

    def test_without_model_name_searches_below_dir(self, tmp_path: Path):
        """The model.checkpoint directory case: no model_name, same rule as with one."""
        ckpt_dir = tmp_path / 'tb_logs' / 'a' / 'version_0' / 'checkpoints'
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / 'epoch=1-step=10.ckpt').touch()
        expected = ckpt_dir / 'epoch=2-step=20-best.ckpt'
        expected.touch()
        assert checkpoint.resolve(tmp_path) == expected

    def test_ignores_version_in_parent_dirs(self, tmp_path: Path):
        """A model dir that happens to be called version_9 does not outrank version_1 inside it."""
        base = tmp_path / 'version_9'
        for v in (0, 1):
            d = base / 'tb_logs' / 'm' / f'version_{v}' / 'checkpoints'
            d.mkdir(parents=True)
            (d / f'epoch=1-step={v}-best.ckpt').touch()
        result = checkpoint.resolve(base, 'm')
        assert result is not None and 'version_1' in result.parts

    def test_nothing_found(self, tmp_path: Path):
        assert checkpoint.resolve(tmp_path) is None


class TestReadBackboneConfig:

    def test_none_when_not_shipped(self, tmp_path: Path):
        (tmp_path / checkpoint.SAFETENSORS_NAME).touch()
        assert checkpoint.read_backbone_config(tmp_path / checkpoint.SAFETENSORS_NAME) is None

    def test_reads_config_next_to_weights(self, tmp_path: Path):
        (tmp_path / checkpoint.BACKBONE_CONFIG_NAME).write_text('{"hidden_size": 16}')
        weights = tmp_path / checkpoint.SAFETENSORS_NAME
        assert checkpoint.read_backbone_config(weights) == {'hidden_size': 16}


class TestRemapLegacyKeys:

    def test_renames_upsampling_layers(self):
        sd = {'upsampling_layers.0.weight': torch.zeros(1), 'backbone.x': torch.zeros(1)}
        assert checkpoint.remap_legacy_keys(sd) is True
        assert set(sd) == {'head.upsampling_layers.0.weight', 'backbone.x'}

    def test_current_layout_untouched(self):
        sd = {'head.upsampling_layers.0.weight': torch.zeros(1)}
        assert checkpoint.remap_legacy_keys(sd) is False
        assert set(sd) == {'head.upsampling_layers.0.weight'}


class TestRead:

    def test_reads_ckpt_and_safetensors_alike(self, tmp_path: Path):
        sd = {'w': torch.arange(6.0).reshape(2, 3)}
        torch.save({'state_dict': sd, 'optimizer_states': [1]}, tmp_path / 'a.ckpt')
        save_file(sd, str(tmp_path / 'a.safetensors'))
        from_ckpt = checkpoint.read(tmp_path / 'a.ckpt')
        from_st = checkpoint.read(tmp_path / 'a.safetensors')
        assert 'optimizer_states' in from_ckpt
        assert set(from_st) == {'state_dict'}
        assert torch.equal(from_ckpt['state_dict']['w'], from_st['state_dict']['w'])

    def test_falls_back_to_weights_only_false(self, tmp_path: Path, mocker):
        """A checkpoint that holds non-tensor objects is read in a second attempt."""
        torch.save({'state_dict': {'w': torch.zeros(1)}}, tmp_path / 'a.ckpt')
        calls = []
        original_load = torch.load

        def patched_load(*args, **kwargs):
            calls.append(kwargs.get('weights_only'))
            if len(calls) == 1:
                raise Exception('cannot load')
            return original_load(*args, **kwargs)

        mocker.patch('lightning_pose.models.checkpoint.torch.load', side_effect=patched_load)
        assert 'state_dict' in checkpoint.read(tmp_path / 'a.ckpt')
        assert calls == [None, False]


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 3)


class TestLoadInto:
    """The partial-load policy; get_model's use of it is covered in test_factory.py."""

    def test_strict_raises_on_missing_key(self):
        sd = {k: v for k, v in _Tiny().state_dict().items() if not k.startswith('head')}
        with pytest.raises(RuntimeError):
            checkpoint.load_into(_Tiny(), sd, source='x', strict=True)

    def test_strict_loads_complete_state(self):
        src, dst = _Tiny(), _Tiny()
        checkpoint.load_into(dst, src.state_dict(), source='x', strict=True)
        assert torch.equal(src.head.weight, dst.head.weight)

    def test_partial_warns_and_loads_the_rest(self, caplog):
        src, dst = _Tiny(), _Tiny()
        sd = {k: v for k, v in src.state_dict().items() if not k.startswith('head')}
        sd['extra.weight'] = torch.zeros(1)
        with caplog.at_level(logging.WARNING):
            checkpoint.load_into(dst, sd, source='x')
        assert torch.equal(src.backbone.weight, dst.backbone.weight)
        assert any('only partly matches' in r.message for r in caplog.records)

    def test_partial_raises_under_anchor(self):
        sd = {k: v for k, v in _Tiny().state_dict().items() if not k.startswith('head')}
        with pytest.raises(RuntimeError, match='weights are not in it'):
            checkpoint.load_into(_Tiny(), sd, source='x', anchor=True)

    def test_shape_mismatch_falls_back_to_backbone(self, caplog):
        src, dst = _Tiny(), _Tiny()
        sd = src.state_dict()
        sd['head.weight'] = torch.zeros(1)
        head_before = dst.head.weight.clone()
        with caplog.at_level(logging.WARNING):
            checkpoint.load_into(dst, sd, source='x')
        assert torch.equal(src.backbone.weight, dst.backbone.weight)
        assert torch.equal(head_before, dst.head.weight)
        assert any('BACKBONE weights only' in r.message for r in caplog.records)

    def test_shape_mismatch_raises_under_anchor(self):
        sd = _Tiny().state_dict()
        sd['head.weight'] = torch.zeros(1)
        with pytest.raises(RuntimeError, match='does not match this model'):
            checkpoint.load_into(_Tiny(), sd, source='x', anchor=True)


class TestExportSafetensors:

    def test_export_roundtrip(self, tmp_path: Path):
        sd = {'a.weight': torch.randn(3, 3), 'b.bias': torch.randn(3)}
        torch.save({'state_dict': sd, 'optimizer_states': [torch.zeros(9)]}, tmp_path / 'm.ckpt')
        (tmp_path / 'config.yaml').write_text('model: {}\n')
        out = checkpoint.export_safetensors(
            tmp_path / 'm.ckpt', tmp_path / 'config.yaml', tmp_path / 'hub',
        )
        assert sorted(p.name for p in out.iterdir()) == ['config.yaml', 'model.safetensors']
        weights = checkpoint.resolve(out)
        assert weights is not None
        loaded = checkpoint.read(weights)['state_dict']
        assert all(torch.equal(loaded[k], sd[k]) for k in sd)

    def test_export_writes_backbone_config(self, tmp_path: Path):
        torch.save({'state_dict': {'w': torch.zeros(1)}}, tmp_path / 'm.ckpt')
        (tmp_path / 'config.yaml').write_text('model: {}\n')
        out = checkpoint.export_safetensors(
            tmp_path / 'm.ckpt', tmp_path / 'config.yaml', tmp_path / 'hub',
            backbone_config={'hidden_size': 16},
        )
        assert sorted(p.name for p in out.iterdir()) == [
            'backbone_config.json', 'config.yaml', 'model.safetensors',
        ]
        weights = checkpoint.resolve(out)
        assert weights is not None
        assert checkpoint.read_backbone_config(weights) == {'hidden_size': 16}
