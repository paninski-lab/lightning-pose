"""Test the registry of models published on the Hugging Face Hub."""

import pytest

from lightning_pose.models import checkpoint, hub


class TestRegistry:

    def test_aliases_point_at_published_models(self):
        """An alias names a canonical model, never another alias or a missing one."""
        assert set(hub.ALIASES.values()) <= set(hub.MODELS)
        assert not set(hub.ALIASES) & set(hub.MODELS)

    def test_known_names_has_models_and_aliases(self):
        assert {
            'mightymouse',
            'mightymouse-base',
            'mightymouse-small',
            'mightymouse-v14-base',
            'mightymouse-v14-small',
        } <= set(hub.known_names())


class TestCanonicalName:

    def test_alias_resolves(self):
        assert hub.canonical_name('mightymouse') == 'mightymouse-v14-base'
        assert hub.canonical_name('mightymouse-base') == 'mightymouse-v14-base'
        assert hub.canonical_name('mightymouse-small') == 'mightymouse-v14-small'

    def test_canonical_name_is_itself(self):
        assert hub.canonical_name('mightymouse-v14-base') == 'mightymouse-v14-base'

    def test_unknown_is_none(self):
        assert hub.canonical_name('mightymouse-v99-base') is None


class TestDownload:

    def test_downloads_the_canonical_repo(self, mocker, tmp_path):
        snapshot = mocker.patch('huggingface_hub.snapshot_download', return_value=str(tmp_path))
        assert hub.download('mightymouse') == tmp_path
        args, kwargs = snapshot.call_args
        assert args == ('paninski-lab/mightymouse-v14-base',)
        # only what is needed to run the model
        assert checkpoint.SAFETENSORS_NAME in kwargs['allow_patterns']
        assert checkpoint.BACKBONE_CONFIG_NAME in kwargs['allow_patterns']
        assert 'config.yaml' in kwargs['allow_patterns']

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match='unknown model'):
            hub.download('nope')


class TestOutputDirFor:
    """Test the function output_dir_for."""

    def test_appends_canonical_name(self, tmp_path):
        assert hub.output_dir_for('mightymouse-v14-base', tmp_path) == (
            tmp_path / 'mightymouse-v14-base'
        )

    def test_alias_resolves_to_canonical_name(self, tmp_path):
        assert hub.output_dir_for('mightymouse', tmp_path) == tmp_path / hub.ALIASES['mightymouse']

    def test_unknown_name_raises(self, tmp_path):
        with pytest.raises(ValueError, match='unknown model'):
            hub.output_dir_for('not-a-model', tmp_path)
