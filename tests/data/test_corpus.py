"""Tests for the multi-dataset Corpus."""

import imgaug.augmenters as iaa
import pytest
import torch

from lightning_pose.data.corpus import Corpus
from lightning_pose.data.utils import split_sizes_from_probabilities

NAMES = [
    'labeled-data/b/s1/img0.png',
    'labeled-data/a/s2/img1.png',
    'labeled-data/b/s3/img2.png',
]


def _bound_corpus(frames_per_dataset: list[int]) -> Corpus:
    """Corpus over datasets ``ds0, ds1, ...`` with the given frame counts."""
    corpus = Corpus([f'ds{i}' for i in range(len(frames_per_dataset))])
    corpus.bind([
        f'labeled-data/ds{i}/session/img{j:03d}.png'
        for i, count in enumerate(frames_per_dataset)
        for j in range(count)
    ])
    return corpus


class TestInit:
    """Test the constructor Corpus.__init__."""

    def test_init_empty_registry(self):
        with pytest.raises(ValueError, match='at least one dataset name'):
            Corpus([])

    def test_init_transforms_unknown_dataset(self):
        with pytest.raises(ValueError, match='not present in dataset_names'):
            Corpus(['a'], transforms={'z': iaa.Sequential([])})

    def test_init_unbound_identity_raises(self):
        corpus = Corpus(['a'])
        with pytest.raises(RuntimeError, match='bind'):
            _ = corpus.dataset_ids
        with pytest.raises(RuntimeError, match='bind'):
            _ = corpus.session_ids


class TestBind:
    """Test the method Corpus.bind."""

    def test_bind_ids_follow_registry(self):
        corpus = Corpus(['a', 'b'])
        corpus.bind(NAMES)
        assert corpus.dataset_ids.tolist() == [1, 0, 1]
        assert corpus.session_ids == ['b/s1', 'a/s2', 'b/s3']

    def test_bind_unknown_dataset(self):
        with pytest.raises(ValueError, match='not in dataset_names'):
            Corpus(['a']).bind(['labeled-data/c/s/img.png'])

    def test_bind_bad_path(self):
        with pytest.raises(ValueError, match='cannot parse dataset identity'):
            Corpus(['a']).bind(['labeled-data/a/img.png'])


class TestTransformFor:
    """Test the method Corpus.transform_for."""

    @staticmethod
    def _corpus(transforms: dict | None) -> Corpus:
        corpus = Corpus(['a', 'b', 'c'], transforms=transforms)
        corpus.bind([f'labeled-data/{name}/s/img.png' for name in 'abc'])
        return corpus

    def test_transform_for_listed_dataset_uses_own_pipeline(self):
        corpus = self._corpus({'b': 'pipeline_b'})  # type: ignore[dict-item]
        assert corpus.transform_for(1, 'global') == 'pipeline_b'  # type: ignore[arg-type]

    def test_transform_for_unlisted_dataset_uses_default(self):
        corpus = self._corpus({'b': 'pipeline_b'})  # type: ignore[dict-item]
        assert corpus.transform_for(0, 'global') == 'global'  # type: ignore[arg-type]
        assert corpus.transform_for(2, 'global') == 'global'  # type: ignore[arg-type]

    def test_transform_for_without_transforms_uses_default(self):
        assert self._corpus(None).transform_for(1, 'global') == 'global'  # type: ignore[arg-type]


class TestAppendResize:
    """Test the method Corpus.append_resize."""

    def test_append_resize_extends_every_pipeline(self):
        transforms = {'a': iaa.Sequential([iaa.Fliplr(0.5)]), 'b': iaa.Sequential([])}
        corpus = Corpus(['a', 'b'], transforms=transforms)
        corpus.append_resize(8, 16)
        assert len(transforms['a']) == 2
        assert len(transforms['b']) == 1
        assert str(transforms['a'][-1]).startswith('Resize')

    def test_append_resize_without_transforms_is_noop(self):
        Corpus(['a']).append_resize(8, 16)


class TestWithoutTransforms:
    """Test the method Corpus.without_transforms."""

    def test_without_transforms_keeps_identity_and_drops_pipelines(self):
        corpus = Corpus(['a', 'b'], transforms={'a': iaa.Sequential([])})
        corpus.bind(NAMES)
        stripped = corpus.without_transforms()
        assert stripped.transforms is None
        assert stripped.dataset_ids.tolist() == corpus.dataset_ids.tolist()
        assert corpus.transforms is not None


class TestSplitIndices:
    """Test the method Corpus.split_indices."""

    @staticmethod
    def _split(corpus: Corpus, seed: int = 42):
        return corpus.split_indices(0.8, 0.1, 0.1, torch.Generator().manual_seed(seed))

    def test_split_indices_stratified_by_dataset(self):
        corpus = _bound_corpus([100, 20])
        splits = self._split(corpus)
        sizes = [split_sizes_from_probabilities(n, 0.8, 0.1, 0.1) for n in (100, 20)]
        for split, idxs in enumerate(splits):
            counts = torch.bincount(corpus.dataset_ids[idxs], minlength=2).tolist()
            assert counts == [sizes[0][split], sizes[1][split]]
        assert sorted(sum(splits, [])) == list(range(120))

    def test_split_indices_deterministic_given_seed(self):
        corpus = _bound_corpus([50, 30])
        assert self._split(corpus, seed=1) == self._split(corpus, seed=1)
        assert self._split(corpus, seed=1) != self._split(corpus, seed=2)

    def test_split_indices_train_is_shuffled_across_datasets(self):
        corpus = _bound_corpus([100, 100])
        train, _, _ = self._split(corpus)
        # without the final reshuffle the first half of train would be dataset 0 only
        first_half = corpus.dataset_ids[train[: len(train) // 2]]
        assert 0 < int((first_half == 1).sum()) < len(first_half)

    def test_split_indices_names_dataset_too_small_to_split(self):
        with pytest.raises(ValueError, match='dataset "ds1" has 1 labeled frame'):
            self._split(_bound_corpus([100, 1]))


class TestMeanByDataset:
    """Test the method Corpus.mean_by_dataset."""

    def test_mean_by_dataset_means_within_datasets(self):
        corpus = _bound_corpus([3, 2, 2])
        idxs = [0, 1, 3, 4]  # two frames of ds0 and two of ds1; none of ds2
        values = torch.tensor([1.0, 3.0, 10.0, 20.0])
        assert corpus.mean_by_dataset(idxs, values).tolist() == [2.0, 15.0, 0.0]


class TestManifest:
    """Test the method Corpus.manifest."""

    def test_manifest_counts_and_names(self):
        corpus = Corpus(['a', 'b'])
        corpus.bind(NAMES)
        manifest = corpus.manifest({'train': [0, 1], 'val': [2]}, NAMES, torch_seed=7)
        assert manifest['torch_seed'] == 7
        assert manifest['dataset_names'] == ['a', 'b']
        assert manifest['train'] == {
            'n': 2, 'per_dataset': {'a': 1, 'b': 1}, 'image_names': NAMES[:2],
        }
        assert manifest['val']['per_dataset'] == {'a': 0, 'b': 1}
