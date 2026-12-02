"""Source-dataset identity for corpora merged from several labeled datasets.

A :class:`Corpus` is the single object that knows a labeled set is a union of named source
datasets (``data.dataset_names``). A dataset holds ``corpus: Corpus | None``; ``None`` is stock
Lightning Pose and every multi-dataset behavior is then absent. The corpus owns:

- the registry of dataset names and the per-example ``dataset_ids`` / ``session_ids`` parsed from
  ``labeled-data/<dataset>/<session>/<frame>`` image paths (:meth:`Corpus.bind`);
- optional per-dataset augmentation pipelines (:meth:`Corpus.transform_for`);
- the dataset-stratified train/val/test split (:meth:`Corpus.split_indices`);
- per-dataset statistics for the temperature sampler (:meth:`Corpus.mean_by_dataset`);
- the reproducibility manifest of a split (:meth:`Corpus.manifest`).

Datasets only call ``bind``, ``transform_for``, ``append_resize`` and ``without_transforms``; the
data module calls the rest. Anything else that is multi-dataset specific should be added here
rather than as another attribute on a dataset or data module.
"""

import copy
import logging
from pathlib import Path

import imgaug.augmenters as iaa
import torch

from lightning_pose.data.utils import split_sizes_from_probabilities

logger = logging.getLogger(__name__)

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []


class Corpus:
    """Registry of source datasets and the per-example identity derived from image paths.

    Construct with the registry (and optional per-dataset pipelines), then :meth:`bind` to the
    image paths of one labeled dataset; datasets do the binding in their constructor.
    """

    def __init__(
        self,
        dataset_names: list[str],
        transforms: dict[str, iaa.Sequential] | None = None,
    ) -> None:
        """Initialize an unbound corpus.

        Args:
            dataset_names: explicit ordered registry of source-dataset names; a dataset's id is
                its index in this list, never its order of appearance in a CSV.
            transforms: optional mapping from dataset name to a dataset-specific imgaug
                pipeline; frames from a listed dataset are augmented with their own pipeline,
                all others use the dataset's global one. Stripped for validation and test by
                :meth:`without_transforms`.

        Raises:
            ValueError: if ``dataset_names`` is empty or ``transforms`` names a dataset that is
                not in the registry.
        """
        if not dataset_names:
            raise ValueError('a corpus needs at least one dataset name')
        self.dataset_names = list(dataset_names)
        if transforms is not None:
            unknown = set(transforms) - set(self.dataset_names)
            if unknown:
                raise ValueError(
                    f'per-dataset transforms name {sorted(unknown)} not present in '
                    f'dataset_names {self.dataset_names}'
                )
        self.transforms = transforms
        self._dataset_ids: torch.Tensor | None = None
        self._session_ids: list[str] | None = None

    @property
    def dataset_ids(self) -> torch.Tensor:
        """Long tensor ``(num_examples,)``: each example's index into ``dataset_names``."""
        if self._dataset_ids is None:
            raise RuntimeError('corpus is not bound to image paths; call bind() first')
        return self._dataset_ids

    @property
    def session_ids(self) -> list[str]:
        """``<dataset>/<session>`` string of every example, aligned with ``dataset_ids``."""
        if self._session_ids is None:
            raise RuntimeError('corpus is not bound to image paths; call bind() first')
        return self._session_ids

    def bind(self, image_names: list[str]) -> None:
        """Parse per-example dataset and session identity from labeled-data image paths.

        Args:
            image_names: image paths from the label CSV, each of the form
                ``labeled-data/<dataset>/<session>/<frame>``.

        Raises:
            ValueError: if any path does not match the expected structure, or names a dataset
                absent from the registry.
        """
        name_to_id = {name: idx for idx, name in enumerate(self.dataset_names)}
        dataset_ids = torch.empty(len(image_names), dtype=torch.long)
        session_ids: list[str] = []
        for idx, img_name in enumerate(image_names):
            parts = Path(img_name).parts
            if len(parts) < 4 or parts[0] != 'labeled-data':
                raise ValueError(
                    f'cannot parse dataset identity from image path "{img_name}"; expected '
                    f'"labeled-data/<dataset>/<session>/<frame>" when dataset_names is set'
                )
            dataset, session = parts[1], parts[2]
            if dataset not in name_to_id:
                raise ValueError(
                    f'image path "{img_name}" names dataset "{dataset}", which is not in '
                    f'dataset_names {self.dataset_names}; ids are never assigned from '
                    f'appearance order, so every dataset in the CSV must be declared explicitly'
                )
            dataset_ids[idx] = name_to_id[dataset]
            session_ids.append(f'{dataset}/{session}')
        self._dataset_ids = dataset_ids
        self._session_ids = session_ids

    def transform_for(self, idx: int, default: iaa.Sequential | None) -> iaa.Sequential | None:
        """Return the imgaug pipeline for one example: its dataset's own, else ``default``.

        Args:
            idx: index of the example in the bound image list.
            default: the pipeline used when the example's dataset has no pipeline of its own.

        Returns:
            the example's source dataset's pipeline when one is configured, else ``default``.
        """
        if self.transforms is None:
            return default
        name = self.dataset_names[int(self.dataset_ids[idx])]
        return self.transforms.get(name, default)

    def append_resize(self, height: int, width: int) -> None:
        """Append the final resize to every per-dataset pipeline.

        Args:
            height: target image height
            width: target image width
        """
        if self.transforms is not None:
            for transform in self.transforms.values():
                transform.add(iaa.Resize({'height': height, 'width': width}))

    def without_transforms(self) -> 'Corpus':
        """Return a copy that shares identity but has no per-dataset pipelines (val/test)."""
        stripped = copy.copy(self)
        stripped.transforms = None
        return stripped

    def split_indices(
        self,
        train_probability: float,
        val_probability: float | None,
        test_probability: float | None,
        generator: torch.Generator,
    ) -> tuple[list[int], list[int], list[int]]:
        """Select train/val/test indices, applying the split probabilities within each dataset.

        Every source dataset is represented in train and val at the same proportions
        regardless of its size. Datasets are visited in registry-id order, so the split is
        deterministic given ``generator``. The concatenated train list is reshuffled so that
        positional subsampling (``train_frames``) draws uniformly across datasets rather than
        from whichever comes first.

        Args:
            train_probability: fraction of each dataset's frames used for training
            val_probability: fraction used for validation
            test_probability: fraction used for testing
            generator: seeded generator controlling all shuffling

        Returns:
            tuple of (train, val, test) index lists into the bound image list.

        Raises:
            ValueError: if a dataset is too small to give at least one train and one val frame.
        """
        dataset_ids = self.dataset_ids
        train_idxs: list[int] = []
        val_idxs: list[int] = []
        test_idxs: list[int] = []
        for dataset_id in torch.unique(dataset_ids, sorted=True):
            idxs = torch.nonzero(dataset_ids == dataset_id).flatten()
            perm = idxs[torch.randperm(len(idxs), generator=generator)]
            name = self.dataset_names[int(dataset_id)]
            try:
                n_train, n_val, _n_test = split_sizes_from_probabilities(
                    len(idxs),
                    train_probability=train_probability,
                    val_probability=val_probability,
                    test_probability=test_probability,
                )
            except ValueError as e:
                raise ValueError(
                    f'stratified split -- dataset "{name}" has {len(idxs)} labeled frame(s); '
                    f'every source dataset needs at least one train and one validation frame'
                ) from e
            train_idxs += perm[:n_train].tolist()
            val_idxs += perm[n_train:n_train + n_val].tolist()
            test_idxs += perm[n_train + n_val:].tolist()
            logger.info(
                f'stratified split -- {name}: '
                f'train {n_train}, val {n_val}, test {len(idxs) - n_train - n_val}'
            )

        # reshuffle so positional subsampling (train_frames) is not biased by source order
        order = torch.randperm(len(train_idxs), generator=generator)
        train_idxs = [train_idxs[i] for i in order]
        return train_idxs, val_idxs, test_idxs

    def mean_by_dataset(self, idxs: list[int], values: torch.Tensor) -> torch.Tensor:
        """Mean of a per-example quantity within each dataset, over a subset of examples.

        Args:
            idxs: indices of the examples to include (e.g. the training split)
            values: per-example values aligned with ``idxs``, shape ``(len(idxs),)``

        Returns:
            double tensor ``(num_datasets,)``; datasets absent from ``idxs`` get 0.
        """
        ids = self.dataset_ids[idxs]
        mean = torch.zeros(len(self.dataset_names), dtype=torch.double)
        for dataset_id in range(len(self.dataset_names)):
            mask = ids == dataset_id
            if mask.any():
                mean[dataset_id] = values[mask].double().mean()
        return mean

    def manifest(
        self,
        splits: dict[str, list[int]],
        image_names: list[str],
        torch_seed: int,
    ) -> dict:
        """Reproducibility manifest of a split.

        Records the split seed, the registry, per-split per-dataset counts, and the exact image
        names in each split, so downstream consumers (the temperature sampler's ``k̄_d``,
        evaluation) are reproducible from the manifest alone.

        Args:
            splits: mapping from split name to its indices into ``image_names``
            image_names: image paths aligned with the bound image list
            torch_seed: seed used for the split

        Returns:
            JSON-serializable dictionary.
        """
        num_datasets = len(self.dataset_names)
        out: dict = {'torch_seed': torch_seed, 'dataset_names': list(self.dataset_names)}
        for split, idxs in splits.items():
            counts = torch.bincount(self.dataset_ids[idxs], minlength=num_datasets)
            out[split] = {
                'n': len(idxs),
                'per_dataset': {
                    name: int(count)
                    for name, count in zip(self.dataset_names, counts, strict=True)
                },
                'image_names': [image_names[i] for i in idxs],
            }
        return out
