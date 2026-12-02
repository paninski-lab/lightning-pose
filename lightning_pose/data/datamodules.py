"""Data modules split a dataset into train, val, and test modules.

:class:`BaseDataModule` wraps a labeled dataset and splits it via ``_setup``.
:class:`UnlabeledDataModule` (extends ``BaseDataModule``) additionally builds a DALI video
dataloader for semi-supervised training.

**Split logic** (``BaseDataModule._setup``): the data module never inspects augmentations
itself. When ``dataset.has_augmentation`` is False, all three splits share one underlying
dataset object (cheap path). Otherwise the train split gets a deep copy and val/test get
``dataset.for_eval()`` copies with every training-only augmentation stripped. A new augmentation
therefore only has to be reflected in the datasets' ``has_augmentation``/``for_eval`` -- see
``datasets.py``'s module docstring for the full "adding a keypoint-affecting augmentation"
recipe.
"""

from __future__ import annotations

import copy
import logging
import os
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from lightning_pose.data.datasets import (
        BaseTrackingDataset,
        HeatmapDataset,
        MultiviewHeatmapDataset,
    )

import lightning.pytorch as pl
import torch
from lightning.pytorch.utilities import CombinedLoader
from omegaconf import DictConfig, ListConfig
from torch.utils.data import DataLoader, Subset, random_split

from lightning_pose.data.datatypes import SemiSupervisedDataLoaderDict
from lightning_pose.data.samplers import TemperatureSampler
from lightning_pose.data.utils import (
    compute_num_train_frames,
    split_sizes_from_probabilities,
)
from lightning_pose.utils.io_video import normalize_video_paths

logger = logging.getLogger(__name__)

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []


class BaseDataModule(pl.LightningDataModule):
    """Splits a labeled dataset into train, val, and test data loaders."""

    def __init__(
        self,
        dataset: BaseTrackingDataset | HeatmapDataset | MultiviewHeatmapDataset,
        train_batch_size: int = 16,
        val_batch_size: int = 16,
        test_batch_size: int = 1,
        num_workers: int | None = None,
        train_probability: float = 0.8,
        val_probability: float | None = None,
        test_probability: float | None = None,
        train_frames: float | int | None = None,
        torch_seed: int = 42,
        sampling_temperature: float | None = None,
    ) -> None:
        """Data module splits a dataset into train, val, and test data loaders.

        Args:
            dataset: base dataset to be split into train/val/test
            train_batch_size: number of samples of training batches
            val_batch_size: number of samples in validation batches
            test_batch_size: number of samples in test batches
            num_workers: number of threads used for prefetching data
            train_probability: fraction of full dataset used for training
            val_probability: fraction of full dataset used for validation
            test_probability: fraction of full dataset used for testing
            train_frames: if integer, select this number of training frames
                from the initially selected train frames (defined by
                `train_probability`); if float, must be between 0 and 1
                (exclusive) and defines the fraction of the initially selected
                train frames
            torch_seed: control data splits
            sampling_temperature: multi-dataset sampling temperature over supervision
                mass (see :class:`~lightning_pose.data.samplers.TemperatureSampler`).
                None or 1 keeps the stock shuffled loader; values > 1 require the
                dataset to carry ``dataset_ids`` (i.e. ``data.dataset_names`` set).

        """
        super().__init__()
        self.dataset = dataset
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        if num_workers is not None:
            self.num_workers = num_workers
        else:
            slurm_cpus = os.getenv("SLURM_CPUS_PER_TASK")
            if slurm_cpus:
                self.num_workers = int(slurm_cpus)
            else:
                # Fallback to os.cpu_count()
                self.num_workers = os.cpu_count() or 0
        self.train_probability = train_probability
        self.val_probability = val_probability
        self.test_probability = test_probability
        self.train_frames = train_frames
        self.train_dataset: Subset | None = None
        self.val_dataset: Subset | None = None
        self.test_dataset: Subset | None = None
        self.torch_seed = torch_seed
        self.sampling_temperature = sampling_temperature
        self.train_sampler = None
        self._setup()
        self._setup_train_sampler()

    def _setup(self) -> None:
        """Split the dataset into train, validation, and test subsets."""

        datalen = len(self.dataset)
        logger.info(f'number of labeled images in the full dataset (train+val+test): {datalen}')

        # select indices for each split; stratified by source dataset in multi-dataset mode
        train_idxs, val_idxs, test_idxs = self._split_indices()

        if not self.dataset.has_augmentation:
            # nothing to strip; subsets can share the same underlying dataset
            self.train_dataset = Subset(self.dataset, indices=train_idxs)
            self.val_dataset = Subset(self.dataset, indices=val_idxs)
            self.test_dataset = Subset(self.dataset, indices=test_idxs)
        else:
            # the subsets of a Subset-wrapped dataset all point to the same underlying object, so
            # val/test get their own copies with the training-only augmentations stripped
            self.train_dataset = Subset(copy.deepcopy(self.dataset), indices=train_idxs)
            self.val_dataset = Subset(self.dataset.for_eval(), indices=val_idxs)
            self.test_dataset = Subset(self.dataset.for_eval(), indices=test_idxs)

        # further subsample training data if desired
        if self.train_frames is not None:
            n_frames = compute_num_train_frames(len(self.train_dataset), self.train_frames)

            if n_frames < len(self.train_dataset):
                # split the data a second time to reflect further subsampling from
                # train_frames
                self.train_dataset.indices = self.train_dataset.indices[:n_frames]

        logger.info(
            f'dataset splits -- '
            f'train: {len(self.train_dataset)}, '
            f'val: {len(self.val_dataset)}, '
            f'test: {len(self.test_dataset)}'
        )

    def _split_indices(self) -> tuple[list[int], list[int], list[int]]:
        """Select train/val/test indices, stratified by source dataset when available.

        Without a corpus (stock Lightning Pose) this is the historical global ``random_split``
        with a generator seeded by ``torch_seed``, so existing splits are unchanged. With one,
        the split probabilities are applied within each source dataset
        (:meth:`~lightning_pose.data.corpus.Corpus.split_indices`).

        Returns:
            tuple of (train, val, test) index lists into the full dataset.
        """
        generator = torch.Generator().manual_seed(self.torch_seed)
        corpus = self.dataset.corpus
        if corpus is not None:
            return corpus.split_indices(
                train_probability=self.train_probability,
                val_probability=self.val_probability,
                test_probability=self.test_probability,
                generator=generator,
            )
        data_splits_list = split_sizes_from_probabilities(
            len(self.dataset),
            train_probability=self.train_probability,
            val_probability=self.val_probability,
            test_probability=self.test_probability,
        )
        splits = random_split(
            range(len(self.dataset)),  # type: ignore[arg-type]
            data_splits_list,
            generator=generator,
        )
        return tuple(list(s) for s in splits)  # type: ignore[return-value]

    def _setup_train_sampler(self) -> None:
        """Install a temperature sampler over the training subset when configured.

        No sampler is constructed for ``sampling_temperature`` None or 1: T=1 is
        frame-proportional sampling, which the stock ``shuffle=True`` loader already
        implements -- leaving that path untouched keeps the T=1 cell of a temperature
        sweep exactly identical to a stock run rather than merely equivalent.
        """
        T = self.sampling_temperature
        if T is None or T == 1:
            return

        corpus = self.dataset.corpus
        if corpus is None:
            raise ValueError(
                f'sampling_temperature={T} requires a multi-dataset corpus: set '
                f'data.dataset_names so per-example dataset ids are available'
            )
        if self.train_dataset is None:
            raise RuntimeError('the train/val/test split must exist before the sampler')

        # kbar_d: mean labeled keypoints per frame, from the train split only -- deriving it
        # from the full CSV would leak validation composition into the sampler
        train_idxs = list(self.train_dataset.indices)
        kbar = corpus.mean_by_dataset(
            train_idxs, self.dataset.labeled_per_frame(train_idxs),  # type: ignore[union-attr]
        )

        # yields positions within train_dataset (the Subset resolves them to full-dataset rows)
        self.train_sampler = TemperatureSampler(
            dataset_ids=corpus.dataset_ids[train_idxs],
            kbar=kbar,
            temperature=float(T),
            seed=self.torch_seed,
        )

    def split_manifest(self) -> dict | None:
        """Reproducibility manifest for multi-dataset runs; None in stock mode.

        See :meth:`~lightning_pose.data.corpus.Corpus.manifest`.
        """
        corpus = self.dataset.corpus
        if corpus is None:
            return None
        if self.train_dataset is None or self.val_dataset is None or self.test_dataset is None:
            raise RuntimeError('the train/val/test split must exist before its manifest')
        return corpus.manifest(
            splits={
                'train': list(self.train_dataset.indices),
                'val': list(self.val_dataset.indices),
                'test': list(self.test_dataset.indices),
            },
            image_names=self.dataset.image_names,  # type: ignore[union-attr]
            torch_seed=self.torch_seed,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Return the training dataloader with shuffling enabled.

        Returns:
            DataLoader wrapping the training subset.
        """
        if self.train_sampler is not None:
            # temperature sampling: the sampler owns example order (shuffle must be False);
            # it yields positions within train_dataset, whose indices the Subset resolves
            return DataLoader(
                self.train_dataset,  # type: ignore[arg-type]
                batch_size=self.train_batch_size,
                num_workers=self.num_workers,
                persistent_workers=True if self.num_workers > 0 else False,
                sampler=self.train_sampler,
            )
        return DataLoader(
            self.train_dataset,  # type: ignore[arg-type]
            batch_size=self.train_batch_size,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.torch_seed),
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Return the validation dataloader.

        Returns:
            DataLoader wrapping the validation subset.
        """
        return DataLoader(
            self.val_dataset,  # type: ignore[arg-type]
            batch_size=self.val_batch_size,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Return the test dataloader.

        Returns:
            DataLoader wrapping the test subset.
        """
        return DataLoader(
            self.test_dataset,  # type: ignore[arg-type]
            batch_size=self.test_batch_size,
            num_workers=self.num_workers,
        )

    def full_labeled_dataloader(self) -> torch.utils.data.DataLoader:
        """Return a dataloader covering the entire labeled dataset (all splits combined).

        Returns:
            DataLoader over the full underlying dataset.
        """
        return DataLoader(
            self.dataset,
            batch_size=self.val_batch_size,
            num_workers=self.num_workers,
        )


class UnlabeledDataModule(BaseDataModule):
    """Data module that contains labeled and unlabled data loaders."""

    def __init__(
        self,
        dataset: BaseTrackingDataset | HeatmapDataset | MultiviewHeatmapDataset,
        video_paths_list: list[str] | str,
        dali_config: dict | DictConfig | ListConfig,
        view_names: list[str] | None = None,
        train_batch_size: int = 16,
        val_batch_size: int = 16,
        test_batch_size: int = 1,
        num_workers: int | None = None,
        train_probability: float = 0.8,
        val_probability: float | None = None,
        test_probability: float | None = None,
        train_frames: float | None = None,
        torch_seed: int = 42,
        imgaug: Literal["default", "dlc", "dlc-top-down"] = "default",
    ) -> None:
        """Data module that contains labeled and unlabeled data loaders.

        Args:
            dataset: pytorch Dataset for labeled data
            video_paths_list: absolute paths of videos ("unlabeled" data)
            view_names: if fitting a non-mirrored multiview model, pass view names in order to
                correctly organize the video paths
            dali_config: see `dali` entry of default config file for keys
            train_batch_size: number of samples of training batches
            val_batch_size: number of samples in validation batches
            test_batch_size: number of samples in test batches
            num_workers: number of threads used for prefetching data
            train_probability: fraction of full dataset used for training
            val_probability: fraction of full dataset used for validation
            test_probability: fraction of full dataset used for testing
            train_frames: if integer, select this number of training frames
                from the initially selected train frames (defined by
                `train_probability`); if float, must be between 0 and 1
                (exclusive) and defines the fraction of the initially selected
                train frames
            torch_seed: control data splits
            torch_seed: control randomness of labeled data loading
            imgaug: type of image augmentation to apply to unlabeled frames

        """
        super().__init__(
            dataset=dataset,
            train_batch_size=train_batch_size,
            val_batch_size=val_batch_size,
            test_batch_size=test_batch_size,
            num_workers=num_workers,
            train_probability=train_probability,
            val_probability=val_probability,
            test_probability=test_probability,
            train_frames=train_frames,
            torch_seed=torch_seed,
        )
        self.video_paths_list = video_paths_list
        self.filenames = normalize_video_paths(self.video_paths_list, view_names=view_names)
        self.num_workers_for_unlabeled = 1  # WARNING!! do not increase above 1, weird behavior
        self.dali_config = dali_config
        self.unlabeled_dataloader = None  # initialized in setup_unlabeled
        self.imgaug = imgaug
        self.setup_unlabeled()

    def setup_unlabeled(self) -> None:
        """Sets up the unlabeled data loader."""
        from lightning_pose.data.video.dali import PrepareDALI  # avoids cpu-only ImportError
        dali_prep = PrepareDALI(
            train_stage="train",
            model_type="context" if self.dataset.do_context else "base",
            filenames=self.filenames,
            resize_dims=[self.dataset.height, self.dataset.width],
            dali_config=self.dali_config,
            imgaug=self.imgaug,
            num_threads=self.num_workers_for_unlabeled,
        )

        self.unlabeled_dataloader = dali_prep()

    def train_dataloader(self) -> CombinedLoader:
        """Return a combined dataloader pairing labeled and unlabeled training data.

        Returns:
            ``CombinedLoader`` in ``max_size_cycle`` mode that cycles through labeled and
            unlabeled batches together.
        """
        assert self.unlabeled_dataloader is not None
        loader = SemiSupervisedDataLoaderDict(
            labeled=super().train_dataloader(),
            unlabeled=self.unlabeled_dataloader,
        )
        # CombinedLoader mode="max_size_cycle" works in concert with
        # `trainer.limit_train_batches`. Assuming unlabeled data is plentiful,
        # it will cycle through labeled data until limit_train_batches.
        # We set limit_train_batches such that it exhausts all labeled data
        # in an epoch, or it cycles for a minimum of 10 batches.
        #
        # The reason to have a minimum number of batches is so that when labeled data is
        # scarce, the model sees more unlabeled data per epoch instead of just stopping
        # (empirically better).
        return CombinedLoader(loader, mode="max_size_cycle")
