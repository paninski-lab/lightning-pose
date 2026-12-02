"""Helper class to extract labeled data from a data module."""

from typing import Literal

import torch
from jaxtyping import Float
from lightning.pytorch.utilities import CombinedLoader
from torch.utils.data import Subset

from lightning_pose.data.datamodules import BaseDataModule, UnlabeledDataModule

# to ignore imports for sphinx-autoapidoc
__all__: list[str] = []


class DataExtractor:
    """Helper class to extract all data from a data module."""

    def __init__(
        self,
        data_module: BaseDataModule | UnlabeledDataModule,
        cond: Literal["train", "test", "val"] = "train",
        extract_images: bool = False,
        remove_augmentations: bool = True,
    ) -> None:
        """Initialize DataExtractor.

        Args:
            data_module: data module containing the labeled dataset and splits.
            cond: which data split to extract (``"train"``, ``"val"``, or ``"test"``).
            extract_images: if True, also extract and return image tensors.
            remove_augmentations: if True, extract the train split from an augmentation-free
                copy of the dataset (see ``Dataset.for_eval``), to avoid contaminating PCA fits
                with augmented data. The split itself is the data module's own.
        """
        self.cond = cond
        self.extract_images = extract_images
        self.remove_augmentations = remove_augmentations
        self.data_module = data_module

        # val/test subsets are already built from augmentation-free copies of the dataset by the
        # data module; only the train subset can carry augmentations. Re-read the exact train
        # indices (stratified split, train_frames subsampling) from an eval copy of the dataset,
        # rather than rebuilding a dataset and data module that could split differently.
        # The temperature sampler also needs bypassing: its epochs are not a full pass.
        self._plain_subset: Subset | None = None
        if remove_augmentations and cond == 'train':
            assert data_module.train_dataset is not None
            if data_module.dataset.has_augmentation:
                self._plain_subset = Subset(
                    data_module.dataset.for_eval(),  # type: ignore[arg-type]
                    indices=list(data_module.train_dataset.indices),
                )
            elif data_module.train_sampler is not None:
                self._plain_subset = data_module.train_dataset

    @property
    def dataset_length(self) -> int:
        """Number of examples in the selected data split.

        Returns:
            Length of the ``train``, ``val``, or ``test`` dataset depending on ``self.cond``.
        """
        if self._plain_subset is not None:
            return len(self._plain_subset)
        name = f'{self.cond}_dataset'
        return len(getattr(self.data_module, name))

    def get_loader(self) -> torch.utils.data.DataLoader | CombinedLoader:
        """Return the dataloader for the selected split.

        Returns:
            DataLoader or ``CombinedLoader`` corresponding to ``self.cond``.

        Raises:
            ValueError: if ``self.cond`` is not ``"train"``, ``"val"``, or ``"test"``.
        """
        if self._plain_subset is not None:
            # plain ordered full pass over labeled frames: extraction order does not matter, and
            # this needs neither the temperature sampler nor the unlabeled video loader
            return torch.utils.data.DataLoader(
                self._plain_subset,
                batch_size=self.data_module.train_batch_size,
                num_workers=self.data_module.num_workers,
                shuffle=False,
            )
        if self.cond == 'train':
            return self.data_module.train_dataloader()  # type: ignore[return-value]
        if self.cond == 'val':
            return self.data_module.val_dataloader()
        if self.cond == 'test':
            return self.data_module.test_dataloader()
        raise ValueError(f'cond must be "train", "val", or "test", got {self.cond!r}')

    @staticmethod
    def verify_labeled_loader(
        loader: torch.utils.data.DataLoader | CombinedLoader,
    ) -> torch.utils.data.DataLoader:
        """Extract and return the labeled DataLoader from a potentially combined loader.

        Args:
            loader: either a plain ``DataLoader`` or a ``CombinedLoader`` containing labeled and
                unlabeled sub-loaders.

        Returns:
            The labeled ``DataLoader``.
        """
        if isinstance(loader, torch.utils.data.DataLoader):
            return loader
        # CombinedLoader wraps labeled + unlabeled; extract only the labeled one
        return loader.iterables['labeled']  # type: ignore[index]

    def iterate_over_dataloader(
        self, loader: torch.utils.data.DataLoader
    ) -> tuple[
        torch.Tensor,
        (
            Float[torch.Tensor, "num_examples 3 image_width image_height"]
            | Float[torch.Tensor, "num_examples frames 3 image_width image_height"]
            | None
        ),
    ]:
        """Iterate over a dataloader and collect keypoints (and optionally images).

        Args:
            loader: labeled dataloader to iterate over.

        Returns:
            Tuple of:
                - concatenated keypoints tensor of shape ``(num_examples, num_targets)``.
                - concatenated image tensor or ``None`` if ``self.extract_images`` is False.
        """
        keypoints_list = []
        images_list = []
        for _ind, batch in enumerate(loader):
            keypoints_list.append(batch['keypoints'])
            if self.extract_images:
                images_list.append(batch['images'])
        concat_keypoints = torch.cat(keypoints_list, dim=0)
        if self.extract_images:
            concat_images = torch.cat(images_list, dim=0)
        else:
            concat_images = None
        assert concat_keypoints.shape == (
            self.dataset_length,
            keypoints_list[0].shape[1],
        )
        return concat_keypoints, concat_images

    def __call__(
        self,
    ) -> tuple[
        torch.Tensor,
        (
            Float[torch.Tensor, "num_examples 3 image_width image_height"]
            | Float[torch.Tensor, "num_examples frames 3 image_width image_height"]
            | None
        ),
    ]:
        """Extract all keypoints (and optionally images) from the selected data split.

        Returns:
            Tuple of:
                - concatenated keypoints tensor of shape ``(num_examples, num_targets)``.
                - concatenated image tensor or ``None`` if ``self.extract_images`` is False.
        """
        loader = self.get_loader()
        loader = self.verify_labeled_loader(loader)
        return self.iterate_over_dataloader(loader)
