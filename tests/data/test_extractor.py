"""Test DataExtractor functionality."""

import imgaug.augmenters as iaa
import torch

from lightning_pose.data.extractor import DataExtractor


class TestDataExtractor:
    """Test the DataExtractor class."""

    def test_data_extractor_single_view(self, base_data_module):
        num_frames = (
            len(base_data_module.dataset)
            * base_data_module.train_probability
        )
        keypoint_tensor, _ = DataExtractor(
            data_module=base_data_module, cond='train'
        )()
        assert keypoint_tensor.shape == (num_frames, 34)

        keypoint_tensor, images_tensor = DataExtractor(
            data_module=base_data_module, cond='train', extract_images=True
        )()
        assert images_tensor is not None
        assert images_tensor.shape == (num_frames, 3, 128, 128)

    def test_data_extractor_multiview(self, multiview_heatmap_data_module):
        num_frames = (
            len(multiview_heatmap_data_module.dataset)
            * multiview_heatmap_data_module.train_probability
        )
        keypoint_tensor, _ = DataExtractor(
            data_module=multiview_heatmap_data_module, cond='train'
        )()
        assert keypoint_tensor.shape == (num_frames, 28)


class TestDataExtractorAugmentation:
    """Test that DataExtractor extracts the data module's own split, without augmentation."""

    @staticmethod
    def _data_module(dataset, with_corpus: bool = False, **kwargs):
        """Data module over a dataset whose pipeline flips every image horizontally."""
        from lightning_pose.data.corpus import Corpus
        from lightning_pose.data.datamodules import BaseDataModule

        height, width = dataset.height, dataset.width
        dataset.imgaug_transform = iaa.Sequential([
            iaa.Fliplr(1), iaa.Resize({'height': height, 'width': width}),
        ])
        if with_corpus:
            corpus = Corpus(['a', 'b'])
            corpus.bind([
                f'labeled-data/{"a" if i % 2 == 0 else "b"}/s/img.png'
                for i in range(len(dataset))
            ])
            dataset.corpus = corpus
        return BaseDataModule(
            dataset=dataset,
            train_batch_size=4,
            val_batch_size=4,
            test_batch_size=4,
            num_workers=0,
            train_probability=0.5,
            val_probability=0.25,
            **kwargs,
        )

    @staticmethod
    def _expected(data_module):
        """Keypoints of the train split read from an augmentation-free dataset."""
        eval_dataset = data_module.dataset.for_eval()
        idxs = list(data_module.train_dataset.indices)
        return torch.stack([eval_dataset[i]['keypoints'] for i in idxs])

    def test_data_extractor_removes_augmentation(self, base_dataset):
        dm = self._data_module(base_dataset)
        keypoints, _ = DataExtractor(data_module=dm, cond='train')()
        torch.testing.assert_close(keypoints, self._expected(dm), equal_nan=True)
        keypoints_aug, _ = DataExtractor(
            data_module=dm, cond='train', remove_augmentations=False,
        )()
        # the horizontal flip mirrors every x coordinate, so the mean x moves
        assert not torch.isclose(
            keypoints_aug[:, 0::2].nanmean(), keypoints[:, 0::2].nanmean(), atol=1.0,
        )

    def test_data_extractor_uses_stratified_split_of_data_module(self, base_dataset):
        dm = self._data_module(base_dataset, with_corpus=True)
        extractor = DataExtractor(data_module=dm, cond='train')
        # the extracted frames are exactly the data module's (stratified) training frames
        assert dm.train_dataset is not None
        assert extractor.dataset_length == len(dm.train_dataset)
        keypoints, _ = extractor()
        torch.testing.assert_close(keypoints, self._expected(dm), equal_nan=True)

    def test_data_extractor_train_frames_subsampling(self, base_dataset):
        dm = self._data_module(base_dataset, train_frames=3)
        keypoints, _ = DataExtractor(data_module=dm, cond='train')()
        assert keypoints.shape[0] == 3
        torch.testing.assert_close(keypoints, self._expected(dm), equal_nan=True)

    def test_data_extractor_ignores_temperature_sampler(self, base_dataset):
        dm = self._data_module(base_dataset, with_corpus=True, sampling_temperature=2)
        assert dm.train_sampler is not None
        assert dm.train_dataset is not None
        keypoints, _ = DataExtractor(data_module=dm, cond='train')()
        assert keypoints.shape[0] == len(dm.train_dataset)

    def test_data_extractor_val_is_already_unaugmented(self, base_dataset):
        dm = self._data_module(base_dataset)
        keypoints, _ = DataExtractor(data_module=dm, cond='val')()
        assert dm.val_dataset is not None
        eval_dataset = dm.dataset.for_eval()
        expected = torch.stack([eval_dataset[i]['keypoints'] for i in dm.val_dataset.indices])
        torch.testing.assert_close(keypoints, expected, equal_nan=True)
