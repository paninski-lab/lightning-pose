"""Tests for bbox coordinate transformation utilities."""
import numpy as np
import pandas as pd
import pytest
import torch

from lightning_pose.data.bboxes import (
    as_bbox_df_list,
    crop_and_resize_frames,
    crop_views,
    frame_to_model,
    frame_to_model_batch,
    frame_to_norm,
    full_frame_bbox,
    keypoints_to_bboxes,
    model_to_frame,
    model_to_frame_batch,
    model_to_norm,
    norm_to_frame,
    norm_to_model,
    slice_bbox_rows,
    usable_keypoints_to_bboxes,
)


class TestFrameToNorm:
    """Test the function frame_to_norm."""

    def test_frame_to_norm_normal_batch(self):
        """Normal batch: bbox corners and center map to (0,0), (1,1), and (0.5,0.5)."""
        bboxes = [
            torch.tensor([0., 0., 100., 200.]),   # x, y, h, w
            torch.tensor([20., 30., 100., 200.]),
        ]
        for bbox in bboxes:
            x, y, h, w = bbox[0], bbox[1], bbox[2], bbox[3]
            keypoints = torch.tensor([
                [[x.item(), y.item()]],                               # top-left corner of bbox
                [[x.item() + w.item(), y.item() + h.item()]],         # bottom-right corner
                [[x.item() + w.item() / 2, y.item() + h.item() / 2]],  # center
            ])
            kps = frame_to_norm(keypoints.clone(), bbox.unsqueeze(0).repeat([3, 1]))
            assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0))
            assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0))
            assert torch.isclose(kps[1, 0, 0], torch.tensor(1.0))
            assert torch.isclose(kps[1, 0, 1], torch.tensor(1.0))
            assert torch.isclose(kps[2, 0, 0], torch.tensor(0.5))
            assert torch.isclose(kps[2, 0, 1], torch.tensor(0.5))

    def test_frame_to_norm_context_batch(self):
        """Context batch: edge bbox rows are ignored; middle rows govern conversion."""
        bboxes = [
            torch.tensor([0., 0., 100., 200.]),
            torch.tensor([20., 30., 100., 200.]),
        ]
        for bbox in bboxes:
            x, y, h, w = bbox[0], bbox[1], bbox[2], bbox[3]
            keypoints = torch.tensor([
                [[x.item(), y.item()]],
                [[x.item() + w.item(), y.item() + h.item()]],
                [[x.item() + w.item() / 2, y.item() + h.item() / 2]],
            ])
            kps = frame_to_norm(keypoints.clone(), bbox.unsqueeze(0).repeat([7, 1]))
            assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0))
            assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0))
            assert torch.isclose(kps[1, 0, 0], torch.tensor(1.0))
            assert torch.isclose(kps[1, 0, 1], torch.tensor(1.0))
            assert torch.isclose(kps[2, 0, 0], torch.tensor(0.5))
            assert torch.isclose(kps[2, 0, 1], torch.tensor(0.5))

    def test_frame_to_norm_does_not_mutate_input(self):
        """frame_to_norm clones before transforming; original tensor is unchanged."""
        bbox = torch.tensor([10., 20., 100., 200.])
        keypoints = torch.tensor([[[10., 20.]], [[210., 120.]], [[110., 70.]]])
        keypoints_orig = keypoints.clone()
        frame_to_norm(keypoints, bbox.unsqueeze(0).repeat([3, 1]))
        assert torch.allclose(keypoints, keypoints_orig)


class TestNormToFrame:
    """Test the function norm_to_frame."""

    def test_norm_to_frame_normal_batch(self):
        """Normal batch: bbox-sized tensor maps corners and center correctly."""
        keypoints = torch.tensor([
            [[0.0, 0.0]],  # xy for 1 keypoint
            [[1.0, 1.0]],
            [[0.5, 0.5]],
        ])
        bboxes = [
            torch.tensor([0, 0, 100, 200]),   # xyhw
            torch.tensor([20, 30, 100, 200]),
        ]
        for bbox in bboxes:
            kps = norm_to_frame(keypoints.clone(), bbox.unsqueeze(0).repeat([3, 1]))
            # (0.0, 0.0) should map to top left corner
            assert kps[0, 0, 0] == bbox[0]
            assert kps[0, 0, 1] == bbox[1]
            # (1.0, 1.0) should map to bottom right corner
            assert kps[1, 0, 0] == bbox[3] + bbox[0]
            assert kps[1, 0, 1] == bbox[2] + bbox[1]
            # (0.5, 0.5) should map to top left corner plus half the new height/width
            assert kps[2, 0, 0] == bbox[3] / 2 + bbox[0]
            assert kps[2, 0, 1] == bbox[2] / 2 + bbox[1]

    def test_norm_to_frame_context_batch(self):
        """Context batch: extra bbox edge entries are ignored; middle entries are used."""
        keypoints = torch.tensor([
            [[0.0, 0.0]],
            [[1.0, 1.0]],
            [[0.5, 0.5]],
        ])
        bboxes = [
            torch.tensor([0, 0, 100, 200]),
            torch.tensor([20, 30, 100, 200]),
        ]
        for bbox in bboxes:
            kps = norm_to_frame(keypoints.clone(), bbox.unsqueeze(0).repeat([7, 1]))
            # (0.0, 0.0) should map to top left corner
            assert kps[0, 0, 0] == bbox[0]
            assert kps[0, 0, 1] == bbox[1]
            # (1.0, 1.0) should map to bottom right corner
            assert kps[1, 0, 0] == bbox[3] + bbox[0]
            assert kps[1, 0, 1] == bbox[2] + bbox[1]
            # (0.5, 0.5) should map to top left corner plus half the new height/width
            assert kps[2, 0, 0] == bbox[3] / 2 + bbox[0]
            assert kps[2, 0, 1] == bbox[2] / 2 + bbox[1]


    def test_norm_to_frame_mutates_input(self):
        """norm_to_frame modifies the input tensor in-place (unlike all other helpers)."""
        keypoints = torch.tensor([[[0.5, 0.5]]])
        bbox = torch.tensor([[10., 20., 100., 200.]])  # x=10, y=20, h=100, w=200
        original_values = keypoints.clone()
        norm_to_frame(keypoints, bbox)
        # input should be mutated: (0.5*200+10, 0.5*100+20) = (110, 70)
        assert not torch.allclose(keypoints, original_values)
        assert torch.isclose(keypoints[0, 0, 0], torch.tensor(110.0))
        assert torch.isclose(keypoints[0, 0, 1], torch.tensor(70.0))


class TestNormToModel:
    """Test the function norm_to_model."""

    def test_norm_to_model_corners_and_center(self):
        """Norm corners and center map to model corners/center for square and non-square dims."""
        keypoints = torch.tensor([
            [[0.0, 0.0]],
            [[1.0, 1.0]],
            [[0.5, 0.5]],
        ])
        for model_width, model_height in [(256., 256.), (128., 64.)]:
            kps = norm_to_model(keypoints.clone(), model_width, model_height)
            # (0, 0) -> (0, 0)
            assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0))
            assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0))
            # (1, 1) -> (model_width, model_height)
            assert torch.isclose(kps[1, 0, 0], torch.tensor(model_width))
            assert torch.isclose(kps[1, 0, 1], torch.tensor(model_height))
            # (0.5, 0.5) -> (model_width/2, model_height/2)
            assert torch.isclose(kps[2, 0, 0], torch.tensor(model_width / 2))
            assert torch.isclose(kps[2, 0, 1], torch.tensor(model_height / 2))

    def test_norm_to_model_does_not_mutate_input(self):
        """norm_to_model clones before transforming; original tensor is unchanged."""
        keypoints = torch.tensor([[[0.5, 0.5]]])
        keypoints_orig = keypoints.clone()
        norm_to_model(keypoints, 256., 256.)
        assert torch.allclose(keypoints, keypoints_orig)


class TestModelToNorm:
    """Test the function model_to_norm."""

    def test_model_to_norm_corners_and_center(self):
        """Model corners and center map to (0,0), (1,1), (0.5,0.5) in norm space."""
        for model_width, model_height in [(256., 256.), (128., 64.)]:
            keypoints = torch.tensor([
                [[0.0, 0.0]],
                [[model_width, model_height]],
                [[model_width / 2, model_height / 2]],
            ])
            kps = model_to_norm(keypoints.clone(), model_width, model_height)
            assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0))
            assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0))
            assert torch.isclose(kps[1, 0, 0], torch.tensor(1.0))
            assert torch.isclose(kps[1, 0, 1], torch.tensor(1.0))
            assert torch.isclose(kps[2, 0, 0], torch.tensor(0.5))
            assert torch.isclose(kps[2, 0, 1], torch.tensor(0.5))

    def test_model_to_norm_does_not_mutate_input(self):
        """model_to_norm clones before transforming; original tensor is unchanged."""
        keypoints = torch.tensor([[[128., 64.]]])
        keypoints_orig = keypoints.clone()
        model_to_norm(keypoints, 256., 128.)
        assert torch.allclose(keypoints, keypoints_orig)


class TestModelToFrameBatch:
    """Test the function model_to_frame_batch."""

    def test_model_to_frame_batch_single_view(self, heatmap_data_module):
        """Single-view: cropping the image and adjusting bbox yields identical world coords."""
        # params
        x_crop = 25
        y_crop = 40

        # get training batch
        batch_dict = next(iter(heatmap_data_module.train_dataloader()))
        orig_converted = model_to_frame_batch(batch_dict, batch_dict['keypoints'])
        old_image_dims = [batch_dict['images'].size(-2), batch_dict['images'].size(-1)]
        old_bbox = batch_dict['bbox']
        x_pix = x_crop * old_bbox[:, 3] / old_image_dims[1]
        y_pix = y_crop * old_bbox[:, 2] / old_image_dims[0]

        # create a new batch with smaller & cropped images
        new_dict = batch_dict
        new_dict['images'] = new_dict['images'][:, :, y_crop:-y_crop, x_crop:-x_crop]
        new_dict['bbox'][:, 0] = new_dict['bbox'][:, 0] + x_pix
        new_dict['bbox'][:, 1] = new_dict['bbox'][:, 1] + y_pix
        new_dict['bbox'][:, 2] = new_dict['bbox'][:, 2] - 2 * y_pix
        new_dict['bbox'][:, 3] = new_dict['bbox'][:, 3] - 2 * x_pix
        new_dict['keypoints'][:, 0::2] += x_crop  # keypoints x,y shifted in image
        new_dict['keypoints'][:, 1::2] += y_crop
        new_converted = model_to_frame_batch(new_dict, new_dict['keypoints'])

        # orig and new converted coordinates should be the same
        assert torch.allclose(orig_converted, new_converted, equal_nan=True)

    def test_model_to_frame_batch_multiview(self):
        """Multi-view: each view's keypoints are mapped through their own bbox."""
        batch_dict = {
            'images': torch.tensor(np.random.randn(2, 2, 3, 10, 10)),  # batch, views, RGB, h, w
            'predicted_keypoints': torch.tensor([
                [0.0, 0.0, 0.0, 0.0],  # xy, xy (2 keypoints)
                [10.0, 10.0, 10.0, 10.0],
            ]),
            'bbox': torch.tensor([
                [5.0, 6.0, 100.0, 101.0, 10.0, 11.0, 102.0, 103.0],  # xyhw x 2
                [0.0, 0.0, 123.0, 124.0, 0.0, 0.0, 3.0, 4.0],
            ]),
            'num_views': torch.tensor([2, 2]),
        }
        converted = model_to_frame_batch(
            batch_dict, batch_dict['predicted_keypoints'],  # type: ignore[arg-type]
        )
        assert converted[0, 0] == batch_dict['bbox'][0, 0]
        assert converted[0, 1] == batch_dict['bbox'][0, 1]
        assert converted[0, 2] == batch_dict['bbox'][0, 4]
        assert converted[0, 3] == batch_dict['bbox'][0, 5]
        assert converted[1, 0] == batch_dict['bbox'][1, 3]
        assert converted[1, 1] == batch_dict['bbox'][1, 2]
        assert converted[1, 2] == batch_dict['bbox'][1, 7]
        assert converted[1, 3] == batch_dict['bbox'][1, 6]

    def test_model_to_frame_batch_multiview_context(self):
        """Multi-view context: edge bbox rows are skipped; middle rows govern conversion."""
        batch_dict = {
            'images': torch.tensor(np.random.randn(2, 2, 3, 10, 10)),  # batch, views, RGB, h, w
            'predicted_keypoints': torch.tensor([
                [0.0, 0.0, 0.0, 0.0],  # xy, xy (2 keypoints)
                [10.0, 10.0, 10.0, 10.0],
            ]),
            'bbox': torch.tensor([
                [1.0, 2.0, 100.0, 101.0, 10.0, 11.0, 102.0, 103.0],  # context edge
                [1.0, 2.0, 100.0, 101.0, 10.0, 11.0, 102.0, 103.0],  # context edge
                [5.0, 6.0, 100.0, 101.0, 10.0, 11.0, 102.0, 103.0],  # used
                [0.0, 0.0, 123.0, 124.0, 0.0, 0.0, 3.0, 4.0],         # used
                [1.0, 2.0, 100.0, 101.0, 10.0, 11.0, 102.0, 103.0],  # context edge
                [1.0, 2.0, 100.0, 101.0, 10.0, 11.0, 102.0, 103.0],  # context edge
            ]),
            'num_views': torch.tensor([2, 2, 2, 2, 2, 2]),
        }
        converted = model_to_frame_batch(
            batch_dict, batch_dict['predicted_keypoints'],  # type: ignore[arg-type]
        )
        assert converted[0, 0] == batch_dict['bbox'][2, 0]
        assert converted[0, 1] == batch_dict['bbox'][2, 1]
        assert converted[0, 2] == batch_dict['bbox'][2, 4]
        assert converted[0, 3] == batch_dict['bbox'][2, 5]
        assert converted[1, 0] == batch_dict['bbox'][3, 3]
        assert converted[1, 1] == batch_dict['bbox'][3, 2]
        assert converted[1, 2] == batch_dict['bbox'][3, 7]
        assert converted[1, 3] == batch_dict['bbox'][3, 6]

    def test_model_to_frame_batch_unlabeled_dict(self):
        """Uses 'frames' key (unlabeled dict) instead of 'images' to extract model dims."""
        batch_dict = {
            'frames': torch.zeros(2, 3, 10, 10),  # batch, channels, h, w; model dims: 10x10
            'bbox': torch.tensor([
                [5., 6., 100., 101.],
                [0., 0., 123., 124.],
            ]),
        }
        keypoints = torch.tensor([
            [0., 0.],   # (0, 0) in model → bbox top-left in frame
            [10., 10.],  # (model_w, model_h) in model → bbox bottom-right in frame
        ])
        converted = model_to_frame_batch(batch_dict, keypoints)  # type: ignore[arg-type]
        # (0, 0) in model → top-left of bbox
        assert converted[0, 0] == batch_dict['bbox'][0, 0]  # x
        assert converted[0, 1] == batch_dict['bbox'][0, 1]  # y
        # (model_w, model_h) in model → bottom-right of bbox: (x + w, y + h)
        assert converted[1, 0] == batch_dict['bbox'][1, 3] + batch_dict['bbox'][1, 0]  # x + w
        assert converted[1, 1] == batch_dict['bbox'][1, 2] + batch_dict['bbox'][1, 1]  # y + h

    def test_model_to_frame_batch_is_multiview_infers_num_views(self):
        """is_multiview=True path: num_views inferred from bbox shape, 'frames' key used."""
        batch_dict = {
            'frames': torch.zeros(2, 3, 10, 10),  # model dims: 10x10
            'bbox': torch.tensor([
                [5., 6., 100., 101., 10., 11., 102., 103.],  # xyhw x 2
                [0., 0., 123., 124., 0., 0., 3., 4.],
            ]),
            'is_multiview': True,  # triggers multiview path; num_views inferred from bbox
        }
        keypoints = torch.tensor([
            [0., 0., 0., 0.],   # xy, xy (2 keypoints, one per view)
            [10., 10., 10., 10.],
        ])
        converted = model_to_frame_batch(batch_dict, keypoints)  # type: ignore[arg-type]
        # batch 0: (0, 0) in model → view 0 and view 1 bbox top-left
        assert converted[0, 0] == batch_dict['bbox'][0, 0]
        assert converted[0, 1] == batch_dict['bbox'][0, 1]
        assert converted[0, 2] == batch_dict['bbox'][0, 4]
        assert converted[0, 3] == batch_dict['bbox'][0, 5]
        # batch 1: (10, 10) = (model_w, model_h) → view 0 and view 1 bbox bottom-right
        assert converted[1, 0] == batch_dict['bbox'][1, 3] + batch_dict['bbox'][1, 0]
        assert converted[1, 1] == batch_dict['bbox'][1, 2] + batch_dict['bbox'][1, 1]
        assert converted[1, 2] == batch_dict['bbox'][1, 7] + batch_dict['bbox'][1, 4]
        assert converted[1, 3] == batch_dict['bbox'][1, 6] + batch_dict['bbox'][1, 5]

    def test_model_to_frame_batch_mismatched_views_raises(self, multiview_heatmap_data_module):
        """Batch elements with different view counts raise ValueError."""
        # get training batch
        batch_dict = next(iter(multiview_heatmap_data_module.train_dataloader()))
        # change number of views for one batch element
        batch_dict['num_views'][0] = 16
        # make sure code complains when batch elements have different numbers of views
        with pytest.raises(ValueError):
            model_to_frame_batch(batch_dict, batch_dict['keypoints'])


class TestFrameToModelBatch:

    def test_frame_to_model_batch_basic(self):
        """Test frame_to_model_batch with multiview setup."""

        # create mock batch_dict
        batch_dict = {
            'num_views': torch.tensor([2, 2]),  # 2 views per batch element
            'images': torch.zeros(2, 2, 3, 256, 256),  # (batch, views, channels, height, width)
            'bbox': torch.tensor([
                # batch element 0: view 0, view 1
                [0., 0., 100., 200., 50., 25., 100., 200.],
                # batch element 1: view 0, view 1
                [10., 10., 80., 160., 60., 30., 80., 160.],
            ])
        }

        # original keypoints: (batch=2, views=2, keypoints=3, xy=2)
        original_keypoints = torch.tensor([
            [  # batch element 0
                [  # view 0: bbox [0, 0, 100, 200]
                    [0., 0.],  # top-left
                    [200., 100.],  # bottom-right
                    [100., 50.],  # center
                ],
                [  # view 1: bbox [50, 25, 100, 200]
                    [50., 25.],  # top-left
                    [250., 125.],  # bottom-right
                    [150., 75.],  # center
                ]
            ],
            [  # batch element 1
                [  # view 0: bbox [10, 10, 80, 160]
                    [10., 10.],  # top-left
                    [170., 90.],  # bottom-right
                    [90., 50.],  # center
                ],
                [  # view 1: bbox [60, 30, 80, 160]
                    [60., 30.],  # top-left
                    [220., 110.],  # bottom-right
                    [140., 70.],  # center
                ]
            ]
        ])

        model_keypoints = frame_to_model_batch(
            batch_dict, original_keypoints,  # type: ignore[arg-type]
        )

        assert model_keypoints.shape == (2, 2, 3, 2)

        # top-left corners should be (0, 0)
        assert torch.allclose(model_keypoints[:, :, 0, :], torch.zeros(2, 2, 2), atol=1e-6)

        # bottom-right corners should be (256, 256)
        assert torch.allclose(model_keypoints[:, :, 1, :], torch.full((2, 2, 2), 256.0), atol=1e-6)

        # centers should be (128, 128)
        assert torch.allclose(model_keypoints[:, :, 2, :], torch.full((2, 2, 2), 128.0), atol=1e-6)

    def test_frame_to_model_batch_different_views(self):
        """Test with different number of views and keypoints."""

        batch_dict = {
            'num_views': torch.tensor([3, 3]),
            'images': torch.zeros(2, 3, 3, 128, 128),  # 128x128 model input
            'bbox': torch.tensor([
                # batch 0: 3 views with different bboxes
                [0., 0., 50., 100., 25., 25., 50., 100., 50., 50., 50., 100.],
                # batch 1: 3 views
                [10., 10., 60., 120., 30., 30., 60., 120., 60., 60., 60., 120.],
            ])
        }

        original_keypoints = torch.tensor([
            [  # batch 0
                [[0., 0.], [100., 50.]],  # view 0: corners of bbox [0,0,50,100]
                [[25., 25.], [125., 75.]],  # view 1: corners of bbox [25,25,50,100]
                [[50., 50.], [150., 100.]],  # view 2: corners of bbox [50,50,50,100]
            ],
            [  # batch 1
                [[10., 10.], [130., 70.]],  # view 0: corners of bbox [10,10,60,120]
                [[30., 30.], [150., 90.]],  # view 1: corners of bbox [30,30,60,120]
                [[60., 60.], [180., 120.]],  # view 2: corners of bbox [60,60,60,120]
            ]
        ])

        model_keypoints = frame_to_model_batch(
            batch_dict, original_keypoints,  # type: ignore[arg-type]
        )

        assert model_keypoints.shape == (2, 3, 2, 2)

        # all top-left corners should map to (0, 0)
        assert torch.allclose(model_keypoints[:, :, 0, :], torch.zeros(2, 3, 2), atol=1e-6)

        # all bottom-right corners should map to (128, 128) since model is 128x128
        assert torch.allclose(model_keypoints[:, :, 1, :], torch.full((2, 3, 2), 128.0), atol=1e-6)


class TestFrameToModel:

    def test_frame_to_model_basic(self):
        """Test frame_to_model with basic coordinate transformations."""

        model_width = 256.
        model_height = 256.

        bboxes = [
            torch.tensor([0., 0., 100., 200.]),  # bbox at origin, height=100, width=200
            torch.tensor([50., 25., 100., 200.]),  # bbox offset, same dimensions
        ]

        for bbox in bboxes:

            x, y, h, w = bbox[0], bbox[1], bbox[2], bbox[3]
            keypoints = torch.tensor([
                [[x.item(), y.item()]],           # top-left corner of bbox
                [[x.item() + w.item(), y.item() + h.item()]],  # bottom-right corner of bbox
                [[x.item() + w.item() / 2, y.item() + h.item() / 2]],  # center of bbox
            ])

            kps = frame_to_model(
                keypoints.clone(),
                bbox.unsqueeze(0).repeat([3, 1]),
                model_width,
                model_height,
            )

            # top-left corner of bbox (0,0 in normalized space) should map to (0, 0)
            assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0), atol=1e-6)
            assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0), atol=1e-6)

            # bottom-right corner should map to (model_width, model_height)
            assert torch.isclose(kps[1, 0, 0], torch.tensor(model_width), atol=1e-6)
            assert torch.isclose(kps[1, 0, 1], torch.tensor(model_height), atol=1e-6)

            # center should map to (model_width/2, model_height/2)
            assert torch.isclose(kps[2, 0, 0], torch.tensor(model_width / 2), atol=1e-6)
            assert torch.isclose(kps[2, 0, 1], torch.tensor(model_height / 2), atol=1e-6)

    def test_frame_to_model_context_batch(self):
        """Test frame_to_model with context batch (extra bbox entries for edges)."""

        model_width = 256.
        model_height = 256.

        bboxes = [
            torch.tensor([0., 0., 100., 200.]),
            torch.tensor([50., 25., 100., 200.]),
        ]

        for bbox in bboxes:

            x, y, h, w = bbox[0], bbox[1], bbox[2], bbox[3]
            keypoints = torch.tensor([
                [[x.item(), y.item()]],
                [[x.item() + w.item(), y.item() + h.item()]],
                [[x.item() + w.item() / 2, y.item() + h.item() / 2]],
            ])

            # 7-entry bbox tensor for context batch
            bbox_context = bbox.unsqueeze(0).repeat([7, 1])

            kps = frame_to_model(
                keypoints.clone(),
                bbox_context,
                model_width,
                model_height,
            )

            assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0), atol=1e-6)
            assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0), atol=1e-6)

            assert torch.isclose(kps[1, 0, 0], torch.tensor(model_width), atol=1e-6)
            assert torch.isclose(kps[1, 0, 1], torch.tensor(model_height), atol=1e-6)

            assert torch.isclose(kps[2, 0, 0], torch.tensor(model_width / 2), atol=1e-6)
            assert torch.isclose(kps[2, 0, 1], torch.tensor(model_height / 2), atol=1e-6)

    def test_frame_to_model_different_dimensions(self):
        """Test with non-square model dimensions."""

        keypoints = torch.tensor([
            [[50., 25.]],  # top-left of bbox
            [[150., 75.]],  # bottom-right of bbox
            [[100., 50.]],  # center of bbox
        ])

        bbox = torch.tensor([50., 25., 50., 100.])  # x=50, y=25, h=50, w=100
        model_width = 128.
        model_height = 64.

        kps = frame_to_model(
            keypoints,
            bbox.unsqueeze(0).repeat([3, 1]),
            model_width,
            model_height,
        )

        # top-left: (50-50)/100 * 128 = 0, (25-25)/50 * 64 = 0
        assert torch.isclose(kps[0, 0, 0], torch.tensor(0.0), atol=1e-6)
        assert torch.isclose(kps[0, 0, 1], torch.tensor(0.0), atol=1e-6)

        # bottom-right: (150-50)/100 * 128 = 128, (75-25)/50 * 64 = 64
        assert torch.isclose(kps[1, 0, 0], torch.tensor(128.0), atol=1e-6)
        assert torch.isclose(kps[1, 0, 1], torch.tensor(64.0), atol=1e-6)

        # center: (100-50)/100 * 128 = 64, (50-25)/50 * 64 = 32
        assert torch.isclose(kps[2, 0, 0], torch.tensor(64.0), atol=1e-6)
        assert torch.isclose(kps[2, 0, 1], torch.tensor(32.0), atol=1e-6)


class TestModelToFrame:
    """Test the function model_to_frame."""

    def test_model_to_frame_basic(self):
        """Model corners and center map back to frame corners and center."""
        model_width = 256.
        model_height = 256.

        bboxes = [
            torch.tensor([0., 0., 100., 200.]),
            torch.tensor([50., 25., 100., 200.]),
        ]

        for bbox in bboxes:
            x, y, h, w = bbox[0], bbox[1], bbox[2], bbox[3]
            keypoints = torch.tensor([
                [[0., 0.]],                             # model top-left → frame top-left of bbox
                [[model_width, model_height]],           # model bottom-right → frame bottom-right
                [[model_width / 2, model_height / 2]],  # model center → frame center of bbox
            ])

            kps = model_to_frame(
                keypoints.clone(),
                bbox.unsqueeze(0).repeat([3, 1]),
                model_width,
                model_height,
            )

            assert torch.isclose(kps[0, 0, 0], x, atol=1e-6)
            assert torch.isclose(kps[0, 0, 1], y, atol=1e-6)
            assert torch.isclose(kps[1, 0, 0], x + w, atol=1e-6)
            assert torch.isclose(kps[1, 0, 1], y + h, atol=1e-6)
            assert torch.isclose(kps[2, 0, 0], x + w / 2, atol=1e-6)
            assert torch.isclose(kps[2, 0, 1], y + h / 2, atol=1e-6)

    def test_model_to_frame_context_batch(self):
        """Context batch: edge bbox rows are ignored; middle rows govern conversion."""
        model_width = 256.
        model_height = 256.

        bboxes = [
            torch.tensor([0., 0., 100., 200.]),
            torch.tensor([50., 25., 100., 200.]),
        ]

        for bbox in bboxes:
            x, y, h, w = bbox[0], bbox[1], bbox[2], bbox[3]
            keypoints = torch.tensor([
                [[0., 0.]],
                [[model_width, model_height]],
                [[model_width / 2, model_height / 2]],
            ])

            kps = model_to_frame(
                keypoints.clone(),
                bbox.unsqueeze(0).repeat([7, 1]),
                model_width,
                model_height,
            )

            assert torch.isclose(kps[0, 0, 0], x, atol=1e-6)
            assert torch.isclose(kps[0, 0, 1], y, atol=1e-6)
            assert torch.isclose(kps[1, 0, 0], x + w, atol=1e-6)
            assert torch.isclose(kps[1, 0, 1], y + h, atol=1e-6)
            assert torch.isclose(kps[2, 0, 0], x + w / 2, atol=1e-6)
            assert torch.isclose(kps[2, 0, 1], y + h / 2, atol=1e-6)

    def test_model_to_frame_roundtrip(self):
        """frame_to_model followed by model_to_frame recovers the original keypoints."""
        model_width = 128.
        model_height = 64.
        bbox = torch.tensor([50., 25., 50., 100.])  # x=50, y=25, h=50, w=100
        keypoints = torch.tensor([
            [[50., 25.]],
            [[150., 75.]],
            [[100., 50.]],
        ])

        bbox_batch = bbox.unsqueeze(0).repeat([3, 1])
        model_kps = frame_to_model(keypoints.clone(), bbox_batch, model_width, model_height)
        recovered = model_to_frame(model_kps, bbox_batch, model_width, model_height)

        assert torch.allclose(recovered, keypoints, atol=1e-6)


class TestCropAndResizeFrames:
    """Test the function crop_and_resize_frames."""

    def test_basic_crop_and_resize_shape(self):
        """In-bounds bbox: output shapes match resize_dims, bbox values are unclamped."""
        seq_len = 2
        frames = torch.rand(seq_len, 3, 50, 50)
        bbox_rows = pd.DataFrame({
            'x': [10, 10], 'y': [10, 10], 'h': [20, 20], 'w': [20, 20],
        })
        cropped, bboxes = crop_and_resize_frames(frames, bbox_rows, [64, 64])
        assert cropped.shape == (seq_len, 3, 64, 64)
        assert bboxes.shape == (seq_len, 4)
        for i in range(seq_len):
            assert torch.equal(bboxes[i], torch.tensor([10., 10., 20., 20.]))

    def test_negative_xy_clamped_to_zero(self):
        """A bbox origin outside the frame (negative x/y) is clamped to 0, shrinking w/h."""
        frames = torch.rand(1, 3, 50, 50)
        bbox_rows = pd.DataFrame({'x': [-5], 'y': [-5], 'h': [20], 'w': [20]})
        _, bboxes = crop_and_resize_frames(frames, bbox_rows, [32, 32])
        # x1 = max(0, -5) = 0; x2 = max(1, min(50, -5+20)) = 15 -> returned w = 15 - 0 = 15
        assert bboxes[0, 0] == 0.0
        assert bboxes[0, 1] == 0.0
        assert bboxes[0, 2] == 15.0
        assert bboxes[0, 3] == 15.0

    def test_bbox_exceeds_frame_bounds_clamped(self):
        """A bbox extending past the frame's far edge is clamped to the frame size."""
        frames = torch.rand(1, 3, 50, 50)
        bbox_rows = pd.DataFrame({'x': [40], 'y': [40], 'h': [30], 'w': [30]})
        _, bboxes = crop_and_resize_frames(frames, bbox_rows, [32, 32])
        # x2 = max(41, min(50, 40+30)) = 50 -> returned w = 50 - 40 = 10
        assert bboxes[0, 0] == 40.0
        assert bboxes[0, 1] == 40.0
        assert bboxes[0, 2] == 10.0
        assert bboxes[0, 3] == 10.0

    def test_per_frame_bbox_rows_used_independently(self):
        """Each frame in the sequence is cropped with its own bbox row, not a shared one."""
        seq_len = 3
        frames = torch.rand(seq_len, 3, 50, 50)
        bbox_rows = pd.DataFrame({
            'x': [0, 10, 20], 'y': [0, 10, 20], 'h': [10, 10, 10], 'w': [10, 10, 10],
        })
        _, bboxes = crop_and_resize_frames(frames, bbox_rows, [16, 16])
        assert torch.equal(bboxes[0], torch.tensor([0., 0., 10., 10.]))
        assert torch.equal(bboxes[1], torch.tensor([10., 10., 10., 10.]))
        assert torch.equal(bboxes[2], torch.tensor([20., 20., 10., 10.]))

    def test_resize_normalizes_differently_sized_crops(self):
        """Crops of different pixel sizes across frames still stack, because each is
        resized to the same resize_dims before stacking."""
        frames = torch.rand(2, 3, 50, 50)
        bbox_rows = pd.DataFrame({
            'x': [0, 0], 'y': [0, 0], 'h': [10, 40], 'w': [10, 40],
        })
        cropped, _ = crop_and_resize_frames(frames, bbox_rows, [24, 24])
        assert cropped.shape == (2, 3, 24, 24)


class TestSliceBboxRows:
    """Test the function slice_bbox_rows."""

    @pytest.fixture
    def bbox_df(self):
        return pd.DataFrame({'x': range(5), 'y': range(5), 'h': [10] * 5, 'w': [10] * 5})

    def test_slice_bbox_rows_full_batch(self, bbox_df):
        rows = slice_bbox_rows(bbox_df, idx_start=1, seq_len=3)
        assert list(rows['x']) == [1, 2, 3]

    def test_slice_bbox_rows_pads_with_last_row(self, bbox_df):
        rows = slice_bbox_rows(bbox_df, idx_start=3, seq_len=4)
        assert len(rows) == 4
        assert list(rows['x']) == [3, 4, 4, 4]

    def test_slice_bbox_rows_past_end_repeats_last_row(self, bbox_df):
        rows = slice_bbox_rows(bbox_df, idx_start=10, seq_len=2)
        assert list(rows['x']) == [4, 4]


class TestAsBboxDfList:
    """Test the function as_bbox_df_list."""

    @pytest.fixture
    def bbox_df(self):
        return pd.DataFrame({'x': [0], 'y': [0], 'h': [10], 'w': [10]})

    def test_as_bbox_df_list_none(self):
        assert as_bbox_df_list(None, num_views=2) is None

    def test_as_bbox_df_list_wraps_single_dataframe(self, bbox_df):
        result = as_bbox_df_list(bbox_df, num_views=1)
        assert result is not None
        assert len(result) == 1
        assert result[0] is bbox_df

    def test_as_bbox_df_list_passes_list_through(self, bbox_df):
        result = as_bbox_df_list([bbox_df, bbox_df], num_views=2)
        assert result is not None
        assert len(result) == 2

    def test_as_bbox_df_list_count_mismatch_raises(self, bbox_df):
        with pytest.raises(ValueError, match='expected 2 bbox DataFrame'):
            as_bbox_df_list(bbox_df, num_views=2)


class TestFullFrameBbox:
    """Test the function full_frame_bbox."""

    def test_full_frame_bbox_values_and_shape(self):
        bbox = full_frame_bbox(100, 120, seq_len=3, device='cpu')
        assert bbox.shape == (3, 4)
        assert bbox.dtype == torch.float32
        assert torch.equal(bbox[0], torch.tensor([0.0, 0.0, 100.0, 120.0]))


class TestCropViews:
    """Test the function crop_views."""

    def test_crop_views_differing_view_sizes(self):
        df_a = pd.DataFrame({'x': [10] * 4, 'y': [20] * 4, 'h': [50] * 4, 'w': [60] * 4})
        df_b = pd.DataFrame({'x': [5] * 4, 'y': [6] * 4, 'h': [30] * 4, 'w': [40] * 4})
        frames_list = [torch.rand(3, 3, 100, 120), torch.rand(3, 3, 200, 300)]
        cropped, bboxes = crop_views(frames_list, [df_a, df_b], idx_start=0, resize_dims=[64, 64])
        assert [c.shape for c in cropped] == [(3, 3, 64, 64)] * 2
        assert torch.equal(bboxes[0][0], torch.tensor([10.0, 20.0, 50.0, 60.0]))
        assert torch.equal(bboxes[1][0], torch.tensor([5.0, 6.0, 30.0, 40.0]))

    def test_crop_views_uses_idx_start(self):
        df = pd.DataFrame({'x': range(6), 'y': [0] * 6, 'h': [10] * 6, 'w': [10] * 6})
        _, bboxes = crop_views([torch.rand(2, 3, 50, 50)], [df], idx_start=3, resize_dims=[8, 8])
        assert bboxes[0][:, 0].tolist() == [3.0, 4.0]


class TestKeypointsToBboxes:
    """Test the function keypoints_to_bboxes."""

    def test_keypoints_to_bboxes_crop_ratio(self):
        kp = torch.tensor([[[0.0, 0.0], [10.0, 4.0]]])
        out = keypoints_to_bboxes(kp, crop_ratio=1.0)
        assert out.dtype == torch.int64
        assert out.tolist() == [[0, -3, 10, 10]]

    def test_keypoints_to_bboxes_size_rounded_up_to_even(self):
        kp = torch.tensor([[[0.0, 0.0], [9.0, 3.0]]])
        assert keypoints_to_bboxes(kp, crop_ratio=1.0)[0, 2:].tolist() == [10, 10]

    def test_keypoints_to_bboxes_fixed_size_rounds_to_even(self):
        kp = torch.tensor([[[10.0, 10.0], [10.0, 10.0]]])
        out = keypoints_to_bboxes(kp, crop_height=7, crop_width=7)
        assert out.tolist() == [[6, 6, 8, 8]]

    def test_keypoints_to_bboxes_batch(self):
        kp = torch.tensor([[[0.0, 0.0], [10.0, 10.0]], [[20.0, 20.0], [40.0, 30.0]]])
        out = keypoints_to_bboxes(kp, crop_ratio=2.0)
        assert out.tolist() == [[-5, -5, 20, 20], [10, 5, 40, 40]]

    def test_keypoints_to_bboxes_requires_one_size_spec(self):
        kp = torch.zeros(1, 2, 2)
        with pytest.raises(ValueError, match='one of crop_ratio'):
            keypoints_to_bboxes(kp)
        with pytest.raises(ValueError, match='not both'):
            keypoints_to_bboxes(kp, crop_ratio=1.0, crop_height=4, crop_width=4)

    def test_keypoints_to_bboxes_mask_ignores_masked_keypoints(self):
        kp = torch.tensor([[[0.0, 0.0], [10.0, 4.0], [1000.0, 1000.0]]])
        mask = torch.tensor([[True, True, False]])
        out = keypoints_to_bboxes(kp, crop_ratio=1.0, mask=mask)
        assert out.tolist() == keypoints_to_bboxes(kp[:, :2], crop_ratio=1.0).tolist()

    def test_keypoints_to_bboxes_mask_ignores_non_finite_masked_keypoints(self):
        kp = torch.tensor([[[0.0, 0.0], [10.0, 4.0], [float('nan'), float('inf')]]])
        mask = torch.tensor([[True, True, False]])
        out = keypoints_to_bboxes(kp, crop_ratio=1.0, mask=mask)
        assert out.tolist() == [[0, -3, 10, 10]]

    def test_keypoints_to_bboxes_all_true_mask_matches_no_mask(self):
        kp = torch.tensor([[[0.0, 0.0], [10.0, 4.0]], [[20.0, 20.0], [40.0, 30.0]]])
        mask = torch.ones(2, 2, dtype=torch.bool)
        assert (
            keypoints_to_bboxes(kp, crop_ratio=2.0, mask=mask).tolist()
            == keypoints_to_bboxes(kp, crop_ratio=2.0).tolist()
        )

    def test_keypoints_to_bboxes_mask_is_per_frame(self):
        kp = torch.tensor([[[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]]]).repeat(2, 1, 1)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        out = keypoints_to_bboxes(kp, crop_ratio=1.0, mask=mask)
        assert out[0, 2:].tolist() == [10, 10]
        assert out[1, 2:].tolist() == [100, 100]


class TestUsableKeypointsToBboxes:
    """Test the function usable_keypoints_to_bboxes."""

    def _kp(self) -> torch.Tensor:
        """Three keypoints in one frame, repeated for three frames."""
        return torch.tensor([[[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]]]).repeat(3, 1, 1)

    def test_all_usable_matches_keypoints_to_bboxes(self):
        kp = self._kp()
        conf = torch.ones(3, 3)
        out, is_valid = usable_keypoints_to_bboxes(kp, conf, crop_ratio=2.0)
        assert out.tolist() == keypoints_to_bboxes(kp, crop_ratio=2.0).tolist()
        assert is_valid.all()

    def test_low_confidence_anchor_is_ignored(self):
        kp = self._kp()
        conf = torch.tensor([[0.9, 0.9, 0.1]]).repeat(3, 1)
        out, is_valid = usable_keypoints_to_bboxes(
            kp, conf, crop_ratio=1.0, confidence_thresh=0.5,
        )
        assert out[0, 2:].tolist() == [10, 10]
        assert is_valid.all()

    def test_threshold_zero_ignores_confidence(self):
        kp = self._kp()
        conf = torch.zeros(3, 3)
        out, is_valid = usable_keypoints_to_bboxes(kp, conf, crop_ratio=1.0)
        assert out[0, 2:].tolist() == [100, 100]
        assert is_valid.all()

    def test_non_finite_anchor_is_ignored_without_threshold(self):
        kp = self._kp()
        kp[0, 2] = torch.nan
        out, is_valid = usable_keypoints_to_bboxes(kp, torch.ones(3, 3), crop_ratio=1.0)
        assert out[0, 2:].tolist() == [10, 10]
        assert out[1, 2:].tolist() == [100, 100]
        assert is_valid.all()

    def test_frame_with_one_usable_anchor_is_invalid(self):
        kp = self._kp()
        conf = torch.ones(3, 3)
        conf[1, :2] = 0.1
        _, is_valid = usable_keypoints_to_bboxes(
            kp, conf, crop_ratio=1.0, confidence_thresh=0.5,
        )
        assert is_valid.tolist() == [True, False, True]

    def test_fixed_size_needs_only_one_usable_anchor(self):
        kp = self._kp()
        conf = torch.ones(3, 3)
        conf[1, :2] = 0.1  # frame 1 has one usable anchor, frame 2 has none
        conf[2, :] = 0.1
        out, is_valid = usable_keypoints_to_bboxes(
            kp, conf, crop_height=20, crop_width=20, confidence_thresh=0.5,
        )
        assert is_valid.tolist() == [True, True, False]
        # frame 1 is centered on its only usable anchor at (100, 100)
        assert out[1].tolist() == [90, 90, 20, 20]

    def test_crop_ratio_still_needs_two_usable_anchors(self):
        kp = self._kp()
        conf = torch.ones(3, 3)
        conf[1, :2] = 0.1
        _, is_valid = usable_keypoints_to_bboxes(
            kp, conf, crop_ratio=1.0, confidence_thresh=0.5,
        )
        assert is_valid.tolist() == [True, False, True]

    def test_single_anchor_is_valid_when_only_one_is_configured(self):
        kp = self._kp()[:, :1]
        _, is_valid = usable_keypoints_to_bboxes(kp, torch.ones(3, 1), crop_ratio=2.0)
        assert is_valid.all()
