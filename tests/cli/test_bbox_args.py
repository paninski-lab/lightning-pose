"""Test the bbox sizing arguments shared by create_bbox and predict."""

import argparse

import pytest

from lightning_pose.cli.bbox_args import (
    TOO_FEW_ANCHORS,
    add_bbox_sizing_args,
    add_confidence_thresh_arg,
    confidence_thresh_type,
    resolve_bbox_sizing,
)
from lightning_pose.data.bboxes import MIN_ANCHORS


class TestTooFewAnchors:
    """Test the TOO_FEW_ANCHORS help wording."""

    def test_matches_min_anchors(self):
        """The restated rule names the same minimum as ``usable_keypoints_to_bboxes``."""
        assert f'fewer than {MIN_ANCHORS} with --crop_ratio' in TOO_FEW_ANCHORS
        assert 'none with --crop_size' in TOO_FEW_ANCHORS


class TestAddConfidenceThreshArg:
    """Test the function add_confidence_thresh_arg."""

    def _parser(self, **kwargs) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser()
        add_confidence_thresh_arg(parser, '--thresh', fallback='gets a fallback', **kwargs)
        return parser

    def test_default_and_value(self):
        parser = self._parser()
        assert parser.parse_args([]).thresh == 0.0
        assert parser.parse_args(['--thresh', '0.3']).thresh == 0.3

    def test_default_none(self):
        assert self._parser(default=None).parse_args([]).thresh is None

    def test_rejects_out_of_range(self):
        with pytest.raises(SystemExit):
            self._parser().parse_args(['--thresh', '2'])

    def test_help_has_shared_rule_fallback_and_note(self):
        help_text = self._parser(note=', as other does').format_help()
        flat = ' '.join(help_text.split())
        assert TOO_FEW_ANCHORS in flat
        assert 'gets a fallback' in flat
        assert 'regardless of confidence, as other does.' in flat


class TestConfidenceThreshType:
    """Test the function confidence_thresh_type."""

    @pytest.mark.parametrize('value, expected', [('0', 0.0), ('0.5', 0.5), ('1', 1.0)])
    def test_accepts_values_in_unit_interval(self, value, expected):
        assert confidence_thresh_type(value) == expected

    @pytest.mark.parametrize('value', ['50', '-0.1', '1.01', 'abc'])
    def test_rejects_other_values(self, value):
        with pytest.raises(argparse.ArgumentTypeError):
            confidence_thresh_type(value)


class TestAddBboxSizingArgs:
    """Test the function add_bbox_sizing_args."""

    def test_defaults(self):
        parser = argparse.ArgumentParser()
        add_bbox_sizing_args(parser)
        args = parser.parse_args([])
        assert args.crop_ratio is None
        assert args.crop_size is None
        assert args.anchor_keypoints == ''

    def test_parses_values(self):
        parser = argparse.ArgumentParser()
        add_bbox_sizing_args(parser)
        args = parser.parse_args(['--crop_size', '200', '--anchor_keypoints', 'a,b'])
        assert args.crop_size == 200
        assert args.anchor_keypoints == 'a,b'

    def test_works_on_argument_group(self):
        parser = argparse.ArgumentParser()
        add_bbox_sizing_args(parser.add_argument_group('group'))
        assert parser.parse_args(['--crop_ratio', '1.5']).crop_ratio == 1.5


class TestResolveBboxSizing:
    """Test the function resolve_bbox_sizing."""

    def test_default_is_crop_ratio_two(self):
        sizing, anchors = resolve_bbox_sizing(None, None, '')
        assert sizing == {'crop_ratio': 2.0}
        assert anchors == []

    def test_crop_ratio(self):
        sizing, _ = resolve_bbox_sizing(3.0, None, '')
        assert sizing == {'crop_ratio': 3.0}

    def test_crop_size_sets_height_and_width(self):
        sizing, _ = resolve_bbox_sizing(None, 128, '')
        assert sizing == {'crop_height': 128, 'crop_width': 128}

    def test_anchor_keypoints_split(self):
        _, anchors = resolve_bbox_sizing(None, None, 'nose,tail')
        assert anchors == ['nose', 'tail']

    def test_both_sizes_raise(self):
        with pytest.raises(ValueError, match='mutually exclusive'):
            resolve_bbox_sizing(2.0, 100, '')

    def test_non_positive_crop_size_raises(self):
        with pytest.raises(ValueError, match='positive integer'):
            resolve_bbox_sizing(None, 0, '')

    @pytest.mark.parametrize('crop_ratio', [1.0, 0.5])
    def test_crop_ratio_not_above_one_raises(self, crop_ratio):
        with pytest.raises(ValueError, match='greater than 1'):
            resolve_bbox_sizing(crop_ratio, None, '')
