"""Test lightning_pose.io.labels."""

import textwrap
from pathlib import Path

import pandas as pd
import pytest
import torch

from lightning_pose.io import labels as labels_io


class TestFixEmptyFirstRow:
    """Test the fix_empty_first_row function."""

    def test_fix_empty_first_row(self, tmp_path):
        # set up a df that we're trying to fix
        test_csv = textwrap.dedent(
            """
            scorer,test,test,test,test
            bodyparts,bp_1,bp_1,bp_2,bp_2
            coords,x,y,x,y
            labeled-data/test1.png,,,,
            labeled-data/test2.png,,,,
            labeled-data/test3.png,1.0,2.0,3.0,4.0
            """
        )
        test_csv_path = tmp_path / 'test.csv'
        test_csv_path.write_text(test_csv)

        df = pd.read_csv(test_csv_path, header=[0, 1, 2], index_col=0)
        # confirm this df has the problem.
        assert len(df) == 2
        assert df.index.name == 'labeled-data/test1.png'
        assert df.index[0] == 'labeled-data/test2.png'

        # test the fix
        fixed_df = labels_io.fix_empty_first_row(df)
        assert len(fixed_df) == 3
        assert fixed_df.index.name is None
        assert fixed_df.index[0] == 'labeled-data/test1.png'

    def test_fix_empty_first_row_only_row(self, tmp_path):
        """A one-row all-NaN file leaves pandas with no data rows; the fix must stay numeric."""
        test_csv_path = tmp_path / 'test.csv'
        test_csv_path.write_text(
            'scorer,test,test\n'
            'bodyparts,bp_1,bp_1\n'
            'coords,x,y\n'
            'labeled-data/test1.png,,\n'
        )
        df = pd.read_csv(test_csv_path, header=[0, 1, 2], index_col=0)
        assert len(df) == 0

        fixed_df = labels_io.fix_empty_first_row(df)
        assert fixed_df.index.tolist() == ['labeled-data/test1.png']
        assert (fixed_df.dtypes == 'float64').all()


class TestParseLabelCsv:
    """Test the parse_label_csv function."""

    @pytest.fixture
    def standard_csv(self, tmp_path) -> Path:
        """Two-keypoint standard DLC CSV without visibility; frame 1 has one unlabeled kp."""
        content = (
            'scorer,scorer,scorer,scorer,scorer\n'
            'bodyparts,kp1,kp1,kp2,kp2\n'
            'coords,x,y,x,y\n'
            'labeled-data/img01.png,10.0,20.0,30.0,40.0\n'
            'labeled-data/img02.png,50.0,60.0,,\n'
        )
        p = tmp_path / 'standard.csv'
        p.write_text(content)
        return p

    @pytest.fixture
    def visibility_csv(self, tmp_path) -> Path:
        """Two-keypoint CSV with visible column; kp1 visible, kp2 occluded/unlabeled."""
        content = (
            'scorer,scorer,scorer,scorer,scorer,scorer,scorer\n'
            'bodyparts,kp1,kp1,kp1,kp2,kp2,kp2\n'
            'coords,x,y,visible,x,y,visible\n'
            'labeled-data/img01.png,10.0,20.0,2,30.0,40.0,1\n'
            'labeled-data/img02.png,50.0,60.0,2,,,0\n'
        )
        p = tmp_path / 'visibility.csv'
        p.write_text(content)
        return p

    def test_parse_label_csv_standard_keypoint_names(self, standard_csv):
        """Keypoint names are extracted from the bodyparts row."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(standard_csv))
        assert result.keypoint_names == ['kp1', 'kp2']

    def test_parse_label_csv_standard_image_names(self, standard_csv):
        """Image names are read from the index column in order."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(standard_csv))
        assert result.image_names == ['labeled-data/img01.png', 'labeled-data/img02.png']

    def test_parse_label_csv_standard_keypoints_shape(self, standard_csv):
        """Keypoints tensor has shape (N, K, 2) for a standard CSV."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(standard_csv))
        assert result.keypoints.shape == (2, 2, 2)

    def test_parse_label_csv_standard_keypoint_values(self, standard_csv):
        """Labeled coordinates are parsed correctly; unlabeled become NaN."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(standard_csv))
        assert result.keypoints[0, 0, 0] == 10.0
        assert result.keypoints[0, 0, 1] == 20.0
        assert torch.isnan(result.keypoints[1, 1, 0])
        assert torch.isnan(result.keypoints[1, 1, 1])

    def test_parse_label_csv_standard_no_visibility(self, standard_csv):
        """visibility is None for a standard CSV without a visible column."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(standard_csv))
        assert result.visibility is None

    def test_parse_label_csv_visibility_tensor_shape(self, visibility_csv):
        """visibility tensor has shape (N, K) and dtype int64 when column is present."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(visibility_csv))
        assert result.visibility is not None
        assert result.visibility.shape == (2, 2)
        assert result.visibility.dtype == torch.long

    def test_parse_label_csv_visibility_values(self, visibility_csv):
        """visibility values match the CSV contents."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(visibility_csv))
        assert result.visibility is not None
        assert result.visibility[0, 0] == 2  # kp1 frame 0: visible
        assert result.visibility[0, 1] == 1  # kp2 frame 0: occluded
        assert result.visibility[1, 0] == 2  # kp1 frame 1: visible
        assert result.visibility[1, 1] == 0  # kp2 frame 1: not labeled

    def test_parse_label_csv_visibility_keypoints_shape(self, visibility_csv):
        """keypoints tensor is (N, K, 2) — visibility column is stripped."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(visibility_csv))
        assert result.keypoints.shape == (2, 2, 2)

    def test_parse_label_csv_nonexistent_file_raises(self, tmp_path):
        """FileNotFoundError is raised for a path that does not exist."""
        from lightning_pose.io.labels import parse_label_csv
        with pytest.raises(FileNotFoundError):
            parse_label_csv(str(tmp_path / 'nonexistent.csv'))

    def test_parse_label_csv_invalid_visibility_raises(self, tmp_path):
        """ValueError is raised when the visible column contains a value outside {0, 1, 2}."""
        content = (
            'scorer,scorer,scorer,scorer\n'
            'bodyparts,kp1,kp1,kp1\n'
            'coords,x,y,visible\n'
            'labeled-data/img01.png,10.0,20.0,9\n'
        )
        p = tmp_path / 'bad.csv'
        p.write_text(content)
        from lightning_pose.io.labels import parse_label_csv
        with pytest.raises(ValueError, match='invalid values'):
            parse_label_csv(str(p))

    @pytest.mark.parametrize('row', ['50.0,,30.0,40.0', ',60.0,30.0,40.0'])
    def test_parse_label_csv_half_nan_keypoint_raises(self, tmp_path, row):
        """ValueError names the file, image and keypoint when only one of x, y is NaN."""
        content = (
            'scorer,scorer,scorer,scorer,scorer\n'
            'bodyparts,kp1,kp1,kp2,kp2\n'
            'coords,x,y,x,y\n'
            f'labeled-data/img01.png,{row}\n'
        )
        p = tmp_path / 'half_nan.csv'
        p.write_text(content)
        from lightning_pose.io.labels import parse_label_csv
        with pytest.raises(ValueError, match=r'img01\.png / kp1'):
            parse_label_csv(str(p))

    def test_parse_label_csv_half_nan_keypoint_with_visibility_raises(self, tmp_path):
        """The half-NaN check also applies to CSVs with a visible column."""
        content = (
            'scorer,scorer,scorer,scorer\n'
            'bodyparts,kp1,kp1,kp1\n'
            'coords,x,y,visible\n'
            'labeled-data/img01.png,10.0,,2\n'
        )
        p = tmp_path / 'half_nan_vis.csv'
        p.write_text(content)
        from lightning_pose.io.labels import parse_label_csv
        with pytest.raises(ValueError, match='only one of x, y'):
            parse_label_csv(str(p))

    def test_parse_label_csv_full_nan_keypoint_ok(self, standard_csv):
        """A keypoint with both coordinates NaN is valid (unlabeled)."""
        from lightning_pose.io.labels import parse_label_csv
        result = parse_label_csv(str(standard_csv))
        assert torch.isnan(result.keypoints[1, 1]).all()

    def test_parse_label_csv_single_read(self, standard_csv, monkeypatch):
        """The CSV file is read exactly once."""
        import pandas as pd

        from lightning_pose.io.labels import parse_label_csv
        read_count = 0
        original_read_csv = pd.read_csv

        def counting_read_csv(*args, **kwargs):
            nonlocal read_count
            read_count += 1
            return original_read_csv(*args, **kwargs)

        monkeypatch.setattr(pd, 'read_csv', counting_read_csv)
        parse_label_csv(str(standard_csv))
        assert read_count == 1
