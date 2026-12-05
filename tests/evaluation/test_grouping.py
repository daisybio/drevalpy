"""Tests for ``drevalpy.evaluation._grouping``: the study label of a sample ID."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.evaluation._grouping import defined_labels, describe_grouping, group_labeller
from tests.synthetic import make_run_result


class TestGroupLabels:
    @pytest.mark.parametrize("sample_id", ["CL_1", "::CL_1"])
    def test_a_sample_id_without_a_study_prefix_has_no_study(self, sample_id):
        run = make_run_result(n_pairs=2)
        run.sample_ids = np.array(["GDSC2::CL_1", sample_id])

        labels = group_labeller("study")(run)

        assert labels[0] == "GDSC2"
        assert labels[1] is np.nan
        assert defined_labels(labels).tolist() == [True, False]


@pytest.mark.parametrize(
    ("grouping", "expected"),
    [
        ("drug", ("drug", "drugs")),
        ("sample", ("sample", "samples")),
        ("study", ("study", "studies")),
        ("tissue", ("tissue group", "groups")),
        ("sample:tissue", ("tissue group", "groups")),
        ("drug:drug_name", ("drug_name group", "groups")),
    ],
)
def test_describe_grouping_names_the_unit_and_its_plural(grouping: str, expected: tuple[str, str]) -> None:
    assert describe_grouping(grouping) == expected
