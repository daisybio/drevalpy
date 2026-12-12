"""Tests for grouping wells into numbered concentration series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drevalpy.curation._series import (
    ASSAYS,
    CONDITION_COLUMNS,
    HIERARCHY_COLUMNS,
    SERIES_COLUMNS,
    VIABILITY_COLUMNS,
    number_series,
    validate_columns,
)
from drevalpy.errors import InvalidInputError

METADATA = ("well_plate", "BATCH")


def _wells(*series: tuple) -> pd.DataFrame:
    """Rows from ``(sample, drug, replicate, culture, concentrations, batch)`` tuples, one well per concentration."""
    rows = []
    for sample, drug, replicate, culture, concentrations, batch in series:
        for position, concentration in enumerate(concentrations):
            rows.append(
                {
                    "sample": sample,
                    "drug": drug,
                    "replicate": replicate,
                    "culture": culture,
                    "concentration": concentration,
                    "intensity": 0.5,
                    "position": position,
                    "well_plate": replicate,
                    "BATCH": batch,
                }
            )
    return pd.DataFrame(rows)


FIVE = [0.01, 0.1, 1.0, 10.0, 100.0]


def _number(
    wells: pd.DataFrame, metadata: tuple[str, ...] = METADATA, min_concentrations: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return number_series(wells, metadata=metadata, min_concentrations=min_concentrations)


def _only_series_key(wells: pd.DataFrame) -> pd.DataFrame:
    """Drop ``culture`` and ``position``, keeping ``replicate`` as the series key."""
    return wells.drop(columns=["culture", "position"])


class TestSeries:
    def test_each_plate_is_one_series(self) -> None:
        viability, series = _number(_wells(("c", "d", "P1", "e", FIVE, "x"), ("c", "d", "P2", "e", FIVE, "x")))
        assert series["series_key"].tolist() == ["P1", "P2"]
        assert viability.groupby("replicate").size().tolist() == [5, 5]

    def test_a_missing_well_does_not_move_wells_between_plates(self) -> None:
        """Counting per concentration would put P2's wells into replicate 0 where P1 lacks a concentration."""
        wells = _wells(("c", "d", "P1", "e", FIVE[:4], "x"), ("c", "d", "P2", "e", FIVE, "x"))
        viability, _ = _number(wells)
        assert viability.groupby("replicate")["concentration"].apply(list).tolist() == [FIVE[:4], FIVE]

    def test_the_output_columns_follow_the_contract(self) -> None:
        viability, series = _number(_wells(("c", "d", "P1", "e", FIVE, "x")))
        assert list(viability.columns) == VIABILITY_COLUMNS
        assert list(series.columns) == [*SERIES_COLUMNS, "well_plate", "batch"]

    def test_a_missing_replicate_label_is_its_own_empty_series(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"), ("c", "d", None, "e", FIVE, "x"))
        _, series = _number(wells)
        assert series["series_key"].tolist() == ["", "P1"]

    def test_numeric_series_labels_lose_their_decimal_part(self) -> None:
        _, series = _number(_wells(("c", "d", 7.0, 2.0, FIVE, "x")))
        assert series[["series_key", "culture"]].values.tolist() == [["7", "2"]]

    def test_identifiers_are_native_labels(self) -> None:
        viability, series = _number(_wells(("c", 1001.0, "P1", "e", FIVE, "x")))
        assert set(viability["drug"]) == {"1001"}
        assert series["native_drug"].tolist() == ["1001"]

    def test_numbering_restarts_per_pair_and_follows_the_key(self) -> None:
        wells = _wells(
            ("c", "d", "P2", "e", FIVE, "x"),
            ("c", "d", "P1", "e", FIVE, "x"),
            ("c2", "d", "P9", "e", FIVE, "x"),
        )
        _, series = _number(wells)
        assert series[["native_sample", "series_key", "replicate"]].values.tolist() == [
            ["c", "P1", 0],
            ["c", "P2", 1],
            ["c2", "P9", 0],
        ]

    @pytest.mark.parametrize("column", ["sample", "drug", "concentration", "intensity"])
    def test_a_missing_required_value_drops_the_well(self, column: str) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
        wells.loc[0, column] = None
        viability, _ = _number(wells)
        assert len(viability) == 4

    def test_concentrations_are_rounded(self) -> None:
        wells = _wells(("c", "d", "P1", "e", [0.1 + 1e-15, 0.1, 1.0, 10.0, 100.0], "x"))
        viability, _ = _number(wells)
        assert viability["concentration"].nunique() == 4

    def test_without_a_replicate_column_every_pair_is_one_series(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"), ("c", "d", "P2", "e", FIVE, "x"))
        _, series = _number(wells.drop(columns=["replicate", "culture", "position"]))
        assert len(series) == 1
        assert series.loc[0, "n_doses"] == 5


class TestRepeats:
    def test_a_complete_repeat_block_is_split_by_position(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE + FIVE, "x"))
        wells["intensity"] = [0.1] * 5 + [0.9] * 5
        viability, series = _number(wells)
        assert series["series_key"].tolist() == ["P1#0", "P1#1"]
        assert viability.groupby("replicate")["intensity"].mean().tolist() == pytest.approx([0.1, 0.9])

    def test_a_partial_repeat_is_averaged(self) -> None:
        wells = _wells(("c", "d", "P1", "e", [*FIVE, FIVE[0]], "x"))
        wells["intensity"] = [0.2, 0.5, 0.5, 0.5, 0.5, 0.4]
        viability, series = _number(wells)
        assert len(series) == 1
        assert viability.loc[viability["concentration"] == FIVE[0], "intensity"].item() == pytest.approx(0.3)

    def test_a_single_repeated_concentration_is_averaged_not_split(self) -> None:
        """CTRPv2 puts some compounds on a plate at one concentration in 32 wells; that is no concentration series."""
        _, series = _number(_wells(("c", "d", "P1", "e", [1.0] * 4, "x")))
        assert series[["series_key", "n_doses"]].values.tolist() == [["P1", 1]]

    def test_without_a_position_repeats_are_averaged(self) -> None:
        _, series = _number(_only_series_key(_wells(("c", "d", "P1", "e", FIVE + FIVE, "x"))))
        assert len(series) == 1


class TestShortSeries:
    def test_a_short_series_is_kept_in_the_table_but_not_fitted(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"), ("c", "d", "P2", "e", FIVE[:2], "x"))
        viability, series = _number(wells)
        assert series[["series_key", "eligible", "n_doses"]].values.tolist() == [["P1", True, 5], ["P2", False, 2]]
        assert set(viability["replicate"]) == {0}

    def test_eligible_series_are_numbered_first(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE[:2], "x"), ("c", "d", "P2", "e", FIVE, "x"))
        _, series = _number(wells)
        assert series[["series_key", "replicate"]].values.tolist() == [["P2", 0], ["P1", 1]]


class TestReplicateHierarchy:
    @staticmethod
    def _indices(series: pd.DataFrame) -> list[list]:
        return series[["series_key", "replicate", "biological_replicate", "technical_replicate"]].values.tolist()

    def test_series_sharing_an_culture_are_technical_replicates_of_one_biological(self) -> None:
        wells = _wells(
            ("c", "d", "P1", "e1", FIVE, "x"),
            ("c", "d", "P2", "e1", FIVE, "x"),
            ("c", "d", "P3", "e2", FIVE, "x"),
        )
        _, series = _number(wells)
        assert self._indices(series) == [["P1", 0, 0, 0], ["P2", 1, 0, 1], ["P3", 2, 1, 0]]

    def test_replicates_are_numbered_by_culture_before_key(self) -> None:
        wells = _wells(
            ("c", "d", "P1", "e2", FIVE, "x"),
            ("c", "d", "P2", "e1", FIVE, "x"),
            ("c", "d", "P3", "e2", FIVE, "x"),
        )
        viability, series = _number(wells)
        assert self._indices(series) == [["P2", 0, 0, 0], ["P1", 1, 1, 0], ["P3", 2, 1, 1]]
        assert sorted(viability["replicate"].unique()) == [0, 1, 2]

    def test_a_single_series_pair_is_the_first_of_each(self) -> None:
        _, series = _number(_wells(("c", "d", "P1", "e", FIVE, "x")))
        assert self._indices(series) == [["P1", 0, 0, 0]]

    def test_without_an_culture_column_every_series_is_technical(self) -> None:
        wells = _wells(("c", "d", "P1", "e1", FIVE, "x"), ("c", "d", "P2", "e2", FIVE, "x"))
        _, series = _number(_only_series_key(wells))
        assert self._indices(series) == [["P1", 0, 0, 0], ["P2", 1, 0, 1]]

    def test_a_short_series_keeps_its_place_in_the_hierarchy_but_is_numbered_last(self) -> None:
        wells = _wells(
            ("c", "d", "P1", "e1", FIVE[:2], "x"),
            ("c", "d", "P2", "e1", FIVE, "x"),
            ("c", "d", "P3", "e2", FIVE, "x"),
        )
        viability, series = _number(wells)
        assert self._indices(series) == [["P2", 0, 0, 1], ["P3", 1, 1, 0], ["P1", 2, 0, 0]]
        assert sorted(viability["replicate"].unique()) == [0, 1]

    def test_a_split_repeat_block_is_two_technical_replicates(self) -> None:
        _, series = _number(_wells(("c", "d", "P1", "e", FIVE + FIVE, "x")))
        assert self._indices(series) == [["P1#0", 0, 0, 0], ["P1#1", 1, 0, 1]]

    def test_indices_restart_per_pair(self) -> None:
        wells = _wells(("c", "d", "P1", "e1", FIVE, "x"), ("c", "d2", "P1", "e2", FIVE, "x"))
        _, series = _number(wells)
        assert series[["biological_replicate", "technical_replicate"]].values.tolist() == [[0, 0], [0, 0]]


class TestMetadata:
    def test_metadata_names_are_lowercased(self) -> None:
        _, series = _number(_wells(("c", "d", "P1", "e", FIVE, "2020-01-01")))
        assert series.loc[0, "batch"] == "2020-01-01"

    def test_several_values_in_one_series_are_joined(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "b"))
        wells.loc[0, "BATCH"] = "a"
        _, series = _number(wells)
        assert series.loc[0, "batch"] == "a;b"

    def test_a_missing_metadata_value_stays_missing(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
        wells["BATCH"] = np.nan
        _, series = _number(wells)
        assert pd.isna(series.loc[0, "batch"])


class TestLabels:
    def test_surrounding_whitespace_is_stripped(self) -> None:
        viability, _ = _number(_wells((" c ", "d", "P1", "e", FIVE, "x")))
        assert set(viability["sample"]) == {"c"}

    def test_a_pipe_in_a_label_is_rejected_and_named(self) -> None:
        with pytest.raises(InvalidInputError, match=r"'drug' contain '\|'.*'a\|b'"):
            _number(_wells(("c", "a|b", "P1", "e", FIVE, "x")))

    def test_a_missing_label_does_not_trip_the_guard(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
        wells.loc[0, "drug"] = None
        assert len(_number(wells)[0]) == 4


class TestCultureScoping:
    def test_the_same_replicate_label_in_two_cultures_is_two_series(self) -> None:
        _, series = _number(_wells(("c", "d", "P1", "e1", FIVE, "x"), ("c", "d", "P1", "e2", FIVE, "y")))
        assert series[["culture", "series_key", "biological_replicate", "technical_replicate"]].values.tolist() == [
            ["e1", "P1", 0, 0],
            ["e2", "P1", 1, 0],
        ]
        assert series["batch"].tolist() == ["x", "y"]


def _column(name: str, value: object) -> pd.DataFrame:
    """One plate of five wells carrying *value* in column *name*."""
    wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
    wells[name] = value
    return wells


class TestHierarchyAndConditions:
    VALUES = {
        "screen": "GDSC1",
        "culture": "e",
        "plate": "plate7",
        "date": "2020-03-04",
        "assay": "Syto60",
        "duration_h": 72.0,
        "seeding_density": 1500.0,
    }

    def test_the_contract_columns(self) -> None:
        assert SERIES_COLUMNS[:10] == [
            "native_sample",
            "native_drug",
            "replicate",
            "series_key",
            "screen",
            "culture",
            "plate",
            "date",
            "biological_replicate",
            "technical_replicate",
        ]
        assert SERIES_COLUMNS[10:] == [
            "assay",
            "duration_h",
            "seeding_density",
            "n_doses",
            "min_concentration",
            "max_concentration",
            "eligible",
        ]

    @pytest.mark.parametrize("column", [*HIERARCHY_COLUMNS, *CONDITION_COLUMNS])
    def test_each_column_round_trips(self, column: str) -> None:
        _, series = _number(_column(column, self.VALUES[column]), metadata=())
        assert series.loc[0, column] == self.VALUES[column]

    def test_dtypes(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
        for column, value in self.VALUES.items():
            wells[column] = value
        _, series = _number(wells)
        assert (
            series[["duration_h", "seeding_density", "min_concentration", "max_concentration"]]
            .dtypes.eq("float64")
            .all()
        )
        assert series.loc[0, "date"] == "2020-03-04"

    def test_culture_drives_the_biological_replicate(self) -> None:
        wells = _wells(("c", "d", "P1", "e1", FIVE, "x"), ("c", "d", "P2", "e2", FIVE, "x"))
        _, series = _number(wells)
        assert series[["culture", "biological_replicate", "technical_replicate"]].values.tolist() == [
            ["e1", 0, 0],
            ["e2", 1, 0],
        ]

    def test_missing_values_are_missing_not_empty(self) -> None:
        _, series = _number(_only_series_key(_wells(("c", "d", "P1", "e", FIVE, "x"))))
        for column in ("screen", "culture", "plate", "date", "assay"):
            assert series[column].isna().all()
            assert series[column].tolist() == [None]
        assert series[["duration_h", "seeding_density"]].isna().all().all()

    def test_missing_wells_are_ignored(self) -> None:
        wells = _column("assay", "MTS")
        wells.loc[0, "assay"] = None
        wells["duration_h"] = [np.nan, 72, 72, 72, 72]
        _, series = _number(wells)
        assert series.loc[0, "assay"] == "MTS"
        assert series.loc[0, "duration_h"] == 72

    @pytest.mark.parametrize("column", ["screen", "plate", "date", "assay", "duration_h", "seeding_density"])
    def test_a_value_varying_within_a_series_raises_and_names_it(self, column: str) -> None:
        other = {"screen": "S2", "plate": "p2", "date": "2021-01-01", "assay": "MTS"}.get(column, 99.0)
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"), ("c2", "d", "P1", "e", FIVE, "x"))
        wells[column] = self.VALUES[column]
        wells.loc[wells.index[-1], column] = other
        with pytest.raises(InvalidInputError, match=rf"{column}.*sample='c2', drug='d', culture='e', series key='P1'"):
            _number(wells)

    def test_a_series_split_from_repeat_blocks_may_differ_per_block(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE + FIVE, "x"))
        wells["duration_h"] = [24.0] * 5 + [72.0] * 5
        _, series = _number(wells)
        assert series["duration_h"].tolist() == [24.0, 72.0]

    def test_bad_dates_raise(self) -> None:
        for bad in ("01/02/2020", "2020-13-01", "2020-1-1", 20200101, "2020-01-01T10:00"):
            with pytest.raises(InvalidInputError, match="date"):
                _number(_column("date", bad))

    def test_date_values_are_stored_as_iso_days(self) -> None:
        for value in (
            pd.Timestamp("2020-05-06 07:08"),
            pd.Timestamp("2020-05-06").to_pydatetime(),
            pd.Timestamp("2020-05-06").date(),
        ):
            _, series = _number(_column("date", value))
            assert series.loc[0, "date"] == "2020-05-06"
        wells = _column("date", pd.to_datetime(["2020-05-06"] * 5))
        assert _number(wells)[1].loc[0, "date"] == "2020-05-06"

    def test_an_unknown_assay_raises_listing_the_valid_ones(self) -> None:
        with pytest.raises(InvalidInputError, match="nope") as info:
            _number(_column("assay", "nope"))
        assert all(assay in str(info.value) for assay in ASSAYS)

    @pytest.mark.parametrize("column", ["duration_h", "seeding_density"])
    @pytest.mark.parametrize("bad", [0, -1.0, "abc"])
    def test_non_positive_or_non_numeric_conditions_raise(self, column: str, bad: object) -> None:
        with pytest.raises(InvalidInputError, match=column):
            _number(_column(column, bad))

    def test_the_concentration_range_is_taken_after_averaging(self) -> None:
        wells = _wells(
            ("c", "d", "P1", "e", [0.1 + 1e-15, 0.1, 1.0, 10.0, 100.0], "x"), ("c", "d", "P2", "e", [5.0], "x")
        )
        _, series = _number(wells)
        assert series[["series_key", "min_concentration", "max_concentration", "eligible"]].values.tolist() == [
            ["P1", 0.1, 100.0, True],
            ["P2", 5.0, 5.0, False],
        ]

    def test_the_concentration_range_is_recorded_for_every_split_block(self) -> None:
        _, series = _number(_wells(("c", "d", "P1", "e", FIVE + FIVE, "x")))
        assert series[["series_key", "min_concentration", "max_concentration"]].values.tolist() == [
            ["P1#0", 0.01, 100.0],
            ["P1#1", 0.01, 100.0],
        ]


class TestValidateColumns:
    def test_experiment_is_rejected_with_the_rename_hint(self) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
        wells["experiment"] = "e"
        with pytest.raises(InvalidInputError, match="renamed to 'culture'"):
            validate_columns(wells, METADATA)

    @pytest.mark.parametrize("name", [*HIERARCHY_COLUMNS, *CONDITION_COLUMNS, "min_concentration", "MAX_concentration"])
    def test_metadata_may_not_clash_with_the_new_columns(self, name: str) -> None:
        wells = _wells(("c", "d", "P1", "e", FIVE, "x"))
        wells[name] = 1
        with pytest.raises(InvalidInputError, match="clash"):
            validate_columns(wells, [*METADATA, name])

    def test_valid_input_passes(self) -> None:
        validate_columns(_wells(("c", "d", "P1", "e", FIVE, "x")), METADATA)
