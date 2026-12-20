"""Extended tests, raw-data immutability checks, and headless AppTest UI checks."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from app import VIEW_OPTIONS, _render_matcher_view, sanitize_csv_for_export
from housing_service import (
    add_price_per_sqft,
    build_audit_details,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

RAW_DIR = APP_DIR / "data" / "raw"
BASELINE_HASHES_PATH = Path(__file__).resolve().parent / "raw_hashes_baseline.json"

EXPECTED_REPORT_KEYS = {
    "raw_listings",
    "duplicates_removed",
    "negative_prices_dropped",
    "outlier_prices_dropped",
    "missing_year_built_kept",
    "clean_listings",
    "unmapped_areas_dropped",
    "q1_price_crore",
    "q3_price_crore",
    "iqr_upper_bound_crore",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def test_raw_data_hashes_match_baseline() -> None:
    baseline = json.loads(BASELINE_HASHES_PATH.read_text(encoding="utf-8"))
    for rel_path, expected_hash in baseline.items():
        actual_hash = _sha256_file(APP_DIR / rel_path)
        assert actual_hash == expected_hash.lower(), f"Raw file modified: {rel_path}"


def test_etl_does_not_mutate_inputs_and_validates_schema(tmp_path: Path) -> None:
    areas_df = pd.read_csv(RAW_DIR / "areas.csv")
    raw_listings_df = pd.read_csv(RAW_DIR / "listings_raw.csv")
    areas_snapshot = areas_df.copy(deep=True)
    raw_snapshot = raw_listings_df.copy(deep=True)

    run_housing_etl(areas_df, raw_listings_df, tmp_path / "karachi_housing.db")

    pd.testing.assert_frame_equal(areas_df, areas_snapshot)
    pd.testing.assert_frame_equal(raw_listings_df, raw_snapshot)

    with pytest.raises(ValueError, match="areas_df"):
        run_housing_etl(areas_df.drop(columns=["zone"]), raw_listings_df, tmp_path / "bad1.db")

    with pytest.raises(ValueError, match="raw_listings_df"):
        run_housing_etl(areas_df, raw_listings_df.drop(columns=["price_crore"]), tmp_path / "bad2.db")


def test_iqr_scope_drops_only_extreme_outlier_and_preserves_luxury_homes(tmp_path: Path) -> None:
    areas_df = pd.read_csv(RAW_DIR / "areas.csv")
    raw_listings_df = pd.read_csv(RAW_DIR / "listings_raw.csv")
    clean_df, report = run_housing_etl(areas_df, raw_listings_df, tmp_path / "karachi_housing.db")
    audit = build_audit_details(raw_listings_df, clean_df, areas_df)

    # Strictly H122 (999.0 Cr) dropped as outlier; legitimate expensive homes kept
    assert audit["outliers"]["listing_id"].tolist() == ["H122"]
    assert "H103" in clean_df["listing_id"].tolist()
    assert "H107" in clean_df["listing_id"].tolist()
    assert report["q1_price_crore"] == 2.4
    assert report["q3_price_crore"] == 5.9
    assert report["iqr_upper_bound_crore"] == 11.15
    assert audit["price_stats"]["mean_before_outlier_crore"] > audit["price_stats"]["mean_after_outlier_crore"]


def test_quality_report_exact_keys_native_types_and_idempotency(tmp_path: Path) -> None:
    areas_df = pd.read_csv(RAW_DIR / "areas.csv")
    raw_listings_df = pd.read_csv(RAW_DIR / "listings_raw.csv")
    db_path = tmp_path / "karachi_housing.db"

    _, report1 = run_housing_etl(areas_df, raw_listings_df, db_path)
    _, report2 = run_housing_etl(areas_df, raw_listings_df, db_path)
    disk_report = json.loads((tmp_path / "quality_report.json").read_text(encoding="utf-8"))

    assert set(report1.keys()) == EXPECTED_REPORT_KEYS
    assert set(disk_report.keys()) == EXPECTED_REPORT_KEYS
    assert report1 == report2 == disk_report

    for key, val in report1.items():
        assert type(val) in (int, float), f"{key} has non-native type {type(val)}"
        assert not isinstance(val, bool)


def test_unmapped_area_tracked_without_crashing(tmp_path: Path) -> None:
    areas_df = pd.read_csv(RAW_DIR / "areas.csv")
    raw_listings_df = pd.read_csv(RAW_DIR / "listings_raw.csv")
    extra = pd.DataFrame(
        [
            {
                "listing_id": "H999",
                "title": "Unknown Neighborhood Flat",
                "area_raw": "Unknown Town XYZ",
                "bedrooms": 2,
                "baths": 2,
                "sqft": 1000,
                "price_crore": 2.0,
                "year_built": 2020,
            }
        ]
    )
    combined = pd.concat([raw_listings_df, extra], ignore_index=True)

    clean_df, report = run_housing_etl(areas_df, combined, tmp_path / "unmapped.db")
    assert report["unmapped_areas_dropped"] == 1
    assert report["clean_listings"] == 20
    assert clean_df["area_id"].isna().sum() == 0
    assert clean_df["area_name"].isna().sum() == 0


def test_sql_validation_and_injection_resistance(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.db"
    with pytest.raises(FileNotFoundError):
        query_all_listings(missing_db)
    with pytest.raises(FileNotFoundError):
        query_area_summary(missing_db, min_listings=1)
    with pytest.raises(FileNotFoundError):
        query_empty_areas(missing_db)

    areas_df = pd.read_csv(RAW_DIR / "areas.csv")
    raw_listings_df = pd.read_csv(RAW_DIR / "listings_raw.csv")
    db_path = tmp_path / "karachi_housing.db"
    run_housing_etl(areas_df, raw_listings_df, db_path)

    for bad_value in (-1, True, False, "1 OR 1=1; DROP TABLE listings; --"):
        with pytest.raises(ValueError):
            query_area_summary(db_path, min_listings=bad_value)  # type: ignore[arg-type]

    # Passing an absurdly high min_listings returns 0 rows cleanly without error
    assert query_area_summary(db_path, min_listings=999).empty


def test_matcher_edge_cases_and_price_per_sqft(tmp_path: Path) -> None:
    areas_df = pd.read_csv(RAW_DIR / "areas.csv")
    raw_listings_df = pd.read_csv(RAW_DIR / "listings_raw.csv")
    db_path = tmp_path / "karachi_housing.db"
    run_housing_etl(areas_df, raw_listings_df, db_path)
    all_listings = query_all_listings(db_path)

    # Empty DataFrame
    empty_res = find_similar_homes(all_listings.iloc[0:0], 3, 1800, 3.8, top_n=5)
    assert empty_res.empty
    assert "match_pct" in empty_res.columns

    # Single-row DataFrame (constant span -> must not divide by zero or NaN)
    one_row = all_listings.iloc[[0]].copy()
    single_res = find_similar_homes(
        one_row,
        target_bedrooms=int(one_row["bedrooms"].iloc[0]),
        target_sqft=int(one_row["sqft"].iloc[0]),
        target_price_crore=float(one_row["price_crore"].iloc[0]),
        top_n=3,
    )
    assert len(single_res) == 1
    assert np.isfinite(single_res["match_pct"].iloc[0])
    assert single_res["match_pct"].iloc[0] == 100.0

    # Constant-column DataFrame (span == 0 on all columns)
    const_df = pd.concat([one_row, one_row.assign(listing_id="H_DUP2")], ignore_index=True)
    const_res = find_similar_homes(const_df, 3, 1850, 4.2, top_n=2)
    assert len(const_res) == 2
    assert np.all(np.isfinite(const_res["match_pct"].to_numpy()))

    # Exact price_per_sqft formula and zero-sqft safety
    ppsf_df = add_price_per_sqft(
        pd.DataFrame({"price_crore": [2.0, 3.5], "sqft": [1000, 0]})
    )
    assert ppsf_df["price_per_sqft"].iloc[0] == 20000.0
    assert pd.isna(ppsf_df["price_per_sqft"].iloc[1])


def test_sanitize_csv_for_export_strings_only_and_preserves_negatives() -> None:
    df = pd.DataFrame(
        {
            "title_str": ["=SUM(A1:A2)", "+cmd", "-1+2", "@risk", "\ttab", "\rcr", "Clean Home"],
            "title_obj": pd.Series(["=1+1", -0.5, "Safe"], dtype="object").reindex(range(7)).fillna("Safe"),
            "budget_diff_crore": [-0.5, -1.25, 0.0, 0.4, 2.1, -0.01, 3.5],
            "count": [-2, -1, 0, 1, 2, 3, 4],
        }
    )
    out = sanitize_csv_for_export(df)

    # All dangerous string values neutralized
    for idx in range(6):
        assert out["title_str"].iloc[idx].startswith("'")
    assert out["title_str"].iloc[6] == "Clean Home"

    # Mixed object column neutralizes formula string but leaves embedded float -0.5 untouched
    assert out["title_obj"].iloc[0] == "'=1+1"
    assert out["title_obj"].iloc[1] == -0.5

    # Numeric columns keep exact negative values and numeric dtypes
    assert pd.api.types.is_numeric_dtype(out["budget_diff_crore"].dtype)
    assert out["budget_diff_crore"].iloc[0] == -0.5
    assert out["budget_diff_crore"].iloc[1] == -1.25
    assert pd.api.types.is_numeric_dtype(out["count"].dtype)
    assert out["count"].iloc[0] == -2


def test_apptest_all_four_views_and_rerun_etl() -> None:
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # View 1: Matcher — switch area filter and confirm zero exceptions
    at.selectbox(key="area_filter").select("Clifton").run()
    assert len(at.exception) == 0
    at.selectbox(key="area_filter").select("All Areas").run()
    assert len(at.exception) == 0

    # View 2: Neighborhood SQL Explorer — switch dynamic min_listings radio
    at.radio(key="takehome_housing_view").set_value(VIEW_OPTIONS[1]).run()
    assert len(at.exception) == 0
    min_radio = at.radio(key="min_listings_choice")
    assert len(min_radio.options) >= 2
    min_radio.set_value(min_radio.options[-1]).run()
    assert len(at.exception) == 0

    # View 3: Honest EDA Charts
    at.radio(key="takehome_housing_view").set_value(VIEW_OPTIONS[2]).run()
    assert len(at.exception) == 0

    # View 4: Raw vs Clean ETL Audit — click Re-Run ETL button
    at.radio(key="takehome_housing_view").set_value(VIEW_OPTIONS[3]).run()
    assert len(at.exception) == 0
    at.button(key="rerun_etl_btn").click().run()
    assert len(at.exception) == 0


def test_apptest_top_n_guard_zero_and_one_row() -> None:
    def _run_zero_row() -> None:
        import sys
        from pathlib import Path
        import pandas as pd
        import streamlit as st

        app_dir = Path(r"E:\PSEB BOOTCAMP\Karachi House Finder Project\House Finder Project")
        if str(app_dir) not in sys.path:
            sys.path.insert(0, str(app_dir))
        from app import _render_matcher_view

        df = pd.DataFrame(
            [
                {
                    "listing_id": "H108",
                    "title": "3-Bed Family Flat Block 5",
                    "area_name": "Clifton",
                    "zone": "South",
                    "bedrooms": 3,
                    "baths": 3,
                    "sqft": 1750,
                    "price_crore": 3.9,
                    "year_built": float("nan"),
                    "price_per_sqft": 22286.0,
                }
            ]
        )
        # Simulate stale/unmatched filter state yielding 0 candidates
        st.session_state["area_filter"] = "NoSuchArea"
        _render_matcher_view(df)

    def _run_single_row() -> None:
        import sys
        from pathlib import Path
        import pandas as pd

        app_dir = Path(r"E:\PSEB BOOTCAMP\Karachi House Finder Project\House Finder Project")
        if str(app_dir) not in sys.path:
            sys.path.insert(0, str(app_dir))
        from app import _render_matcher_view

        df = pd.DataFrame(
            [
                {
                    "listing_id": "H108",
                    "title": "3-Bed Family Flat Block 5",
                    "area_name": "Clifton",
                    "zone": "South",
                    "bedrooms": 3,
                    "baths": 3,
                    "sqft": 1750,
                    "price_crore": 3.9,
                    "year_built": float("nan"),
                    "price_per_sqft": 22286.0,
                }
            ]
        )
        _render_matcher_view(df)

    at_zero = AppTest.from_function(_run_zero_row, default_timeout=15)
    at_zero.run()
    assert len(at_zero.exception) == 0
    assert not any(s.key == "top_n_choice" for s in at_zero.slider)

    at_single = AppTest.from_function(_run_single_row, default_timeout=15)
    at_single.run()
    assert len(at_single.exception) == 0
    # Slider for top_n must NOT be rendered when candidate set has 1 row
    assert not any(s.key == "top_n_choice" for s in at_single.slider)
