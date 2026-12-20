"""
Karachi Housing Finder: Pure Pandas + NumPy + SQLite service layer.
No Streamlit imports belong in this module.
"""

from contextlib import closing
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


_REQUIRED_AREAS_COLS = ("area_id", "area_name", "zone")
_REQUIRED_LISTINGS_COLS = (
    "listing_id",
    "title",
    "area_raw",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
)
_NUMERIC_LISTINGS_COLS = ("bedrooms", "baths", "sqft", "price_crore", "year_built")
_CLEAN_LISTINGS_COLS = [
    "listing_id",
    "title",
    "area_id",
    "area_name",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
]


def _validate_required_columns(
    df: pd.DataFrame,
    required_cols: tuple[str, ...],
    name: str,
) -> None:
    """Raise ValueError when any required column is missing from a DataFrame."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _clean_listings_with_trace(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict[str, pd.DataFrame]]:
    """Run deterministic cleaning rules while capturing rejected/flagged rows."""
    _validate_required_columns(areas_df, _REQUIRED_AREAS_COLS, "areas_df")
    _validate_required_columns(raw_listings_df, _REQUIRED_LISTINGS_COLS, "raw_listings_df")

    areas = areas_df.copy()
    clean = raw_listings_df.copy()
    raw_count = int(len(clean))

    # 1. Deduplicate listing_id (keep first occurrence)
    dup_mask = clean.duplicated(subset=["listing_id"], keep="first")
    duplicates_df = clean.loc[dup_mask].copy()
    clean = clean.loc[~dup_mask].copy()
    duplicates_removed = int(dup_mask.sum())

    # 2. Safe numeric coercion (invalid strings become NaN instead of crashing)
    for col in _NUMERIC_LISTINGS_COLS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    # 3. Standardize messy area_raw strings with existing AREA_MAP and attach area_id
    clean["area_name"] = (
        clean["area_raw"].fillna("").astype(str).str.strip().str.lower().map(AREA_MAP)
    )
    area_lookup = dict(zip(areas["area_name"], areas["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_lookup)

    unmapped_mask = clean["area_name"].isna() | clean["area_id"].isna()
    unmapped_areas_df = clean.loc[unmapped_mask].copy()
    clean = clean.loc[~unmapped_mask].copy()
    unmapped_areas_dropped = int(unmapped_mask.sum())

    # 4. Drop non-positive or missing prices before computing IQR bounds
    non_positive_mask = clean["price_crore"].isna() | (clean["price_crore"] <= 0)
    negative_prices_df = clean.loc[non_positive_mask].copy()
    clean = clean.loc[~non_positive_mask].copy()
    negative_prices_dropped = int(non_positive_mask.sum())

    # 5. Compute IQR fence strictly after dedup + non-positive price removal
    pre_outlier_df = clean.copy()
    if not clean.empty:
        q1 = float(clean["price_crore"].quantile(0.25))
        q3 = float(clean["price_crore"].quantile(0.75))
        iqr = q3 - q1
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = clean["price_crore"] > upper_bound
        outliers_df = clean.loc[outlier_mask].copy()
        clean = clean.loc[~outlier_mask].copy()
        outlier_prices_dropped = int(outlier_mask.sum())
    else:
        q1 = 0.0
        q3 = 0.0
        upper_bound = 0.0
        outliers_df = clean.copy()
        outlier_prices_dropped = 0

    # 6. Keep rows with blank year_built (NO blind dropna!)
    missing_year_mask = clean["year_built"].isna()
    missing_year_built_df = clean.loc[missing_year_mask].copy()
    missing_year_built_kept = int(missing_year_mask.sum())

    # 7. Deterministic column order and row ordering
    clean = (
        clean[_CLEAN_LISTINGS_COLS]
        .sort_values("listing_id", ascending=True)
        .reset_index(drop=True)
    )

    report = {
        "raw_listings": int(raw_count),
        "duplicates_removed": int(duplicates_removed),
        "negative_prices_dropped": int(negative_prices_dropped),
        "outlier_prices_dropped": int(outlier_prices_dropped),
        "missing_year_built_kept": int(missing_year_built_kept),
        "clean_listings": int(len(clean)),
        "unmapped_areas_dropped": int(unmapped_areas_dropped),
        "q1_price_crore": float(round(q1, 2)),
        "q3_price_crore": float(round(q3, 2)),
        "iqr_upper_bound_crore": float(round(upper_bound, 2)),
    }

    trace = {
        "duplicates": duplicates_df.reset_index(drop=True),
        "unmapped_areas": unmapped_areas_df.reset_index(drop=True),
        "negative_prices": negative_prices_df.reset_index(drop=True),
        "outliers": outliers_df.reset_index(drop=True),
        "missing_year_built": missing_year_built_df.sort_values("listing_id").reset_index(drop=True),
        "pre_outlier": pre_outlier_df.reset_index(drop=True),
    }
    return areas, clean, report, trace


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Task 1: Build a repeatable (idempotent) ETL pipeline.
      - Validates inputs without mutating caller DataFrames
      - Deduplicates listing_id, standardizes area names, removes non-positive
        prices and IQR outliers, preserves optional blank year_built values
      - Persists `areas` and `listings` tables to SQLite transactionally and
        writes deterministic `quality_report.json` with native Python types
    """
    target_db = Path(db_path)
    areas, clean, report, _ = _clean_listings_with_trace(areas_df, raw_listings_df)

    target_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(target_db)) as conn:
        with conn:
            areas.to_sql("areas", conn, if_exists="replace", index=False)
            clean.to_sql("listings", conn, if_exists="replace", index=False)

    report_path = target_db.parent / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean, report


def add_price_per_sqft(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with derived `price_per_sqft` (PKR / Sq Ft)."""
    enriched = df.copy()
    price = pd.to_numeric(enriched["price_crore"], errors="coerce")
    sqft = pd.to_numeric(enriched["sqft"], errors="coerce")
    valid = price.notna() & sqft.notna() & (sqft > 0)
    price_per_sqft = pd.Series(np.nan, index=enriched.index, dtype=float)
    price_per_sqft.loc[valid] = np.round(
        (price.loc[valid] * 10_000_000.0) / sqft.loc[valid],
        0,
    )
    enriched["price_per_sqft"] = price_per_sqft
    return enriched


def build_audit_details(
    raw_listings_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    areas_df: pd.DataFrame | None = None,
) -> dict:
    """Dynamically derive removed/flagged records and outlier-impact price stats."""
    raw = raw_listings_df.copy()
    _validate_required_columns(raw, _REQUIRED_LISTINGS_COLS, "raw_listings_df")

    if areas_df is not None:
        _, _, report, trace = _clean_listings_with_trace(areas_df, raw)
        pre_outlier = trace["pre_outlier"]
        duplicates_df = trace["duplicates"]
        unmapped_df = trace["unmapped_areas"]
        negative_df = trace["negative_prices"]
        outliers_df = trace["outliers"]
        missing_year_df = trace["missing_year_built"]
    else:
        dup_mask = raw.duplicated(subset=["listing_id"], keep="first")
        duplicates_df = raw.loc[dup_mask].copy().reset_index(drop=True)
        deduped = raw.loc[~dup_mask].copy()
        for col in _NUMERIC_LISTINGS_COLS:
            deduped[col] = pd.to_numeric(deduped[col], errors="coerce")
        deduped["area_name"] = (
            deduped["area_raw"].fillna("").astype(str).str.strip().str.lower().map(AREA_MAP)
        )
        unmapped_mask = deduped["area_name"].isna()
        unmapped_df = deduped.loc[unmapped_mask].copy().reset_index(drop=True)
        mapped = deduped.loc[~unmapped_mask].copy()
        neg_mask = mapped["price_crore"].isna() | (mapped["price_crore"] <= 0)
        negative_df = mapped.loc[neg_mask].copy().reset_index(drop=True)
        pre_outlier = mapped.loc[~neg_mask].copy()
        if not pre_outlier.empty:
            q1 = float(pre_outlier["price_crore"].quantile(0.25))
            q3 = float(pre_outlier["price_crore"].quantile(0.75))
            upper_bound = q3 + 1.5 * (q3 - q1)
            out_mask = pre_outlier["price_crore"] > upper_bound
            outliers_df = pre_outlier.loc[out_mask].copy().reset_index(drop=True)
        else:
            q1 = q3 = upper_bound = 0.0
            outliers_df = pre_outlier.copy()
        missing_year_df = (
            clean_df.loc[pd.to_numeric(clean_df["year_built"], errors="coerce").isna()]
            .copy()
            .reset_index(drop=True)
        )
        report = {
            "raw_listings": int(len(raw)),
            "duplicates_removed": int(len(duplicates_df)),
            "negative_prices_dropped": int(len(negative_df)),
            "outlier_prices_dropped": int(len(outliers_df)),
            "missing_year_built_kept": int(len(missing_year_df)),
            "clean_listings": int(len(clean_df)),
            "unmapped_areas_dropped": int(len(unmapped_df)),
            "q1_price_crore": float(round(q1, 2)),
            "q3_price_crore": float(round(q3, 2)),
            "iqr_upper_bound_crore": float(round(upper_bound, 2)),
        }

    clean_prices = pd.to_numeric(clean_df["price_crore"], errors="coerce").dropna()
    pre_prices = pd.to_numeric(pre_outlier["price_crore"], errors="coerce").dropna()

    return {
        "report": report,
        "duplicates": duplicates_df,
        "unmapped_areas": unmapped_df,
        "negative_prices": negative_df,
        "outliers": outliers_df,
        "missing_year_built": missing_year_df,
        "price_stats": {
            "mean_before_outlier_crore": float(round(pre_prices.mean(), 2)) if not pre_prices.empty else 0.0,
            "mean_after_outlier_crore": float(round(clean_prices.mean(), 2)) if not clean_prices.empty else 0.0,
            "median_before_outlier_crore": float(round(pre_prices.median(), 2)) if not pre_prices.empty else 0.0,
            "median_after_outlier_crore": float(round(clean_prices.median(), 2)) if not clean_prices.empty else 0.0,
            "q1_price_crore": report["q1_price_crore"],
            "q3_price_crore": report["q3_price_crore"],
            "iqr_upper_bound_crore": report["iqr_upper_bound_crore"],
        },
    }


SQL_ALL_LISTINGS = """
    SELECT
        l.listing_id,
        l.title,
        a.area_name,
        a.zone,
        l.bedrooms,
        l.baths,
        l.sqft,
        l.price_crore,
        l.year_built
    FROM listings AS l
    INNER JOIN areas AS a ON l.area_id = a.area_id
    ORDER BY l.listing_id ASC;
""".strip()

SQL_AREA_SUMMARY = """
    SELECT
        a.area_name,
        a.zone,
        COUNT(l.listing_id) AS listing_count,
        ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
        ROUND(MIN(l.price_crore), 2) AS min_price_crore,
        ROUND(MAX(l.price_crore), 2) AS max_price_crore,
        ROUND(AVG(l.sqft), 0) AS avg_sqft,
        ROUND(AVG(l.price_crore * 10000000.0 / NULLIF(l.sqft, 0)), 0) AS avg_price_per_sqft
    FROM areas AS a
    INNER JOIN listings AS l ON a.area_id = l.area_id
    GROUP BY a.area_name, a.zone
    HAVING COUNT(l.listing_id) >= ?
    ORDER BY avg_price_crore DESC, a.area_name ASC;
""".strip()

SQL_EMPTY_AREAS = """
    SELECT
        a.area_id,
        a.area_name,
        a.zone
    FROM areas AS a
    LEFT JOIN listings AS l ON a.area_id = l.area_id
    WHERE l.listing_id IS NULL
    ORDER BY a.area_name ASC;
""".strip()


def _require_db_path(db_path: Path) -> Path:
    """Validate that the SQLite database path exists before opening a connection."""
    target_db = Path(db_path)
    if not target_db.exists():
        raise FileNotFoundError(f"SQLite database not found: {target_db}")
    return target_db


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: Return all clean listings joined with neighborhood `zone` from SQLite."""
    target_db = _require_db_path(db_path)
    with closing(sqlite3.connect(target_db)) as conn:
        return pd.read_sql_query(SQL_ALL_LISTINGS, conn)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?."""
    if isinstance(min_listings, bool) or not isinstance(min_listings, (int, np.integer)):
        raise ValueError("min_listings must be a non-negative integer.")
    min_count = int(min_listings)
    if min_count < 0:
        raise ValueError("min_listings must be >= 0.")

    target_db = _require_db_path(db_path)
    with closing(sqlite3.connect(target_db)) as conn:
        return pd.read_sql_query(SQL_AREA_SUMMARY, conn, params=(min_count,))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL to find areas with zero listings."""
    target_db = _require_db_path(db_path)
    with closing(sqlite3.connect(target_db)) as conn:
        return pd.read_sql_query(SQL_EMPTY_AREAS, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Rank the closest matching Karachi homes by `MATCH_FEATURE_COLS`
    (`bedrooms`, `sqft`, `price_crore`) using min-max scaling and Euclidean distance.

    How it works:
      1. Min-max scaling maps each feature column onto a shared `[0.0, 1.0]` scale
         so large-magnitude features (e.g., Sq Ft in the thousands) do not drown out
         small-magnitude features (e.g., Bedrooms in single digits).
      2. Zero-span columns (constant values or a single-row subset) fall back to
         `span = 1.0` to prevent division by zero.
      3. The buyer's target vector is scaled using the EXACT same `col_min` and
         `safe_span` as the candidate listings.
      4. Euclidean distance (`np.linalg.norm(norm_matrix - target_norm, axis=1)`)
         measures straight-line closeness across all three scaled dimensions and
         is converted to a `0..100%` `match_pct` score via `1 - dist / sqrt(d)`.

    Why Euclidean distance instead of cosine similarity?
      Cosine similarity compares only the *direction* (ratio) of two vectors and
      ignores magnitude/scale. A 2-bed / 1000 sqft / 1.5 Cr apartment and a
      4-bed / 2000 sqft / 3.0 Cr house share the exact same ratio and would score
      100% identical under cosine similarity, even though they are completely
      different homes for a buyer.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
        raise ValueError("top_n must be an integer >= 1.")
    limit = int(top_n)

    missing_cols = [col for col in MATCH_FEATURE_COLS if col not in listings_df.columns]
    if missing_cols:
        raise ValueError(f"listings_df is missing required match columns: {missing_cols}")

    target_raw = np.array(
        [float(target_bedrooms), float(target_sqft), float(target_price_crore)],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(target_raw)):
        raise ValueError("Target bedrooms, sqft, and price_crore must be finite numbers.")

    if listings_df.empty:
        empty = add_price_per_sqft(listings_df.copy()) if "sqft" in listings_df.columns and "price_crore" in listings_df.columns else listings_df.copy()
        empty["match_pct"] = pd.Series(dtype=float)
        empty["budget_diff_crore"] = pd.Series(dtype=float)
        return empty

    ranked = listings_df.copy()
    raw_matrix = ranked[MATCH_FEATURE_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw_matrix)):
        raise ValueError("Feature columns used for matching must contain only finite numeric values.")

    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    safe_span = np.where((col_max - col_min) == 0, 1.0, col_max - col_min)

    norm_matrix = (raw_matrix - col_min) / safe_span
    target_norm = (target_raw - col_min) / safe_span

    distances = np.linalg.norm(norm_matrix - target_norm, axis=1)
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    ranked["match_pct"] = np.round(np.maximum(0.0, 1.0 - distances / max_dist) * 100.0, 1)
    ranked["budget_diff_crore"] = np.round(
        pd.to_numeric(ranked["price_crore"], errors="coerce") - float(target_price_crore),
        2,
    )
    ranked = add_price_per_sqft(ranked)

    sort_cols = ["match_pct", "listing_id"] if "listing_id" in ranked.columns else ["match_pct"]
    sort_asc = [False, True] if "listing_id" in ranked.columns else [False]

    return ranked.sort_values(sort_cols, ascending=sort_asc).head(limit).reset_index(drop=True)
