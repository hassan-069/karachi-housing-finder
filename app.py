"""
Karachi Housing Finder — Functional Core Streamlit Application
===============================================================
Run:
    streamlit run app.py

Architecture:
    - All ETL, SQLite joins, validation, and Euclidean matching live in `housing_service.py`.
    - `app.py` handles UI rendering, dynamic controls, caching, safe CSV exports, and charts.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    SQL_ALL_LISTINGS,
    SQL_AREA_SUMMARY,
    SQL_EMPTY_AREAS,
    add_price_per_sqft,
    build_audit_details,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

VIEW_OPTIONS = [
    "1. Find Similar Homes (Matcher)",
    "2. Neighborhood SQL Explorer",
    "3. Honest EDA Charts",
    "4. Raw vs Clean ETL Audit",
]


def sanitize_csv_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """
    Neutralize spreadsheet formula injection on string/object columns ONLY.

    Numeric columns (int/float/nullable numeric) are left completely untouched so
    legitimate negative values such as `-0.5` remain numeric and intact.
    """
    safe_df = df.copy()
    for col_name in safe_df.columns:
        series = safe_df[col_name]
        if pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype):
            safe_df[col_name] = series.map(
                lambda val: (
                    f"'{val}"
                    if isinstance(val, str) and val.startswith(_FORMULA_PREFIXES)
                    else val
                )
            )
    return safe_df


def df_to_safe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes after sanitizing string columns."""
    return sanitize_csv_for_export(df).to_csv(index=False).encode("utf-8")


def _format_year_built(value: object) -> str:
    """Format nullable year_built cleanly for UI display."""
    if pd.isna(value):
        return "Not listed"
    return str(int(float(value)))


def _format_budget_diff(value: object) -> str:
    """Format budget_diff_crore with explicit sign."""
    if pd.isna(value):
        return "N/A"
    diff = float(value)
    if diff == 0:
        return "0.00 Cr (exact)"
    sign = "+" if diff > 0 else ""
    label = "over budget" if diff > 0 else "under budget"
    return f"{sign}{diff:.2f} Cr ({label})"


def _format_pkr_sqft(value: object) -> str:
    """Format PKR per Sq Ft cleanly for card display."""
    if pd.isna(value):
        return "N/A"
    return f"PKR {int(round(float(value))):,}/sqft"


@st.cache_data
def load_listings_cached(db_path_str: str, db_mtime_ns: int) -> pd.DataFrame:
    """Load clean listings from SQLite, keyed on DB file mtime_ns."""
    _ = db_mtime_ns
    return query_all_listings(Path(db_path_str))


@st.cache_data
def load_area_summary_cached(db_path_str: str, db_mtime_ns: int, min_listings: int) -> pd.DataFrame:
    """Load neighborhood summary via parameterized HAVING query, keyed on mtime_ns."""
    _ = db_mtime_ns
    return query_area_summary(Path(db_path_str), min_listings=min_listings)


@st.cache_data
def load_empty_areas_cached(db_path_str: str, db_mtime_ns: int) -> pd.DataFrame:
    """Load zero-listing neighborhoods via LEFT JOIN, keyed on mtime_ns."""
    _ = db_mtime_ns
    return query_empty_areas(Path(db_path_str))


def clear_db_caches() -> None:
    """Clear all mtime-keyed SQLite read caches after re-running ETL."""
    load_listings_cached.clear()
    load_area_summary_cached.clear()
    load_empty_areas_cached.clear()


def ensure_database_ready(areas_raw_df: pd.DataFrame, listings_raw_df: pd.DataFrame) -> dict:
    """Auto-run the idempotent ETL on startup (or fresh clone when *.db is missing)."""
    if not DB_PATH.exists() or "housing_report" not in st.session_state:
        _, report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        clear_db_caches()
        st.session_state["housing_report"] = report
    return st.session_state["housing_report"]


def _build_removed_rows_table(audit: dict) -> pd.DataFrame:
    """Assemble a dynamic table of rejected rows with explicit drop reasons."""
    frames: list[pd.DataFrame] = []
    reason_map = [
        ("duplicates", "Duplicate listing_id"),
        ("unmapped_areas", "Unmapped area_raw"),
        ("negative_prices", "Non-positive or missing price"),
        ("outliers", "Price above IQR upper bound"),
    ]
    for key, reason in reason_map:
        subset = audit[key].copy()
        if not subset.empty:
            subset = subset.assign(removal_reason=reason)
            frames.append(subset)
    if not frames:
        return pd.DataFrame(columns=["listing_id", "title", "area_raw", "price_crore", "removal_reason"])
    return pd.concat(frames, ignore_index=True)


def _compute_dynamic_findings(
    listings_with_metrics: pd.DataFrame,
    empty_areas_df: pd.DataFrame,
    audit: dict,
) -> list[str]:
    """Compute evidence-based market findings strictly from live cleaned data."""
    findings: list[str] = []
    if listings_with_metrics.empty:
        return ["No clean listings are available to generate findings."]

    median_by_area = (
        listings_with_metrics.groupby("area_name", as_index=False)["price_crore"]
        .median()
        .sort_values("price_crore", ascending=False)
    )
    top_area = median_by_area.iloc[0]
    low_area = median_by_area.iloc[-1]
    findings.append(
        f"**Price Gap Across Neighborhoods:** **{top_area['area_name']}** has the highest median home price "
        f"(**{top_area['price_crore']:.2f} Cr**), while **{low_area['area_name']}** has the lowest "
        f"(**{low_area['price_crore']:.2f} Cr**) — a **{top_area['price_crore'] / low_area['price_crore']:.1f}x** gap."
    )

    ppsf_by_area = (
        listings_with_metrics.groupby("area_name", as_index=False)["price_per_sqft"]
        .median()
        .dropna(subset=["price_per_sqft"])
        .sort_values("price_per_sqft", ascending=False)
    )
    if not ppsf_by_area.empty:
        top_ppsf = ppsf_by_area.iloc[0]
        findings.append(
            f"**Unit Value Insight (PKR / Sq Ft):** Measuring value per square foot ranks **{top_ppsf['area_name']}** "
            f"highest at a median of **PKR {int(round(top_ppsf['price_per_sqft'])):,}/sqft**, highlighting why "
            f"total ticket price alone does not tell the whole pricing story."
        )

    stats = audit["price_stats"]
    if audit["report"]["outlier_prices_dropped"] > 0:
        findings.append(
            f"**Outlier Distortion Proof:** Dropping **{audit['report']['outlier_prices_dropped']}** IQR outlier "
            f"(above **{stats['iqr_upper_bound_crore']:.2f} Cr**) reduced the mean price from "
            f"**{stats['mean_before_outlier_crore']:.2f} Cr** to **{stats['mean_after_outlier_crore']:.2f} Cr**, "
            f"while the median barely moved (**{stats['median_before_outlier_crore']:.2f} Cr** to "
            f"**{stats['median_after_outlier_crore']:.2f} Cr**)."
        )

    if not empty_areas_df.empty:
        empty_names = ", ".join(empty_areas_df["area_name"].tolist())
        findings.append(
            f"**Catalog Supply Gap:** The `LEFT JOIN` audit surfaced **{len(empty_areas_df)}** neighborhood(s) "
            f"with zero active listings: **{empty_names}**."
        )
    return findings


def _render_matcher_view(listings_with_metrics: pd.DataFrame) -> None:
    """View 1: Dynamic controls + guarded Top N + Euclidean home matcher."""
    st.subheader("Pick Your Ideal Home Specs")

    bedroom_options = sorted(listings_with_metrics["bedrooms"].dropna().astype(int).unique().tolist())
    default_bed_idx = min(1, len(bedroom_options) - 1)

    sqft_vals = listings_with_metrics["sqft"].dropna().astype(float)
    sqft_min = int(np.floor(sqft_vals.min() / 100.0) * 100)
    sqft_max = int(np.ceil(sqft_vals.max() / 100.0) * 100)
    sqft_default = int(np.clip(round(float(sqft_vals.median()) / 100.0) * 100, sqft_min, sqft_max))

    price_vals = listings_with_metrics["price_crore"].dropna().astype(float)
    price_min = float(np.floor(price_vals.min() * 5.0) / 5.0)
    price_max = float(np.ceil(price_vals.max() * 5.0) / 5.0)
    price_default = float(np.clip(round(float(price_vals.median()) * 5.0) / 5.0, price_min, price_max))

    area_options = ["All Areas"] + sorted(listings_with_metrics["area_name"].dropna().unique().tolist())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target_bedrooms = st.radio(
            "Bedrooms",
            options=bedroom_options,
            index=default_bed_idx,
            horizontal=True,
            key="bed_choice",
        )
    with c2:
        if sqft_min < sqft_max:
            target_sqft = st.slider(
                "Area (Sq Ft)",
                min_value=sqft_min,
                max_value=sqft_max,
                value=sqft_default,
                step=100,
                key="sqft_choice",
            )
        else:
            target_sqft = sqft_min
            st.number_input("Area (Sq Ft)", value=sqft_min, disabled=True, key="sqft_fixed")
    with c3:
        if price_min < price_max:
            target_price = st.slider(
                "Target Budget (PKR Crore)",
                min_value=price_min,
                max_value=price_max,
                value=price_default,
                step=0.2,
                key="price_choice",
            )
        else:
            target_price = price_min
            st.number_input("Target Budget (PKR Crore)", value=price_min, disabled=True, key="price_fixed")
    with c4:
        selected_area = st.selectbox("Area Filter (optional)", options=area_options, key="area_filter")

    candidate_df = (
        listings_with_metrics.copy()
        if selected_area == "All Areas"
        else listings_with_metrics.loc[listings_with_metrics["area_name"] == selected_area].copy()
    )

    n_candidates = len(candidate_df)
    if n_candidates == 0:
        st.info("No listings match the selected area filter. Choose another neighborhood to see matches.")
        return

    if n_candidates == 1:
        top_n = 1
        st.caption("Showing the only matching listing available in this filtered selection.")
    else:
        slider_max = min(10, n_candidates)
        slider_default = min(5, slider_max)
        top_n = st.slider(
            "Top N Matches to Display",
            min_value=1,
            max_value=slider_max,
            value=slider_default,
            key="top_n_choice",
        )

    matches_df = find_similar_homes(
        candidate_df,
        target_bedrooms=int(target_bedrooms),
        target_sqft=int(target_sqft),
        target_price_crore=float(target_price),
        top_n=int(top_n),
    )

    # Top match highlight cards (up to 3) using native bordered containers
    highlight_count = min(3, len(matches_df))
    st.markdown("#### Top Closest Matches")
    card_cols = st.columns(highlight_count)
    for idx in range(highlight_count):
        row = matches_df.iloc[idx]
        with card_cols[idx]:
            with st.container(border=True):
                st.markdown(f"**#{idx + 1} · {row['listing_id']} — {row['title']}**")
                st.caption(f"{row['area_name']} · {row['zone']} Zone")
                st.metric("Price (PKR Crore)", f"{row['price_crore']:.2f} Cr", _format_budget_diff(row["budget_diff_crore"]), delta_color="inverse")
                st.progress(float(np.clip(row["match_pct"] / 100.0, 0.0, 1.0)), text=f"Match Score: {row['match_pct']:.1f}%")
                st.caption(
                    f"{int(row['bedrooms'])} Bed · {int(row['baths'])} Bath · {int(row['sqft']):,} Sq Ft · "
                    f"{_format_pkr_sqft(row['price_per_sqft'])} · Built: {_format_year_built(row['year_built'])}"
                )

    st.markdown("#### Full Comparison Table")
    st.caption(
        "Budget Diff (`budget_diff_crore`): **+ means over budget, - means under budget.** "
        "`price_per_sqft` is computed as `(price_crore * 10,000,000) / sqft`."
    )

    display_cols = [
        "listing_id",
        "title",
        "area_name",
        "zone",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "budget_diff_crore",
        "price_per_sqft",
        "year_built",
        "match_pct",
    ]
    display_df = matches_df[display_cols].copy()
    display_df["year_built"] = display_df["year_built"].map(_format_year_built)

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "price_crore": st.column_config.NumberColumn("Price (Cr)", format="%.2f"),
            "budget_diff_crore": st.column_config.NumberColumn(
                "Budget Diff (Cr)",
                help="+ means over budget, - means under budget",
                format="%+.2f",
            ),
            "price_per_sqft": st.column_config.NumberColumn("Price / Sq Ft (PKR)", format="%,.0f"),
            "sqft": st.column_config.NumberColumn("Sq Ft", format="%,d"),
            "match_pct": st.column_config.ProgressColumn("Match %", min_value=0.0, max_value=100.0, format="%.1f%%"),
            "year_built": st.column_config.TextColumn("Year Built"),
        },
    )

    st.download_button(
        label="Download Matches CSV",
        data=df_to_safe_csv_bytes(matches_df),
        file_name="karachi_housing_matches.csv",
        mime="text/csv",
        key="download_matches_csv",
    )

    with st.expander("Why Euclidean distance instead of cosine similarity?"):
        st.write(
            "Cosine similarity compares only the **direction (ratio)** between two homes and ignores overall size/scale. "
            "For example, a **2-bed / 1,000 sqft / 1.5 Cr** flat and a **4-bed / 2,000 sqft / 3.0 Cr** house have the "
            "exact same ratio and would score 100% identical under cosine similarity. By min-max scaling Bedrooms, Sq Ft, "
            "and Price onto `[0, 1]` and using **Euclidean distance**, the matcher keeps both size and budget honest."
        )


def _render_sql_explorer_view(listings_df: pd.DataFrame, db_mtime_ns: int) -> None:
    """View 2: Dynamic HAVING filter, active summary, empty areas, and SQL inspector."""
    st.subheader("SQLite Joins & Parameterized `HAVING`")

    area_counts = listings_df.groupby("area_name")["listing_id"].count().tolist()
    min_options = sorted({1, *(int(c) for c in area_counts)})

    min_listings = st.radio(
        "Minimum Listings (`HAVING COUNT(l.listing_id) >= ?`)",
        options=min_options,
        index=0,
        horizontal=True,
        key="min_listings_choice",
    )

    summary_df = load_area_summary_cached(str(DB_PATH), db_mtime_ns, int(min_listings))
    empty_areas_df = load_empty_areas_cached(str(DB_PATH), db_mtime_ns)

    st.markdown("**Active Neighborhoods (`INNER JOIN + GROUP BY + HAVING`):**")
    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
        column_config={
            "avg_price_crore": st.column_config.NumberColumn("Avg Price (Cr)", format="%.2f"),
            "min_price_crore": st.column_config.NumberColumn("Min Price (Cr)", format="%.2f"),
            "max_price_crore": st.column_config.NumberColumn("Max Price (Cr)", format="%.2f"),
            "avg_sqft": st.column_config.NumberColumn("Avg Sq Ft", format="%,.0f"),
            "avg_price_per_sqft": st.column_config.NumberColumn("Avg PKR / Sq Ft", format="%,.0f"),
        },
    )

    st.markdown("**Neighborhoods With Zero Listings (`LEFT JOIN ... WHERE l.listing_id IS NULL`):**")
    if empty_areas_df.empty:
        st.success("Every neighborhood in `areas` currently has at least one listing.")
    else:
        empty_names = ", ".join(empty_areas_df["area_name"].tolist())
        st.warning(f"Catalog coverage gap detected: **{empty_names}** currently has **0** active listings.")
        st.dataframe(empty_areas_df, width="stretch", hide_index=True)

    with st.expander("Read-Only SQL Query Inspector (Parameterized — No f-strings)"):
        st.caption("All queries execute via `sqlite3` with `?` placeholders and `contextlib.closing()`.")
        st.markdown("**1. Active Neighborhood Summary (`params=(min_listings,)`)**")
        st.code(SQL_AREA_SUMMARY, language="sql")
        st.markdown("**2. Zero-Listing Neighborhoods (`LEFT JOIN`)**")
        st.code(SQL_EMPTY_AREAS, language="sql")
        st.markdown("**3. Full Clean Catalog (`INNER JOIN`)**")
        st.code(SQL_ALL_LISTINGS, language="sql")


def _render_eda_charts_view(
    listings_with_metrics: pd.DataFrame,
    empty_areas_df: pd.DataFrame,
    audit: dict,
) -> None:
    """View 3: 3 required honest charts + bonus PKR/SqFt chart + dynamic findings."""
    st.subheader("Karachi Housing Market Charts")
    sns.set_theme(style="whitegrid")

    col_left, col_right = st.columns(2)

    # Chart 1: Median Price by Neighborhood (y-axis starts at 0, value labels on bars)
    with col_left:
        st.markdown("#### 1. Median Price by Neighborhood")
        median_by_area = (
            listings_with_metrics.groupby("area_name", as_index=False)["price_crore"]
            .median()
            .sort_values("price_crore", ascending=False)
            .reset_index(drop=True)
        )
        fig1, ax1 = plt.subplots(figsize=(6.8, 4.4))
        sns.barplot(
            data=median_by_area,
            x="area_name",
            y="price_crore",
            hue="area_name",
            legend=False,
            palette="viridis",
            ax=ax1,
        )
        y_max1 = float(median_by_area["price_crore"].max()) if not median_by_area.empty else 1.0
        ax1.set_ylim(0, y_max1 * 1.22)
        for bar in ax1.patches:
            height = float(bar.get_height())
            if np.isfinite(height) and height > 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + y_max1 * 0.025,
                    f"{height:.2f} Cr",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax1.set_xlabel("Neighborhood")
        ax1.set_ylabel("Median Price (PKR Crore)")
        ax1.set_title("Median Home Price by Neighborhood")
        ax1.tick_params(axis="x", rotation=18)
        sns.despine(ax=ax1)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)
        st.info(
            "**How to read:** Each bar shows the typical (median) asking price in PKR Crore for that neighborhood. "
            "The y-axis starts at **0** so bar heights are honest and directly comparable."
        )

    # Chart 2: Median Price by Bedrooms (y-axis starts at 0, value labels + n=)
    with col_right:
        st.markdown("#### 2. Median Price by Bedrooms")
        median_by_bed = (
            listings_with_metrics.groupby("bedrooms", as_index=False)
            .agg(median_price=("price_crore", "median"), count=("listing_id", "count"))
            .sort_values("bedrooms", ascending=True)
            .reset_index(drop=True)
        )
        median_by_bed["bed_label"] = median_by_bed["bedrooms"].astype(int).astype(str) + " Bed"
        fig2, ax2 = plt.subplots(figsize=(6.8, 4.4))
        sns.barplot(
            data=median_by_bed,
            x="bed_label",
            y="median_price",
            hue="bed_label",
            legend=False,
            palette="mako",
            ax=ax2,
        )
        y_max2 = float(median_by_bed["median_price"].max()) if not median_by_bed.empty else 1.0
        ax2.set_ylim(0, y_max2 * 1.24)
        for bar, (_, row) in zip(ax2.patches, median_by_bed.iterrows()):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + y_max2 * 0.025,
                f"{row['median_price']:.2f} Cr\n(n={int(row['count'])})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax2.set_xlabel("Bedrooms")
        ax2.set_ylabel("Median Price (PKR Crore)")
        ax2.set_title("Median Home Price by Bedroom Count")
        sns.despine(ax=ax2)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)
        st.info(
            "**How to read:** Taller bars mean higher typical prices as bedroom count rises. "
            "`n=` shows how many listings each bar represents, and the y-axis starts at **0**."
        )

    # Chart 3: Scatter Plot — Sq Ft vs Price (PKR Crore), legend titled "Neighborhood"
    st.markdown("#### 3. Area (Sq Ft) vs Price (PKR Crore)")
    fig3, ax3 = plt.subplots(figsize=(10.5, 4.6))
    sns.scatterplot(
        data=listings_with_metrics,
        x="sqft",
        y="price_crore",
        hue="area_name",
        s=120,
        alpha=0.9,
        ax=ax3,
    )
    ax3.set_xlabel("Area (Sq Ft)")
    ax3.set_ylabel("Price (PKR Crore)")
    ax3.set_title("Home Size vs Price Across Karachi Neighborhoods")
    ax3.legend(title="Neighborhood", loc="upper left", frameon=True)
    sns.despine(ax=ax3)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)
    st.info(
        "**How to read:** Every dot represents **1 clean home**. Dots further **right** are larger (more Sq Ft); "
        "dots higher **up** are pricier. Compare dots at similar Sq Ft to see the neighborhood location premium."
    )

    # Bonus Chart 4 (Stretch): Median Price per Sq Ft by Neighborhood (y-axis starts at 0)
    st.markdown("#### 4. Bonus — Median Price per Sq Ft (PKR / Sq Ft) by Neighborhood")
    median_ppsf = (
        listings_with_metrics.groupby("area_name", as_index=False)["price_per_sqft"]
        .median()
        .dropna(subset=["price_per_sqft"])
        .sort_values("price_per_sqft", ascending=False)
        .reset_index(drop=True)
    )
    fig4, ax4 = plt.subplots(figsize=(10.5, 4.0))
    sns.barplot(
        data=median_ppsf,
        x="area_name",
        y="price_per_sqft",
        hue="area_name",
        legend=False,
        palette="crest",
        ax=ax4,
    )
    y_max4 = float(median_ppsf["price_per_sqft"].max()) if not median_ppsf.empty else 1.0
    ax4.set_ylim(0, y_max4 * 1.2)
    for bar in ax4.patches:
        height = float(bar.get_height())
        if np.isfinite(height) and height > 0:
            ax4.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + y_max4 * 0.025,
                f"{height:,.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax4.set_xlabel("Neighborhood")
    ax4.set_ylabel("Median Price / Sq Ft (PKR)")
    ax4.set_title("Median Unit Price (PKR per Sq Ft) by Neighborhood")
    sns.despine(ax=ax4)
    fig4.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)
    st.info(
        "**How to read:** This normalizes price by home size (`price_crore * 10,000,000 / sqft`). "
        "It reveals which neighborhoods charge more **per square foot**, even when total home prices look similar."
    )

    st.divider()
    st.markdown("#### Key Market Findings (Computed Live From Data)")
    findings = _compute_dynamic_findings(listings_with_metrics, empty_areas_df, audit)
    for finding in findings:
        st.success(finding)


def _render_etl_audit_view(
    areas_raw_df: pd.DataFrame,
    listings_raw_df: pd.DataFrame,
    listings_with_metrics: pd.DataFrame,
    report: dict,
    audit: dict,
) -> None:
    """View 4: Idempotent ETL re-run, funnel, removed/kept rows, and outlier proof."""
    st.subheader("Raw vs Clean ETL Audit")

    btn_col, download_col = st.columns([1, 1])
    with btn_col:
        if st.button("Re-Run Repeatable ETL Pipeline", type="primary", width="stretch", key="rerun_etl_btn"):
            _, fresh_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
            clear_db_caches()
            st.session_state["housing_report"] = fresh_report
            st.success("ETL re-ran cleanly, cache cleared, and row counts remain identical.")
            st.rerun()
    with download_col:
        st.download_button(
            label="Download Clean Listings CSV",
            data=df_to_safe_csv_bytes(listings_with_metrics),
            file_name="karachi_housing_clean.csv",
            mime="text/csv",
            width="stretch",
            key="download_clean_audit_csv",
        )

    st.markdown("#### Data Quality Funnel")
    after_dedup = report["raw_listings"] - report["duplicates_removed"]
    after_map = after_dedup - report["unmapped_areas_dropped"]
    after_valid_price = after_map - report["negative_prices_dropped"]
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("1. Raw Rows", report["raw_listings"])
    f2.metric("2. After Dedupe", after_dedup, f"-{report['duplicates_removed']}", delta_color="inverse")
    f3.metric("3. After Area Map", after_map, f"-{report['unmapped_areas_dropped']}", delta_color="inverse")
    f4.metric("4. Valid Prices", after_valid_price, f"-{report['negative_prices_dropped']}", delta_color="inverse")
    f5.metric("5. Clean (After IQR)", report["clean_listings"], f"-{report['outlier_prices_dropped']}", delta_color="inverse")

    stats = audit["price_stats"]
    st.markdown("#### Why Outliers Break Analytics")
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Mean Before Outlier Removal", f"{stats['mean_before_outlier_crore']:.2f} Cr")
    o2.metric("Mean After Outlier Removal", f"{stats['mean_after_outlier_crore']:.2f} Cr")
    o3.metric("Median Before / After", f"{stats['median_before_outlier_crore']:.2f} / {stats['median_after_outlier_crore']:.2f} Cr")
    o4.metric("IQR Upper Bound", f"{stats['iqr_upper_bound_crore']:.2f} Cr")

    removed_df = _build_removed_rows_table(audit)
    tab_removed, tab_kept, tab_raw, tab_clean, tab_json = st.tabs(
        [
            f"Removed Rows ({len(removed_df)})",
            f"Kept Blank year_built ({len(audit['missing_year_built'])})",
            f"Raw Data ({len(listings_raw_df)})",
            f"Clean Data ({len(listings_with_metrics)})",
            "quality_report.json",
        ]
    )
    with tab_removed:
        if removed_df.empty:
            st.info("No rows were removed during ETL.")
        else:
            st.dataframe(removed_df, width="stretch", hide_index=True)
    with tab_kept:
        st.caption("No blind `dropna()` was called — optional blank `year_built` rows are preserved.")
        st.dataframe(audit["missing_year_built"], width="stretch", hide_index=True)
    with tab_raw:
        st.dataframe(listings_raw_df, width="stretch", hide_index=True)
    with tab_clean:
        st.dataframe(listings_with_metrics, width="stretch", hide_index=True)
    with tab_json:
        st.json(report)


def main() -> None:
    st.set_page_config(page_title="Karachi Housing Finder", layout="wide")

    areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
    listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

    report = ensure_database_ready(areas_raw_df, listings_raw_df)
    db_mtime_ns = DB_PATH.stat().st_mtime_ns

    listings_df = load_listings_cached(str(DB_PATH), db_mtime_ns)
    listings_with_metrics = add_price_per_sqft(listings_df)
    empty_areas_df = load_empty_areas_cached(str(DB_PATH), db_mtime_ns)
    audit = build_audit_details(listings_raw_df, listings_df, areas_raw_df)

    with st.sidebar:
        st.header("Karachi Housing Finder")
        st.caption("Week 2 Portfolio Project · ETL + SQLite + Matcher + Honest EDA")
        st.divider()
        active_view = st.radio(
            "Navigate View",
            options=VIEW_OPTIONS,
            index=0,
            key="takehome_housing_view",
        )
        st.divider()
        st.caption(f"Database: `{DB_PATH.name}`")
        st.caption(f"Clean Homes: **{len(listings_df)}** · Empty Areas: **{len(empty_areas_df)}**")
        st.download_button(
            label="Export Clean Catalog CSV",
            data=df_to_safe_csv_bytes(listings_with_metrics),
            file_name="karachi_housing_clean.csv",
            mime="text/csv",
            width="stretch",
            key="sidebar_export_csv",
        )

    st.title("Karachi Housing Finder")
    st.caption(
        "Repeatable ETL pipeline, parameterized SQLite joins, Euclidean closest-home matcher, "
        "and honest neighborhood & pricing analytics for Karachi residential listings."
    )

    median_price = float(listings_with_metrics["price_crore"].median()) if not listings_with_metrics.empty else 0.0
    median_ppsf = float(listings_with_metrics["price_per_sqft"].median()) if listings_with_metrics["price_per_sqft"].notna().any() else 0.0
    total_dropped_prices = int(report["negative_prices_dropped"] + report["outlier_prices_dropped"])

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Raw Listings", report["raw_listings"])
    k2.metric("Duplicates Removed", report["duplicates_removed"])
    k3.metric("Bad / Outlier Dropped", total_dropped_prices)
    k4.metric("Clean Homes", report["clean_listings"])
    k5.metric("Median Price", f"{median_price:.2f} Cr")
    k6.metric("Median PKR / Sq Ft", f"{median_ppsf:,.0f}")

    st.divider()

    if active_view == VIEW_OPTIONS[0]:
        _render_matcher_view(listings_with_metrics)
    elif active_view == VIEW_OPTIONS[1]:
        _render_sql_explorer_view(listings_df, db_mtime_ns)
    elif active_view == VIEW_OPTIONS[2]:
        _render_eda_charts_view(listings_with_metrics, empty_areas_df, audit)
    else:
        _render_etl_audit_view(areas_raw_df, listings_raw_df, listings_with_metrics, report, audit)


if __name__ == "__main__":
    main()
