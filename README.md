# Karachi Housing Finder

An end-to-end residential property analytics application for Karachi built with **Python**, **Pandas**, **NumPy**, **SQLite**, **Matplotlib/Seaborn**, and **Streamlit**.

> **Bootcamp Context:** Built as **Assignment No. 2 (Week 2 — Data Analysis & Engineering)** for the **PSEB / NED University AI Engineering Bootcamp**. All bootcamp metadata is kept here in the README rather than inside the end-user app interface.

---

## Problem Statement

A Karachi property portal receives messy raw housing listings (`data/raw/listings_raw.csv`) containing:
- Inconsistent neighborhood spellings (`" dha phase 6 "`, `"DHA-6"`, `" clifton "`, `"CLIFTON"`, `" pechs "`, `" gulshan "`, `" north nazimabad "`)
- A duplicate listing (`H101`)
- Broken prices (`-2.5` Cr negative price and a `999.0` Cr typo outlier)
- Blank optional `year_built` fields (4 rows that must **not** be dropped)

Homebuyers need a reliable web app where they can pick their preferred **Bedrooms, Sq Ft, and Budget (PKR Crore)**, view the closest matching homes, compare honest neighborhood and bedroom price charts, inspect neighborhoods that currently have zero listings, and audit every cleaning decision.

---

## Architecture

```mermaid
flowchart LR
    A["data/raw/<br/>areas.csv (6 rows)<br/>listings_raw.csv (23 rows)"] --> B["Repeatable ETL Pipeline<br/>housing_service.run_housing_etl()"]
    B --> C["data/cleaned/karachi_housing.db<br/>SQLite (areas + listings)<br/>(gitignored, auto-rebuilt)"]
    B --> D["data/cleaned/quality_report.json<br/>(tracked audit artifact)"]
    C --> E["Parameterized SQLite Queries<br/>INNER JOIN + HAVING<br/>LEFT JOIN IS NULL"]
    E --> F["Closest Home Matcher<br/>Min-Max Scaling +<br/>Euclidean Distance"]
    E --> G["Streamlit App (app.py)<br/>Dark Executive Theme<br/>4 Interactive Views"]
    F --> G
    D --> G
```

> **Fresh-Clone Auto-ETL:** Because `*.db` files are ignored in Git, `app.py` automatically runs the idempotent ETL pipeline on startup whenever `data/cleaned/karachi_housing.db` is missing. A fresh clone launches cleanly with zero manual setup beyond installing dependencies.

---

## Key Features

- **1. Find Similar Homes (Matcher):**
  - Dynamic Bedrooms, Sq Ft, Budget, and Area filter controls derived directly from cleaned data (defaults snapped to data medians: `3` Bed, `1,800` Sq Ft, `3.8` Cr).
  - Guarded `Top N` control (handles `0` and `1` row filtered selections safely without slider errors).
  - Top 3 match highlight cards plus full comparison table with **`Budget Diff (Cr)`** (`+` over budget, `-` under budget) and **`Price / Sq Ft (PKR)`** (`price_crore * 10_000_000 / sqft`).
  - Safe CSV download with string-only spreadsheet formula neutralization.
- **2. Neighborhood Explorer:**
  - Dynamic `Minimum Listings` filter powering a parameterized `INNER JOIN + GROUP BY + HAVING COUNT(l.listing_id) >= ?` summary.
  - Zero-listing coverage gap detection via `LEFT JOIN ... WHERE l.listing_id IS NULL`.
  - Expandable read-only **SQL Query Inspector** displaying the exact SQL statements executed.
- **3. Market Charts (Honest Visualizations):**
  - **Bar Chart 1:** Median Price by Neighborhood (y-axis starts at `0`, value labels).
  - **Bar Chart 2:** Median Price by Bedrooms (y-axis starts at `0`, value labels + `n=` sample counts).
  - **Scatter Plot 3:** Area (Sq Ft) vs Price (PKR Crore), colored by neighborhood, legend titled **`"Neighborhood"`**.
  - **Bar Chart 4:** Median Price per Sq Ft (PKR / Sq Ft) by Neighborhood (y-axis starts at `0`, value labels).
  - Plain-English **"How to read"** explanation below every chart plus live-computed **Key Market Findings**.
- **4. Raw vs Clean ETL Audit:**
  - **"Re-Run Data Cleaning"** button that re-executes the repeatable ETL, clears `mtime`-keyed caches, and refreshes all metrics.
  - 5-stage Data Quality Funnel (`23 -> 22 -> 21 -> 20`), outlier mean/median distortion proof, tabbed views of Removed Rows, Kept Blank `year_built`, Raw Data, Clean Data, and `quality_report.json`.

---

## Data Dictionary & Cleaning Funnel

### Raw Source Files (`data/raw/` — Untouched)

| File | Rows | Columns | Purpose |
|---|---:|---|---|
| `areas.csv` | 6 | `area_id`, `area_name`, `zone` | Master neighborhood lookup (`A01`–`A06`, including `A06 Bahria Town` with 0 listings) |
| `listings_raw.csv` | 23 | `listing_id`, `title`, `area_raw`, `bedrooms`, `baths`, `sqft`, `price_crore`, `year_built` | Raw listings with messy spellings, duplicate `H101`, `-2.5` Cr, `999.0` Cr, and 4 blank `year_built` cells |

### Step-by-Step Cleaning Funnel (`23 -> 22 -> 21 -> 20`)

| Stage | Count | Action & Rule | Affected Records |
|---|---:|---|---|
| Raw Listings | **23** | Untouched CSV input (`areas.csv` + `listings_raw.csv`) | All rows |
| After Deduplication | **22** | Remove duplicate `listing_id` (`keep="first"`) | Dropped `H101` (duplicate, `1` row) |
| After Area Mapping | **22** | Strip/lowercase `area_raw` and map via `AREA_MAP`, attach `area_id` | `0` unmapped rows dropped |
| After Price Validity Check | **21** | Drop missing or non-positive prices (`price_crore <= 0`) | Dropped `H121` (`-2.5` Cr, `1` row) |
| After IQR Outlier Filter | **20** | Compute `Q1 = 2.4`, `Q3 = 5.9`, `Upper = Q3 + 1.5 * IQR = 11.15` Cr strictly **after** dedup and non-positive removal; drop `price_crore > 11.15` | Dropped `H122` (`999.0` Cr, `1` row); luxury homes `H103` (`9.5` Cr) and `H107` (`8.5` Cr) preserved |
| Blank Optional Fields | **4 kept** | Do **not** call blind `dropna()` — keep optional blank `year_built` rows | Kept `H104`, `H108`, `H112`, `H120` |

### Key Verified Market Findings (From Clean Data)

- **Neighborhood Price Gap:** **DHA Phase 6** leads at a median of **5.50 Cr**, while **Gulshan-e-Iqbal** is lowest at **2.15 Cr** (~**2.6x** spread).
- **Unit Value Shift (`PKR / Sq Ft`):** By price per square foot, **Clifton** ranks highest (**PKR 23,524/sqft** median), ahead of **DHA Phase 6** (**PKR 22,552/sqft** median).
- **Outlier Distortion Proof:** Removing the single `999.0` Cr typo drops the mean price from **51.48 Cr** to **4.11 Cr**, while the median barely moves (**3.90 Cr** $\rightarrow$ **3.75 Cr**).
- **Catalog Coverage Gap:** **1** neighborhood has zero listings yet: **Bahria Town** (`A06`, Malir zone).

---

## Methodology Notes

### Why Euclidean Distance Instead of Cosine Similarity?
Cosine similarity measures only the **angle (ratio)** between two vectors and ignores overall size/scale. A `2-bed / 1,000 sqft / 1.5 Cr` apartment and a `4-bed / 2,000 sqft / 3.0 Cr` house share the exact same ratio and would score 100% identical under cosine similarity. By min-max scaling `[bedrooms, sqft, price_crore]` onto `[0.0, 1.0]` (with zero-span divide-by-zero protection) and computing **Euclidean distance** (`np.linalg.norm`), the matcher treats both size and budget honestly.

### Honest Chart Principles
- All bar charts start their **y-axis at `0`** so relative bar lengths remain visually truthful.
- Every bar displays an exact **value label** (plus `n=` sample counts on the bedroom chart).
- The scatter plot colors points by neighborhood with the legend titled **`"Neighborhood"`**.
- Every chart includes a plain-English **"How to read"** explanation directly beneath it.

---

## Security & Data Integrity Practices

- **Parameterized SQL Only:** Every query in `housing_service.py` uses static SQL constants with `?` placeholders (`params=(...)`) and `contextlib.closing(sqlite3.connect(...))`. Zero f-strings, `.format()`, or `%` formatting in SQL.
- **No Unsafe Code Execution:** Verified zero `eval()`, `exec()`, `pickle`, or `shell=True` calls across the codebase.
- **Safe HTML Rendering:** Custom styling in `app.py` uses static trusted CSS only; the single dynamic badge value (`RANK #N · listing_id`) is escaped with `html.escape()`.
- **String-Only CSV Formula Neutralization:** `sanitize_csv_for_export()` prefixes dangerous leading characters (`=`, `+`, `-`, `@`, `\t`, `\r`) **only on string/object columns**, keeping numeric columns (e.g., `-0.5` budget diffs) completely intact.
- **Native JSON Types:** `quality_report.json` casts all counts and bounds to native Python `int`/`float` with deterministic rounding and zero timestamps (ensuring exact idempotent equality across runs).
- **Raw Data Immutability:** `data/raw/areas.csv` and `data/raw/listings_raw.csv` are never modified and are verified against SHA-256 hashes stored in `tests/raw_hashes_baseline.json`.
- **Cache Hygiene:** `@st.cache_data` loaders are keyed on DB file `st_mtime_ns` and explicitly cleared when data cleaning is re-run.

---

## Git Policy (`data/cleaned/`)

Matching the bootcamp repository convention:
- **Ignored in Git (`*.db`):** `data/cleaned/karachi_housing.db` (plus `-journal`, `-wal`, `-shm`) is regenerated deterministically on app startup or test runs.
- **Tracked in Git:** `data/cleaned/quality_report.json` is committed so reviewers can inspect cleaning counts directly on GitHub.
- Also ignored: `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.env`, `.vscode/`, `.idea/`, `.DS_Store`, `Thumbs.db`.

---

## Setup & Run Commands

### Windows (PowerShell)
> Always quote paths containing spaces. Calling `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` directly avoids global PowerShell `ExecutionPolicy` blocks on `Activate.ps1`.

```powershell
# 1. Create virtual environment
python -m venv ".venv"

# 2. Install dependencies
& ".\.venv\Scripts\python.exe" -m pip install -r "requirements.txt"

# 3. Run all automated tests (3 original + 10 extended & AppTest checks)
& ".\.venv\Scripts\pytest.exe" -v "tests"

# 4. Launch the Streamlit app (auto-builds SQLite DB on fresh clone)
& ".\.venv\Scripts\streamlit.exe" run "app.py"
```

*(Optional activation for the current PowerShell session only: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; . ".\.venv\Scripts\Activate.ps1"`.)*

### macOS / Linux (Bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v tests
streamlit run app.py
```

---

## Automated Verification (`13 / 13` Passing)

- **Original assignment suite (`tests/test_housing.py` — untouched):** **3/3 passed**
  - `test_etl_cleans_and_is_repeatable`
  - `test_sql_joins_and_having`
  - `test_similar_homes_matcher`
- **Extended & headless UI suite (`tests/test_housing_extended.py`):** **10/10 passed**
  - Raw SHA-256 baseline immutability (`tests/raw_hashes_baseline.json`)
  - Input DataFrame immutability & missing-column validation
  - Post-dedup/post-non-positive IQR scope verification (drops only `H122`; preserves `H103` & `H107`)
  - Exact 10-key `quality_report.json` schema, native Python types, and idempotency
  - Unmapped `area_raw` tracking without crashing
  - Missing DB `FileNotFoundError`, `min_listings` validation & SQL injection resistance
  - Matcher edge cases (empty, single-row, constant-column divide-by-zero safety) & exact `price_per_sqft`
  - String-only CSV formula neutralization preserving numeric negative values
  - Headless `streamlit.testing.v1.AppTest` across all 4 views + Re-Run Data Cleaning button
  - `Top N` guard behavior on 0-row and 1-row candidate subsets

---

## Project Structure

```text
House Finder Project/
├── .streamlit/
│   └── config.toml                 # Dark Executive Streamlit theme config
├── data/
│   ├── raw/                        # Untouched source CSVs (verified via SHA-256)
│   │   ├── areas.csv
│   │   └── listings_raw.csv
│   └── cleaned/
│       ├── karachi_housing.db      # Gitignored; auto-generated by ETL
│       └── quality_report.json     # Tracked deterministic ETL audit report
├── tests/
│   ├── raw_hashes_baseline.json    # SHA-256 baseline for data/raw/
│   ├── test_housing.py             # Original 3 assignment tests (untouched)
│   └── test_housing_extended.py    # 10 extended, security & AppTest checks
├── .gitignore
├── app.py                          # Streamlit UI (4 views, dark charts, CSV sanitizer)
├── housing_service.py              # Pure ETL, SQLite queries, Euclidean matcher & helpers
├── README.md
└── requirements.txt
```

---

## Stretch & Extra Enhancements Included

- **`Price / Sq Ft (PKR)`** derived metric integrated across matcher cards, comparison table, SQL area summary, bonus bar chart, and CSV exports.
- **`Budget Diff (Cr)`** signed difference against buyer target budget (`+` over budget, `-` under budget).
- **Extended test suite + headless `AppTest`** covering security, edge cases, and raw-file SHA-256 immutability.
- **Interactive Data Quality Funnel & Outlier Impact Proof** in the ETL Audit view.
- **Safe CSV Export** with string-only spreadsheet formula neutralization.
- **Dark Executive Theme** (`.streamlit/config.toml` + static CSS + harmonized dark Matplotlib/Seaborn charts).
