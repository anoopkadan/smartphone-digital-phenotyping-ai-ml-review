# -*- coding: utf-8 -*-
"""Full 137-study counting audit (no AI/ML-only filtering).

This is the corrected row-level counting script from the original full-audit
stage. All four analysis domains use the complete Excel input dataset.

Corrections:
  * Unique Excel row ID, not abbreviated Study Reference, identifies a study.
  * Repeated values within a study/category count once.
  * The denominators include coded study rows, not unique reference strings.
  * Feature selection codes are included in preprocessing.
  * Holdout is displayed separately, but included in total internal validation.

Run (from project scripts folder):
  python ml_prediction_model_dev_full_counting_audit.py

Or specify the corrected workbook:
  python ml_prediction_model_dev_full_counting_audit.py \
    --input "input/ml_prediction_model_dev.xlsx" --output-dir "output"

Requires: pandas, numpy, matplotlib, openpyxl. No artifact_tool.
"""

from pathlib import Path
import argparse
import re
import unicodedata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# --------------------------------------------------
# Path configuration
# --------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Default to an input/ folder beside the project, but allow an explicit CLI path.
INPUT_FILE = PROJECT_ROOT / "input" / "ml_prediction_model_dev.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_TABLE = OUTPUT_DIR / "model_development_characteristics_summary.xlsx"

OUTPUT_PLOT_PNG = OUTPUT_DIR / "model_development_characteristics_grouped_bar_plot.png"
OUTPUT_PLOT_PDF = OUTPUT_DIR / "model_development_characteristics_grouped_bar_plot.pdf"
OUTPUT_PLOT_SVG = OUTPUT_DIR / "model_development_characteristics_grouped_bar_plot.svg"


# --------------------------------------------------
# Column configuration
# --------------------------------------------------

STUDY_ID_COLUMN = "Study Reference"
PREPROCESSING_COLUMN = "pre_processing"

# This column is intentionally written as "featute_type" because that is the
# column name in the Excel file provided.
FEATURE_TYPE_COLUMN = "featute_type"

DATA_SPLITTING_COLUMN = "data_splitting"
MODEL_VALIDATION_COLUMN = "model_validation"


# --------------------------------------------------
# Analysis options
# --------------------------------------------------

# Percentage denominator options:
#   "valid_domain_studies" = denominator is the number of unique studies with a
#                            non-NA value for that domain.
#   "all_studies" = denominator is all unique studies in the Excel file.
PERCENT_DENOMINATOR_MODE = "valid_domain_studies"

OUTPUT_DPI = 300
SHOW_PERCENT_LABELS = True
SHOW_LEGEND = True

# Set any category to False to remove it from the plot and summary table.
INCLUDE_PREPROCESSING = {
    "Feature scaling/standardization": True,
    "Feature selection": True,
    "Data transformation": True,
    "Data cleaning": True,
    "Data windowing": True,
    "Clustering": True,
    "Missing data imputation": True,
    "Oversampling (SMOTE)": True,
}

INCLUDE_FEATURE_TYPE = {
    "Summary features": True,
    "Longitudinal features": True,
}

INCLUDE_DATA_SPLITTING = {
    "K-Fold": True,
    "K-Fold+Test": True,
    "LOOCV": True,
    "Train-Test/Val": True,
    "Train-Test-Val": True,
}

INCLUDE_MODEL_VALIDATION = {
    "Internal validation (other)": True,
    "Separate holdout validation (internal)": True,
    "External validation": True,
}

PREPROCESSING_ORDER = [
    "Feature scaling/standardization",
    "Feature selection",
    "Data transformation",
    "Data cleaning",
    "Data windowing",
    "Clustering",
    "Missing data imputation",
    "Oversampling (SMOTE)",
]

FEATURE_TYPE_ORDER = [
    "Summary features",
    "Longitudinal features",
]

DATA_SPLITTING_ORDER = [
    "K-Fold",
    "K-Fold+Test",
    "LOOCV",
    "Train-Test/Val",
    "Train-Test-Val",
]

MODEL_VALIDATION_ORDER = [
    "Internal validation (other)",
    "Separate holdout validation (internal)",
    "External validation",
]

DOMAIN_ORDER = [
    "Preprocessing approaches",
    "Feature type",
    "Data splitting",
    "Model validation",
]

# Muted, journal-style colours.
DOMAIN_COLORS = {
    "Preprocessing approaches": "#4E79A7",  # muted blue
    "Feature type": "#59A14F",              # muted green
    "Data splitting": "#F28E2B",            # muted orange
    "Model validation": "#B07AA1",          # muted purple
}


# --------------------------------------------------
# Plot style
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# --------------------------------------------------
# Text helpers
# --------------------------------------------------

def normalise_text(value) -> str:
    """Normalise text for robust matching."""
    if pd.isna(value):
        return ""

    text = str(value).strip()
    text = text.replace("\u00a0", " ")
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("’", "'").replace("‘", "'")

    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))

    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def is_missing_like(value) -> bool:
    """Return True for NA-like or uninformative values."""
    key = normalise_text(value)

    return key in {
        "",
        "na",
        "n a",
        "nan",
        "none",
        "not reported",
        "not mentioned",
        "unclear",
        "not clear",
        "not applicable",
        "not available",
    }


def split_semicolon_cell(value) -> list[str]:
    """Split semicolon-separated multi-response cells."""
    if is_missing_like(value):
        return []

    text = str(value).strip()
    tokens = [token.strip() for token in text.split(";")]
    tokens = [token for token in tokens if not is_missing_like(token)]

    return tokens


def study_has_valid_domain_value(value) -> bool:
    """Whether a study has a coded, non-NA value for a given domain."""
    return len(split_semicolon_cell(value)) > 0


# --------------------------------------------------
# Category mappers
# --------------------------------------------------

def map_preprocessing_token(token: str) -> str | None:
    """Map raw preprocessing text to a standard category."""
    key = normalise_text(token)

    if is_missing_like(key):
        return None

    if "smote" in key or "oversampling" in key or "over sampling" in key:
        return "Oversampling (SMOTE)"

    if "missing" in key or "imputation" in key or "impute" in key:
        return "Missing data imputation"

    if (
        "scaling" in key
        or "standardization" in key
        or "standardisation" in key
        or "normalization" in key
        or "normalisation" in key
    ):
        return "Feature scaling/standardization"

    if "selection" in key or "select features" in key:
        return "Feature selection"

    if "transformation" in key or "transform" in key:
        return "Data transformation"

    if "cleaning" in key or "clean" in key:
        return "Data cleaning"

    if "windowing" in key or "window" in key or "segmentation" in key or "segment" in key:
        return "Data windowing"

    if "clustering" in key or "cluster" in key:
        return "Clustering"

    return None


def map_feature_type_token(token: str) -> list[str]:
    """
    Map raw feature-type text to one or more standard feature categories.

    "Summary and Longitudinal" is counted under both categories.
    """
    key = normalise_text(token)

    if is_missing_like(key):
        return []

    categories = []

    if "summary" in key:
        categories.append("Summary features")

    if "longitudinal" in key or "time series" in key or "temporal" in key:
        categories.append("Longitudinal features")

    deduplicated = []
    for category in categories:
        if category not in deduplicated:
            deduplicated.append(category)

    return deduplicated


def map_data_splitting_token(token: str) -> str | None:
    """Map raw data-splitting text to a standard category."""
    raw = str(token).strip()
    key = normalise_text(raw)

    if is_missing_like(key):
        return None

    # Order matters: check K-Fold+Test before K-Fold.
    if "k fold test" in key or "kfold test" in key:
        return "K-Fold+Test"

    if key in {"k fold", "kfold", "cross validation", "cross validation cv", "cv"}:
        return "K-Fold"

    if "loocv" in key or "leave one out" in key:
        return "LOOCV"

    # Keep these two categories separate, as requested.
    if "train test val" in key or "train test validation" in key:
        if "/" in raw:
            return "Train-Test/Val"
        return "Train-Test-Val"

    if "train test" in key and "val" in key:
        if "/" in raw:
            return "Train-Test/Val"
        return "Train-Test-Val"

    return None


def map_model_validation_token(token: str) -> str | None:
    """Map raw model-validation text to a standard validation category."""
    key = normalise_text(token)

    if is_missing_like(key):
        return None

    # Order matters: external first, because external validation is distinct.
    if "external" in key or "independent cohort" in key or "independent dataset" in key:
        return "External validation"

    if (
        "separate holdout" in key
        or "holdout" in key
        or "held out" in key
        or "heldout" in key
        or "test set" in key
        or "separate test" in key
    ):
        return "Separate holdout validation (internal)"

    if (
        "internal" in key
        or "cross validation" in key
        or "k fold" in key
        or "kfold" in key
        or "loocv" in key
        or "leave one out" in key
        or "train test" in key
        or "validation set" in key
    ):
        return "Internal validation (other)"

    return None


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_data(file_path: Path) -> pd.DataFrame:
    """Load Excel file and validate required columns."""
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path.resolve()}")

    df = pd.read_excel(file_path)

    # Clean accidental spaces in column names.
    df.columns = df.columns.str.strip()

    required_columns = [
        STUDY_ID_COLUMN,
        PREPROCESSING_COLUMN,
        FEATURE_TYPE_COLUMN,
        DATA_SPLITTING_COLUMN,
        MODEL_VALIDATION_COLUMN,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns after cleaning: {list(df.columns)}\n"
            f"Add a column named '{MODEL_VALIDATION_COLUMN}' with values such as "
            "'internal validation', 'separate holdout validation', or "
            "'external validation'."
        )

    df = df.copy()
    df[STUDY_ID_COLUMN] = df[STUDY_ID_COLUMN].fillna("missing_study_id")
    # References such as "G et al. (2025)" are NOT unique study identifiers.
    # Assign an immutable row identifier so distinct studies are not merged.
    df["__study_row_id"] = np.arange(1, len(df) + 1)
    df["Excel source row"] = df["__study_row_id"] + 1

    return df


# --------------------------------------------------
# Counting functions
# --------------------------------------------------

def get_denominator(df: pd.DataFrame, domain_column: str) -> int:
    """Get denominator for percentages."""
    if PERCENT_DENOMINATOR_MODE == "all_studies":
        return int(df["__study_row_id"].nunique())

    if PERCENT_DENOMINATOR_MODE == "valid_domain_studies":
        valid_df = df[df[domain_column].apply(study_has_valid_domain_value)]
        return int(valid_df["__study_row_id"].nunique())

    raise ValueError(
        "PERCENT_DENOMINATOR_MODE must be either 'valid_domain_studies' "
        "or 'all_studies'."
    )


def create_domain_long_table(
    df: pd.DataFrame,
    domain_name: str,
    source_column: str,
    mapper_function,
    allowed_categories: dict[str, bool],
) -> pd.DataFrame:
    """Create long-format table for one analysis domain."""
    records = []

    for _, row in df.iterrows():
        study_id = row[STUDY_ID_COLUMN]
        study_row_id = row["__study_row_id"]
        tokens = split_semicolon_cell(row[source_column])

        for token in tokens:
            mapped = mapper_function(token)

            if mapped is None:
                continue

            if isinstance(mapped, str):
                mapped_categories = [mapped]
            else:
                mapped_categories = list(mapped)

            for category in mapped_categories:
                if not allowed_categories.get(category, False):
                    continue

                records.append({
                    "Study Reference": study_id,
                    "__study_row_id": study_row_id,
                    "Excel source row": study_row_id + 1,
                    "Domain": domain_name,
                    "Raw value": token,
                    "Category": category,
                })

    long_table = pd.DataFrame(records)

    if long_table.empty:
        return pd.DataFrame(
            columns=["Study Reference", "__study_row_id", "Excel source row", "Domain", "Raw value", "Category"]
        )

    long_table = long_table.drop_duplicates(
        subset=["__study_row_id", "Domain", "Category"]
    )

    return long_table


def create_summary_table(
    long_table: pd.DataFrame,
    domain_name: str,
    ordered_categories: list[str],
    include_categories: dict[str, bool],
    denominator: int,
) -> pd.DataFrame:
    """Create count and percentage summary for one domain."""
    selected_categories = [
        category for category in ordered_categories
        if include_categories.get(category, False)
    ]

    base = pd.DataFrame({
        "Domain": domain_name,
        "Category": selected_categories,
    })

    if long_table.empty:
        base["Number of studies"] = 0
    else:
        counts = (
            long_table
            .groupby(["Domain", "Category"], as_index=False)
            .agg(**{"Number of studies": ("__study_row_id", "nunique")})
        )

        base = (
            base
            .merge(counts, on=["Domain", "Category"], how="left")
            .fillna({"Number of studies": 0})
        )

    base["Number of studies"] = base["Number of studies"].astype(int)

    if denominator == 0:
        base["Percentage"] = 0.0
    else:
        base["Percentage"] = (
            base["Number of studies"] / denominator * 100
        ).round(1)

    base["Percentage denominator"] = denominator

    return base


def create_all_summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create combined long and summary tables for all four domains."""
    preprocessing_long = create_domain_long_table(
        df=df,
        domain_name="Preprocessing approaches",
        source_column=PREPROCESSING_COLUMN,
        mapper_function=map_preprocessing_token,
        allowed_categories=INCLUDE_PREPROCESSING,
    )

    feature_long = create_domain_long_table(
        df=df,
        domain_name="Feature type",
        source_column=FEATURE_TYPE_COLUMN,
        mapper_function=map_feature_type_token,
        allowed_categories=INCLUDE_FEATURE_TYPE,
    )

    splitting_long = create_domain_long_table(
        df=df,
        domain_name="Data splitting",
        source_column=DATA_SPLITTING_COLUMN,
        mapper_function=map_data_splitting_token,
        allowed_categories=INCLUDE_DATA_SPLITTING,
    )

    validation_long = create_domain_long_table(
        df=df,
        domain_name="Model validation",
        source_column=MODEL_VALIDATION_COLUMN,
        mapper_function=map_model_validation_token,
        allowed_categories=INCLUDE_MODEL_VALIDATION,
    )

    long_table = pd.concat(
        [preprocessing_long, feature_long, splitting_long, validation_long],
        ignore_index=True,
    )

    preprocessing_summary = create_summary_table(
        long_table=preprocessing_long,
        domain_name="Preprocessing approaches",
        ordered_categories=PREPROCESSING_ORDER,
        include_categories=INCLUDE_PREPROCESSING,
        denominator=get_denominator(df, PREPROCESSING_COLUMN),
    )

    feature_summary = create_summary_table(
        long_table=feature_long,
        domain_name="Feature type",
        ordered_categories=FEATURE_TYPE_ORDER,
        include_categories=INCLUDE_FEATURE_TYPE,
        denominator=get_denominator(df, FEATURE_TYPE_COLUMN),
    )

    splitting_summary = create_summary_table(
        long_table=splitting_long,
        domain_name="Data splitting",
        ordered_categories=DATA_SPLITTING_ORDER,
        include_categories=INCLUDE_DATA_SPLITTING,
        denominator=get_denominator(df, DATA_SPLITTING_COLUMN),
    )

    validation_summary = create_summary_table(
        long_table=validation_long,
        domain_name="Model validation",
        ordered_categories=MODEL_VALIDATION_ORDER,
        include_categories=INCLUDE_MODEL_VALIDATION,
        denominator=get_denominator(df, MODEL_VALIDATION_COLUMN),
    )

    summary_table = pd.concat(
        [preprocessing_summary, feature_summary, splitting_summary, validation_summary],
        ignore_index=True,
    )

    return summary_table, long_table


# --------------------------------------------------
# Independent coding and denominator checks
# --------------------------------------------------

def get_domain_settings():
    return [
        ("Preprocessing approaches", PREPROCESSING_COLUMN, map_preprocessing_token, INCLUDE_PREPROCESSING),
        ("Feature type", FEATURE_TYPE_COLUMN, map_feature_type_token, INCLUDE_FEATURE_TYPE),
        ("Data splitting", DATA_SPLITTING_COLUMN, map_data_splitting_token, INCLUDE_DATA_SPLITTING),
        ("Model validation", MODEL_VALIDATION_COLUMN, map_model_validation_token, INCLUDE_MODEL_VALIDATION),
    ]


def audit_input_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Hard-fail on unrecognised non-missing values; preserve audit trail."""
    coverage_records = []
    unmapped = []
    print("\nSOURCE-DATA COVERAGE AUDIT")
    for domain, column, mapper, includes in get_domain_settings():
        coded = 0
        mapped = 0
        for _, row in df.iterrows():
            tokens = split_semicolon_cell(row[column])
            if not tokens:
                continue
            coded += 1
            good = False
            for token in tokens:
                cats = mapper(token)
                if cats is None or cats == []:
                    unmapped.append((row["Excel source row"], row[STUDY_ID_COLUMN], domain, token))
                else:
                    good = True
            if good:
                mapped += 1
        coverage_records.append({
            "Domain": domain,
            "Input study rows": len(df),
            "Rows with non-missing source code": coded,
            "Rows with no code": len(df) - coded,
            "Rows with at least one mapped category": mapped,
        })
        print(f"  {domain}: {coded} coded rows; {len(df)-coded} missing; {mapped} mapped")
    if unmapped:
        examples = "\n".join(f"  Excel row {r}, {st}, {domain}: {raw!r}" for r,st,domain,raw in unmapped[:25])
        raise ValueError(f"Unmapped category values (must update mapping before plotting):\n{examples}")
    return pd.DataFrame(coverage_records)


def counting_comparison(df: pd.DataFrame, long_table: pd.DataFrame,
                        summary_table: pd.DataFrame) -> pd.DataFrame:
    """Compare erroneous reference-label counts with corrected unique-row counts."""
    records=[]
    for domain, column, _mapper, _include in get_domain_settings():
        valid = df[df[column].apply(study_has_valid_domain_value)]
        legacy_denominator = int(valid[STUDY_ID_COLUMN].nunique())
        corrected_denominator = int(valid["__study_row_id"].nunique())
        records.append({
            "Domain": domain, "Category": "[PERCENTAGE DENOMINATOR]",
            "Old reference-based count": legacy_denominator,
            "Correct row-based count": corrected_denominator,
            "Correction": corrected_denominator-legacy_denominator,
            "Correct percentage": 100.0 if corrected_denominator else 0.0,
        })
        for _, row in summary_table[summary_table["Domain"]==domain].iterrows():
            cat=row["Category"]
            this=long_table[(long_table["Domain"]==domain)&(long_table["Category"]==cat)]
            old=int(this[STUDY_ID_COLUMN].nunique())
            new=int(row["Number of studies"])
            records.append({
                "Domain": domain, "Category": cat,
                "Old reference-based count": old,
                "Correct row-based count": new,
                "Correction": new-old,
                "Correct percentage": float(row["Percentage"]),
            })
    return pd.DataFrame(records)


# --------------------------------------------------
# Plotting
# --------------------------------------------------

def build_plot_table(summary_table: pd.DataFrame) -> pd.DataFrame:
    """Create a hierarchical plot table with domain headers and category rows."""
    plot_rows = []

    for domain in DOMAIN_ORDER:
        domain_df = summary_table[summary_table["Domain"] == domain].copy()

        if domain_df.empty:
            continue

        plot_rows.append({
            "Label": domain,
            "Domain": domain,
            "Category": None,
            "Number of studies": np.nan,
            "Percentage": np.nan,
            "Is header": True,
        })

        for _, row in domain_df.iterrows():
            plot_rows.append({
                "Label": "   " + row["Category"],
                "Domain": domain,
                "Category": row["Category"],
                "Number of studies": row["Number of studies"],
                "Percentage": row["Percentage"],
                "Is header": False,
            })

    plot_table = pd.DataFrame(plot_rows)

    # Reverse so the first domain appears at the top in a horizontal bar plot.
    plot_table = plot_table.iloc[::-1].reset_index(drop=True)

    return plot_table


def plot_grouped_horizontal_bar(
    summary_table: pd.DataFrame,
    output_png: Path,
    output_pdf: Path,
    output_svg: Path,
    population_label: str = "",
) -> None:
    """Create grouped horizontal bar chart."""
    plot_table = build_plot_table(summary_table)

    bar_positions = []
    bar_values = []
    bar_colors = []

    for i, row in plot_table.iterrows():
        if not row["Is header"]:
            bar_positions.append(i)
            bar_values.append(float(row["Number of studies"]))
            bar_colors.append(DOMAIN_COLORS.get(row["Domain"], "#808080"))

    fig_height = max(8.2, 0.44 * len(plot_table) + 1.8)
    fig, ax = plt.subplots(figsize=(11.8, fig_height))

    bars = ax.barh(
        bar_positions,
        bar_values,
        height=0.72,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_yticks(range(len(plot_table)))
    ax.set_yticklabels(plot_table["Label"])

    # Bold domain headers.
    for tick_label, is_header in zip(ax.get_yticklabels(), plot_table["Is header"]):
        if is_header and tick_label.get_text().strip():
            tick_label.set_fontweight("bold")

    ax.set_xlabel("Number of studies")
    ax.set_ylabel("")
    ax.set_title(
        "Preprocessing, feature-type, data-splitting, and model-validation approaches"
    )

    ax.grid(
        True,
        which="major",
        axis="x",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35,
    )
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_count = max(bar_values) if bar_values else 1
    ax.set_xlim(0, max_count * 1.34)

    if SHOW_PERCENT_LABELS:
        for bar, row_index in zip(bars, bar_positions):
            row = plot_table.loc[row_index]
            count = int(row["Number of studies"])
            percentage = float(row["Percentage"])

            ax.text(
                count + max_count * 0.02,
                row_index,
                f"{count} ({percentage:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.5,
            )

    if SHOW_LEGEND:
        legend_handles = [
            Patch(facecolor=DOMAIN_COLORS[domain], edgecolor="black", label=domain)
            for domain in DOMAIN_ORDER
            if domain in DOMAIN_COLORS
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            frameon=True,
            title="Domain",
        )

    if PERCENT_DENOMINATOR_MODE == "valid_domain_studies":
        note = (
            "Percentages use the number of studies with non-NA coded data within "
            "each methodological domain as the denominator."
        )
    else:
        note = (
            "Percentages use all unique studies in the input file as the denominator."
        )

    val = summary_table[summary_table["Domain"] == "Model validation"]
    val_counts = dict(zip(val["Category"], val["Number of studies"]))
    internal_all = int(val_counts.get("Internal validation (other)", 0) +
                       val_counts.get("Separate holdout validation (internal)", 0))
    val_den = int(val["Percentage denominator"].iloc[0]) if not val.empty else 0
    internal_desc = (f"Holdout testing is a subtype of internal validation; combined internal "
                     f"n={internal_all}/{val_den} ({100*internal_all/val_den:.1f}%). "
                     if val_den else "")
    fig.text(
        0.01, 0.012,
        (population_label + ". " if population_label else "") +
        "Categories can be non-mutually exclusive. " + note + "\n" + internal_desc,
        ha="left", va="bottom", fontsize=8,
    )

    fig.tight_layout(rect=[0, 0.085, 1, 1])

    fig.savefig(output_png, dpi=OUTPUT_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(output_svg, bbox_inches="tight", facecolor="white")

    plt.close(fig)

    print(f"Plot saved to: {output_png.resolve()}")


# --------------------------------------------------
# Save workbook
# --------------------------------------------------

def save_summary_workbook(
    summary_table: pd.DataFrame,
    long_table: pd.DataFrame,
    df: pd.DataFrame,
    output_path: Path,
    coverage: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    """Save counts, historical comparison, mapping and source coverage."""
    cleaned_source = df[
        [
            "Excel source row",
            STUDY_ID_COLUMN,
            PREPROCESSING_COLUMN,
            FEATURE_TYPE_COLUMN,
            DATA_SPLITTING_COLUMN,
            MODEL_VALIDATION_COLUMN,
        ]
    ].copy()

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_table.to_excel(
            writer,
            sheet_name="Summary",
            index=False,
        )

        long_table.to_excel(
            writer,
            sheet_name="Long format mapping",
            index=False,
        )

        comparison.to_excel(writer, sheet_name="Counting audit", index=False)
        coverage.to_excel(writer, sheet_name="Domain coverage", index=False)


        cleaned_source.to_excel(
            writer,
            sheet_name="Cleaned source columns",
            index=False,
        )

    print(f"Summary workbook saved to: {output_path.resolve()}")


# --------------------------------------------------
# Main workflow
# --------------------------------------------------

def validation_audit(df: pd.DataFrame, summary_table: pd.DataFrame, output_dir: Path) -> None:
    """Report mutually exclusive subcategories and inclusive internal total.

    Holdout is a subset of internal validation. The plot keeps the finer-grained
    bars without double-counting the aggregate internal total as a fourth bar.
    """
    validation = summary_table[summary_table["Domain"] == "Model validation"]
    counts = dict(zip(validation["Category"], validation["Number of studies"]))
    other = int(counts.get("Internal validation (other)", 0))
    holdout = int(counts.get("Separate holdout validation (internal)", 0))
    external = int(counts.get("External validation", 0))
    total_internal = other + holdout
    n_valid = get_denominator(df, MODEL_VALIDATION_COLUMN)
    n_coded = other + holdout + external
    print("\nVALIDATION AUDIT")
    print(f"Input rows: {len(df)}; coded validation records: {n_valid}")
    print(f"Other internal: {other}; separate holdout (internal): {holdout}; external: {external}")
    print(f"TOTAL INTERNAL (including holdout): {total_internal}/{n_valid} ({100 * total_internal / n_valid:.1f}%)" if n_valid else "No validation data")
    print(f"External: {external}/{n_valid} ({100 * external / n_valid:.1f}%)" if n_valid else "")
    if n_coded != n_valid:
        raise ValueError(f"Unmatched or overlapping validation records: {n_coded} != {n_valid}. Review the source labels.")
    if df[STUDY_ID_COLUMN].duplicated().any():
        print("NOTE: abbreviated study references repeat; distinct Excel rows are counted separately.")
    audit = pd.DataFrame([
        {"Validation group": "Internal validation (other)", "Number of studies": other},
        {"Validation group": "Separate holdout validation (internal)", "Number of studies": holdout},
        {"Validation group": "TOTAL INTERNAL (including holdout)", "Number of studies": total_internal},
        {"Validation group": "External validation", "Number of studies": external},
    ])
    audit["Percentage denominator"] = n_valid
    audit["Percentage"] = (audit["Number of studies"] / n_valid * 100).round(1) if n_valid else 0.0
    audit.to_csv(output_dir / "validation_aggregated_summary.csv", index=False)


def main() -> None:
    """Run workflow with an explicit dataset to prevent stale-file results."""
    parser = argparse.ArgumentParser(description="Plot ML model-development characteristics")
    parser.add_argument("--input", type=Path, default=INPUT_FILE,
                        help="Corrected ml_prediction_model_dev.xlsx file")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    input_file = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading input file: {input_file}")
    df = load_data(input_file)
    print(f"Analysis population: all {len(df)} study rows (no population filtering)")
    coverage = audit_input_codes(df)
    summary_table, long_table = create_all_summary_tables(df)
    comparison = counting_comparison(df, long_table, summary_table)
    comparison.to_csv(output_dir / "all_categories_counting_audit.csv", index=False)
    validation_audit(df, summary_table, output_dir)
    print("\nCORRECTED CATEGORY COUNTS")
    for _, row in summary_table.iterrows():
        print(f"  {row['Domain']} | {row['Category']}: "
              f"{row['Number of studies']}/{row['Percentage denominator']} "
              f"({row['Percentage']:.1f}%)")
    save_summary_workbook(summary_table, long_table, df,
                          output_dir / OUTPUT_TABLE.name, coverage, comparison)
    plot_grouped_horizontal_bar(
        summary_table,
        output_dir / OUTPUT_PLOT_PNG.name,
        output_dir / OUTPUT_PLOT_PDF.name,
        output_dir / OUTPUT_PLOT_SVG.name,
        population_label=f"All included studies (n={len(df)})",
    )
    print("\nModel-development characteristics analysis completed successfully.")


if __name__ == "__main__":
    main()
