"""Week 7 mini-project: a CodeAgent for the World Happiness dataset."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import pearsonr
from smolagents import CodeAgent, OpenAIServerModel, tool

# CodeAgent executes generated code on a worker thread. A non-interactive backend
# lets matplotlib save files there reliably on macOS and other headless systems.
matplotlib.use("Agg")


# Resolve every project path from this file so the script works regardless of the
# directory from which it is launched.
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
DATA_PATH = REPO_ROOT / "assignments_01" / "outputs" / "merged_happiness.csv"
YEARLY_DATA_DIR = REPO_ROOT / "assignments" / "resources" / "happiness_project"
OUTPUT_DIR = BASE_DIR / "outputs"
REGIONAL_PLOT_PATH = OUTPUT_DIR / "happiness_by_region.png"

REQUIRED_COLUMNS = {
    "country",
    "year",
    "region",
    "happiness_score",
    "gdp_per_capita",
}

# All four tools operate on this shared DataFrame, as required by the project.
df: pd.DataFrame | None = None


def _canonical_column_name(column: object) -> str:
    """Convert a source column label to the project's snake_case schema."""
    normalized = re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
    aliases = {
        "regional_indicator": "region",
        "happiness_score": "happiness_score",
        "ladder_score": "happiness_score",
    }
    return aliases.get(normalized, normalized)


def _normalize_happiness_frame(
    raw_frame: pd.DataFrame, year: int | None = None
) -> pd.DataFrame:
    """Normalize one happiness DataFrame and optionally attach its source year."""
    normalized = raw_frame.copy()
    normalized = normalized.loc[
        :, ~normalized.columns.astype(str).str.startswith("Unnamed:")
    ]
    normalized.columns = [_canonical_column_name(column) for column in normalized.columns]

    if normalized.columns.duplicated().any():
        duplicates = normalized.columns[normalized.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns after normalization: {duplicates}")

    if year is not None:
        normalized["year"] = year

    missing = REQUIRED_COLUMNS.difference(normalized.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # The yearly source files use comma decimal marks. This conversion also makes
    # an existing merged file safe to use if it stored any numeric values as text.
    numeric_columns = normalized.columns.difference(["country", "region"])
    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(normalized[column]):
            normalized[column] = (
                normalized[column]
                .astype("string")
                .str.replace(",", ".", regex=False)
            )
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    normalized["country"] = normalized["country"].astype("string").str.strip()
    normalized["region"] = normalized["region"].astype("string").str.strip()
    normalized["year"] = normalized["year"].astype("Int64")

    preferred_order = [
        "country",
        "year",
        "region",
        "happiness_score",
        "gdp_per_capita",
    ]
    remaining_columns = [
        column for column in normalized.columns if column not in preferred_order
    ]
    return normalized[preferred_order + remaining_columns]


def _read_merged_data(path: Path) -> pd.DataFrame:
    """Read a previously merged CSV, including semicolon-delimited variants."""
    merged = pd.read_csv(path)
    if len(merged.columns) == 1 and ";" in str(merged.columns[0]):
        merged = pd.read_csv(path, sep=";", decimal=",")
    return _normalize_happiness_frame(merged)


def _read_yearly_data(data_dir: Path) -> pd.DataFrame:
    """Read and combine all yearly World Happiness source CSV files."""
    paths = sorted(data_dir.glob("world_happiness_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No yearly happiness CSV files found in {data_dir}")

    frames: list[pd.DataFrame] = []
    for path in paths:
        match = re.search(r"(\d{4})$", path.stem)
        if match is None:
            raise ValueError(f"Could not determine the year from {path.name}")
        year = int(match.group(1))
        yearly_frame = pd.read_csv(path, sep=";", decimal=",")
        frames.append(_normalize_happiness_frame(yearly_frame, year=year))

    return pd.concat(frames, ignore_index=True).sort_values(
        ["year", "happiness_score"], ascending=[True, False], ignore_index=True
    )


@tool
def load_happiness_data() -> dict:
    """Load and normalize the World Happiness dataset into shared memory.

    Use this tool before calling any other happiness-data tool. It first reads the
    Week 1 merged output when available; otherwise it combines the ten yearly CSVs.

    Returns:
        A dictionary containing the loaded DataFrame's shape and column names, or
        an error dictionary when the data cannot be loaded.
    """
    global df

    try:
        if DATA_PATH.is_file():
            loaded = _read_merged_data(DATA_PATH)
        else:
            loaded = _read_yearly_data(YEARLY_DATA_DIR)
        df = loaded.reset_index(drop=True)
        return {"shape": df.shape, "columns": df.columns.tolist()}
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
        df = None
        return {"error": f"Could not load the happiness data: {error}"}


@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics for one column in the loaded dataset.

    Args:
        column: Exact name of the numeric or categorical column to summarize.

    Returns:
        A dictionary produced by pandas ``describe()``, or an error dictionary if
        no data is loaded or the requested column does not exist.
    """
    if df is None:
        return {"error": "No happiness data is loaded. Call load_happiness_data first."}
    if column not in df.columns:
        return {
            "error": f"Column '{column}' was not found. Available columns: {df.columns.tolist()}"
        }
    return df[column].describe().to_dict()


@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute a Pearson correlation and p-value for two numeric columns.

    The calculation uses only rows where both requested values are present.

    Args:
        col1: Exact name of the first numeric column.
        col2: Exact name of the second numeric column.

    Returns:
        A dictionary with ``col1``, ``col2``, ``pearson_r``, and ``p_value``
        rounded to four decimal places, or an error dictionary for bad input.
    """
    if df is None:
        return {"error": "No happiness data is loaded. Call load_happiness_data first."}

    missing = [column for column in (col1, col2) if column not in df.columns]
    if missing:
        return {
            "error": f"Columns not found: {missing}. Available columns: {df.columns.tolist()}"
        }

    # Temporary labels keep this valid when the same column is supplied twice.
    paired = pd.DataFrame(
        {
            "first": pd.to_numeric(df[col1], errors="coerce"),
            "second": pd.to_numeric(df[col2], errors="coerce"),
        }
    ).dropna()
    if len(paired) < 2:
        return {"error": "At least two complete numeric row pairs are required."}
    if paired["first"].nunique() < 2 or paired["second"].nunique() < 2:
        return {"error": "Pearson correlation requires variation in both columns."}

    try:
        pearson_r, p_value = pearsonr(paired["first"], paired["second"])
    except (TypeError, ValueError) as error:
        return {"error": f"Could not compute the correlation: {error}"}

    return {
        "col1": col1,
        "col2": col2,
        "pearson_r": round(float(pearson_r), 4),
        "p_value": round(float(p_value), 4),
    }


@tool
def get_top_n_countries(column: str, year: int, n: int = 5) -> dict:
    """Return the top N countries for a column in one requested year.

    Args:
        column: Exact numeric column name to rank in descending order.
        year: Four-digit year to filter before ranking.
        n: Positive number of countries to return. Defaults to five.

    Returns:
        A dictionary whose ``countries`` value is a list of records containing
        ``country`` and the requested column, or an error dictionary for bad input.
    """
    if df is None:
        return {"error": "No happiness data is loaded. Call load_happiness_data first."}
    if column not in df.columns:
        return {
            "error": f"Column '{column}' was not found. Available columns: {df.columns.tolist()}"
        }
    if "year" not in df.columns or "country" not in df.columns:
        return {"error": "The loaded data must contain 'year' and 'country' columns."}
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return {"error": "n must be a positive integer."}

    year_rows = df.loc[df["year"] == year, ["country", column]].copy()
    if year_rows.empty:
        available_years = sorted(df["year"].dropna().astype(int).unique().tolist())
        return {"error": f"Year {year} was not found. Available years: {available_years}"}

    year_rows[column] = pd.to_numeric(year_rows[column], errors="coerce")
    year_rows = year_rows.dropna(subset=[column])
    if year_rows.empty:
        return {"error": f"Column '{column}' has no numeric values for {year}."}

    records = year_rows.nlargest(n, column).to_dict(orient="records")
    return {"year": year, "column": column, "countries": records}


SYSTEM_PROMPT = """
You are a data analyst assistant for the World Happiness dataset.
Use the available tools for loading data, summarizing columns, computing correlations,
and ranking countries. Write Python code directly only when the tools are not sufficient
(for example, when creating custom plots or computing something the tools don't cover).
Be concise and student-friendly in your responses.

After the loading query, generated Python code can access the shared DataFrame through
the variable happiness_data. For the required regional chart, save the figure to the
exact path in regional_plot_path, plot the mean happiness_score for each year and
region, and close the figure after saving it.
"""


def build_agent(api_key: str) -> CodeAgent:
    """Create the configured World Happiness CodeAgent."""
    model = OpenAIServerModel(api_key=api_key, model_id="gpt-4o-mini")
    return CodeAgent(
        tools=[
            load_happiness_data,
            summarize_column,
            compute_correlation,
            get_top_n_countries,
        ],
        model=model,
        instructions=SYSTEM_PROMPT,
        additional_authorized_imports=[
            "pandas",
            "matplotlib.pyplot",
            "scipy.stats",
        ],
        max_steps=8,
    )


def _share_data_with_code_agent(agent: CodeAgent) -> None:
    """Expose loaded data and the required output path to generated agent code."""
    if df is not None:
        agent.state["happiness_data"] = df
        agent.state["regional_plot_path"] = str(REGIONAL_PLOT_PATH)


def run_assignment() -> None:
    """Run the five guided queries and two original queries in sequence."""
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to the repository's .env file."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    agent = build_agent(api_key)
    plot_mtime_before = (
        REGIONAL_PLOT_PATH.stat().st_mtime_ns
        if REGIONAL_PLOT_PATH.is_file()
        else None
    )

    queries = [
        "Load the happiness data and tell me its shape and column names.",
        "Summarize the happiness_score column.",
        "What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?",
        "Show me the top 5 happiest countries in 2020.",
        "Plot happiness_score over the years as a line chart, with one line per region. Save the plot to outputs/happiness_by_region.png.",
    ]

    # The assignment's relative output target is resolved from assignments_07 even
    # when this file is launched from the repository root or another directory.
    original_working_directory = Path.cwd()
    try:
        os.chdir(BASE_DIR)
        for query in queries:
            print(f"\n--- Query: {query} ---")
            response = agent.run(query, reset=False)
            print(response)
            _share_data_with_code_agent(agent)

        if not REGIONAL_PLOT_PATH.is_file():
            raise FileNotFoundError(
                "The agent did not create outputs/happiness_by_region.png."
            )
        if (
            plot_mtime_before is not None
            and REGIONAL_PLOT_PATH.stat().st_mtime_ns <= plot_mtime_before
        ):
            raise RuntimeError(
                "Query 5 did not update outputs/happiness_by_region.png."
            )
        print(f"\nVerified plot: {REGIONAL_PLOT_PATH}")

        # The live responses could not be observed during validation because the
        # API account returned a quota error. These comments record the expected
        # routes from the available tool definitions; rerunning with funded API
        # access will show the model's actual choices.

        # My query 1: the existing ranking tool should be sufficient for this task.
        my_query_1 = "Which 5 countries had the highest GDP per capita in 2024?"
        print(f"\n--- My Query 1: {my_query_1} ---")
        response_1 = agent.run(my_query_1, reset=False)
        print(response_1)
        # Comment: This should trigger tool use through get_top_n_countries.

        # My query 2: no provided tool compares grouped values between two years, so
        # the CodeAgent should generate pandas code using happiness_data.
        my_query_2 = (
            "Calculate each region's change in average happiness_score from 2015 "
            "to 2024. Report the three largest increases and three largest decreases."
        )
        print(f"\n--- My Query 2: {my_query_2} ---")
        response_2 = agent.run(my_query_2, reset=False)
        print(response_2)
        # Comment: This should trigger code generation; it may reuse a loading tool.
    finally:
        os.chdir(original_working_directory)


if __name__ == "__main__":
    run_assignment()


# --- Reflection ---
#
# 1. In Query 3, the agent reports the direction and strength of the correlation and
#    compares its p-value with alpha = 0.05. The tool returns r = 0.6313 and a p-value
#    that rounds to 0.0000, so the agent should correctly describe the positive
#    relationship as statistically significant because p < 0.05.
#
# 2. In offline validation, a scripted CodeAgent successfully switched from a
#    narrowly defined ranking tool to executing custom pandas and matplotlib code for
#    the regional time-series chart. That flexibility was useful, although I still
#    verify that the saved file was refreshed rather than accepting the agent's
#    statement that it made the chart. A live model response may vary once API quota
#    is restored.
#
# 3. A compare_periods tool would make the agent more useful. It could group a selected
#    metric by country or region for two requested years, calculate absolute and
#    percentage changes, and return the largest increases and decreases. It would make
#    longitudinal questions reproducible without relying on newly generated code.
