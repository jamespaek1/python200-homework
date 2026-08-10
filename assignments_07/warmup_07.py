"""Week 7 warmup: tool definitions, ReAct loops, and smolagents.

The live examples require ``OPENAI_API_KEY`` in the repository's ``.env`` file.
All paths are based on this file so the script works from any working directory.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import pearsonr
from smolagents import CodeAgent, OpenAIServerModel, ToolCallingAgent, tool


ASSIGNMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSIGNMENT_DIR.parent
ENV_PATH = REPO_ROOT / ".env"
RESOURCES_DIR = REPO_ROOT / "lessons" / "07_AI_agents" / "resources"

MODEL_ID = "gpt-4.1-mini"
SMOLAGENTS_MODEL_ID = "gpt-4o-mini"

_openai_client: OpenAI | None = None


def load_environment() -> bool:
    """Load the repository's .env file without printing any secret values."""
    return load_dotenv(dotenv_path=ENV_PATH)


def get_openai_client() -> OpenAI:
    """Create one OpenAI client after confirming an API key is available."""
    global _openai_client

    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"OPENAI_API_KEY was not found. Add it to {ENV_PATH.name}."
            )
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def safe_error_summary(error: Exception) -> str:
    """Return useful API error metadata without echoing request data or secrets."""
    details = [type(error).__name__]
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        details.append(f"status={status_code}")

    error_code = getattr(error, "code", None)
    if error_code:
        details.append(f"code={error_code}")
    if len(details) == 1:
        return details[0]
    return f"{details[0]} ({', '.join(details[1:])})"


# --- Lesson 02: Tool Definitions and the ReAct Loop -------------------------

# Q1
def celsius_to_fahrenheit(celsius: float) -> str:
    """Convert a Celsius temperature to Fahrenheit and return it as a formatted string."""
    fahrenheit = (celsius * 9 / 5) + 32
    return f"{celsius}°C is {fahrenheit}°F"


celsius_to_fahrenheit_schema = {
    "type": "function",
    "function": {
        "name": "celsius_to_fahrenheit",
        "description": "Convert a Celsius temperature to Fahrenheit.",
        "parameters": {
            "type": "object",
            "properties": {
                "celsius": {
                    "type": "number",
                    "description": "The temperature in degrees Celsius.",
                }
            },
            "required": ["celsius"],
        },
    },
}


def get_current_time() -> str:
    """Return the current local time as a formatted string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


get_current_time_schema = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Returns the current local time as a string.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

# Q2
# This question uses only the time schema and function.
time_only_tools = [get_current_time_schema]
time_only_node_tools: dict[str, Callable[..., Any]] = {
    "get_current_time": get_current_time,
}

# Q3
# This question extends the minimal agent to support both tools.
tools = [get_current_time_schema, celsius_to_fahrenheit_schema]
minimal_node_tools: dict[str, Callable[..., Any]] = {
    "get_current_time": get_current_time,
    "celsius_to_fahrenheit": celsius_to_fahrenheit,
}


def _tool_call_as_dict(tool_call: Any) -> dict[str, Any]:
    """Convert an OpenAI tool-call object to an inspectable message dictionary."""
    if hasattr(tool_call, "model_dump"):
        return tool_call.model_dump(exclude_none=True)
    if isinstance(tool_call, dict):
        return tool_call
    raise TypeError("Tool calls must be dictionaries or support model_dump().")


def run_agent(
    user_prompt: str,
    available_tools: list[dict[str, Any]] | None = None,
    available_node_tools: dict[str, Callable[..., Any]] | None = None,
    api_client: OpenAI | None = None,
) -> str:
    """Run the lesson's one-round, minimal ReAct agent for one prompt.

    The defaults deliberately expose only ``get_current_time`` for Q2. Q3 passes
    the extended tool collections explicitly.
    """
    selected_tools = (
        available_tools if available_tools is not None else time_only_tools
    )
    selected_node_tools = (
        available_node_tools
        if available_node_tools is not None
        else time_only_node_tools
    )
    selected_client = api_client or get_openai_client()

    system_prompt = (
        "You are a simple assistant. Use an available tool whenever it is "
        "needed to answer accurately; otherwise answer directly."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # REASON: the first API call decides whether a tool is needed.
    first_response = selected_client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        tools=selected_tools,
        tool_choice="auto",
    )
    print("First response received from model.")
    first_message = first_response.choices[0].message

    assistant_entry: dict[str, Any] = {
        "role": "assistant",
        "content": first_message.content,
    }
    if first_message.tool_calls:
        assistant_entry["tool_calls"] = [
            _tool_call_as_dict(tool_call)
            for tool_call in first_message.tool_calls
        ]
    messages.append(assistant_entry)

    if not first_message.tool_calls:
        print("No tools needed.")
        return first_message.content or ""

    # ACT + OBSERVE: Python runs every requested tool and returns its result.
    print("Agentic mode engaged.")
    for tool_call in first_message.tool_calls:
        function_name = tool_call.function.name
        try:
            function_args = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError as error:
            function_args = {}
            tool_result: Any = {
                "error": f"Invalid JSON arguments for {function_name}: {error.msg}"
            }
        else:
            function = selected_node_tools.get(function_name)
            if function is None:
                tool_result = {"error": f"Unknown tool: {function_name}"}
            else:
                try:
                    tool_result = function(**function_args)
                except Exception as error:  # Let the model observe a safe failure.
                    tool_result = {
                        "error": f"{function_name} failed with {type(error).__name__}."
                    }

        print("Tool called:", function_name)
        print("Tool result:", tool_result)
        tool_content = (
            tool_result
            if isinstance(tool_result, str)
            else json.dumps(tool_result, default=str)
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": tool_content,
            }
        )

    # The second API call sees the observation and produces the final answer.
    second_response = selected_client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
    )
    print("Second response received from model.")
    return second_response.choices[0].message.content or ""


# --- Lesson 03: Multi-Tool Agent --------------------------------------------

# Q4
class CsvManager:
    """Hold one active CSV and expose the lesson's data-analysis tools."""

    def __init__(self, resources_dir: Path):
        self.resources_dir = resources_dir
        self.df: pd.DataFrame | None = None
        self.csv_name: str | None = None

    # --- Small internal helpers --------------------------------------

    def _normalize_csv_name(self, filename: str) -> str:
        """Ensure a requested file has a .csv suffix."""
        if not filename.lower().endswith(".csv"):
            return filename + ".csv"
        return filename

    def _available_csv_files(self) -> list[str]:
        """Return sorted CSV filenames from the configured resources folder."""
        if not self.resources_dir.exists():
            return []
        return sorted(
            path.name
            for path in self.resources_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        )

    def _ensure_loaded(self) -> dict[str, str] | None:
        """Return a helpful error when no CSV has been loaded."""
        if self.df is None:
            files = self._available_csv_files()
            example = files[0] if files else "your_file.csv"
            return {
                "error": (
                    "No CSV is loaded yet. First load one from resources/. "
                    f"For example: load_csv '{example}'."
                )
            }
        return None

    # --- Tools (public methods) --------------------------------------

    def list_csv_files(self) -> dict[str, Any]:
        """List available CSV files in resources/."""
        files = self._available_csv_files()
        if not files:
            return {
                "message": (
                    "No CSV files found in resources/. Add one or more CSV files "
                    "to the configured resources folder."
                ),
                "files": [],
            }
        return {"files": files}

    def load_csv(self, filename: str) -> dict[str, Any]:
        """Load a CSV file from resources/ and make it the active dataset."""
        filename = self._normalize_csv_name(Path(filename).name)
        path = self.resources_dir / filename

        if not path.is_file():
            return {
                "error": f"Could not find '{filename}' in resources/.",
                "available_files": self._available_csv_files(),
            }

        try:
            loaded_df = pd.read_csv(path)
        except Exception as error:
            return {
                "error": f"Could not read '{filename}': {type(error).__name__}."
            }

        self.df = loaded_df
        self.csv_name = filename
        return {
            "message": f"Loaded {filename} with shape {self.df.shape}.",
            "columns": self.df.columns.tolist(),
        }

    def get_columns(self) -> list[str] | dict[str, str]:
        """Return column names for the currently loaded CSV."""
        error = self._ensure_loaded()
        if error:
            return error
        assert self.df is not None
        return self.df.columns.tolist()

    def summarize_columns(
        self, columns: list[str] | None = None
    ) -> dict[str, Any]:
        """Return pandas summary statistics for selected or all columns."""
        error = self._ensure_loaded()
        if error:
            return error
        assert self.df is not None

        if columns is None:
            data = self.df
        else:
            missing = [column for column in columns if column not in self.df.columns]
            if missing:
                return {"error": f"These columns are not in the data: {missing}"}
            data = self.df[columns]

        summary = data.describe(include="all").transpose().round(3)
        return summary.to_dict()

    def describe_column(self, column: str) -> dict[str, Any]:
        """Return pandas summary statistics for one column."""
        error = self._ensure_loaded()
        if error:
            return error
        assert self.df is not None

        if column not in self.df.columns:
            return {
                "error": (
                    f"'{column}' is not a column. Options: "
                    f"{self.df.columns.tolist()}"
                )
            }

        summary = self.df[column].describe().to_dict()
        cleaned: dict[str, Any] = {}
        for key, value in summary.items():
            try:
                cleaned[key] = round(float(value), 3)
            except (TypeError, ValueError):
                cleaned[key] = value
        return cleaned

    def plot_data(
        self,
        y: str,
        x: str | None = None,
        plot_type: str = "line",
    ) -> str | dict[str, str]:
        """Plot columns from the active CSV as a line or scatter plot."""
        error = self._ensure_loaded()
        if error:
            return error
        assert self.df is not None

        if plot_type not in ["scatter", "line"]:
            return {"error": "plot_type must be 'scatter' or 'line'."}
        if y not in self.df.columns:
            return {"error": f"Column '{y}' is not in {self.df.columns.tolist()}."}
        if x == y:
            x = None
        if plot_type == "scatter" and x is None:
            return {"error": "Scatter plots need both x and y columns."}

        title_csv = self.csv_name or "current CSV"
        if x is None:
            axes = self.df[y].plot(kind="line")
            axes.set_title(f"{title_csv} | Line plot: {y} vs row index")
            plt.show()
            return f"Plotted {y} vs row index as a line plot."

        if x not in self.df.columns:
            return {"error": f"Column '{x}' is not in {self.df.columns.tolist()}."}

        axes = self.df.plot(x=x, y=y, kind=plot_type)
        axes.set_title(f"{title_csv} | {plot_type.title()} plot: {y} vs {x}")
        plt.show()
        return f"Plotted {y} vs {x} as a {plot_type}."

    def compute_correlation(self, col1: str, col2: str) -> dict[str, Any]:
        """
        Compute the Pearson correlation between two columns in the loaded DataFrame.
        Returns the correlation coefficient and p-value.
        """
        error = self._ensure_loaded()
        if error:
            return error
        assert self.df is not None

        missing = [column for column in [col1, col2] if column not in self.df.columns]
        if missing:
            return {
                "error": (
                    f"Column(s) not found: {missing}. Options: "
                    f"{self.df.columns.tolist()}"
                )
            }

        numeric_pair = self.df[[col1, col2]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        if len(numeric_pair) < 2:
            return {
                "error": "At least two paired numeric values are required."
            }
        if numeric_pair[col1].nunique() < 2 or numeric_pair[col2].nunique() < 2:
            return {
                "error": "Pearson correlation requires both columns to vary."
            }

        try:
            pearson_r, p_value = pearsonr(numeric_pair[col1], numeric_pair[col2])
        except (TypeError, ValueError) as error:
            return {"error": f"Could not compute correlation: {error}."}

        return {
            "col1": col1,
            "col2": col2,
            "pearson_r": round(float(pearson_r), 4),
            "p_value": round(float(p_value), 4),
        }


# One shared instance is reused by the manual agent and both smolagents agents.
csv_manager = CsvManager(resources_dir=RESOURCES_DIR)
csv_backend = csv_manager

node_tools: dict[str, Callable[..., Any]] = {
    "list_csv_files": csv_backend.list_csv_files,
    "load_csv": csv_backend.load_csv,
    "get_columns": csv_backend.get_columns,
    "summarize_columns": csv_backend.summarize_columns,
    "describe_column": csv_backend.describe_column,
    "plot_data": csv_backend.plot_data,
    "compute_correlation": csv_backend.compute_correlation,
}

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "list_csv_files",
            "description": "List available CSV files in the resources/ folder.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_csv",
            "description": (
                "Load a CSV from resources/ and make it the active dataset."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": (
                            "CSV filename in resources/, e.g. 'bike_commute.csv'."
                        ),
                    }
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_columns",
            "description": "Get column names from the currently loaded CSV.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_columns",
            "description": "Show pandas summary statistics for selected columns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional column names; omit to summarize all columns."
                        ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_column",
            "description": "Show pandas summary statistics for one column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Column name to describe.",
                    }
                },
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_data",
            "description": (
                "Plot active CSV data; when x is omitted, plot y vs row index."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "y": {"type": "string", "description": "Y-axis column."},
                    "x": {
                        "type": "string",
                        "description": "Optional x-axis column.",
                    },
                    "plot_type": {
                        "type": "string",
                        "enum": ["scatter", "line"],
                        "description": "The plot type.",
                    },
                },
                "required": ["y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_correlation",
            "description": (
                "Compute the Pearson correlation coefficient and p-value between "
                "two numeric columns in the active CSV."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "col1": {
                        "type": "string",
                        "description": "First numeric column name.",
                    },
                    "col2": {
                        "type": "string",
                        "description": "Second numeric column name.",
                    },
                },
                "required": ["col1", "col2"],
            },
        },
    },
]


def run_agent_cycle(
    messages: list[dict[str, Any]],
    user_text: str,
    max_tool_rounds: int = 5,
    api_client: OpenAI | None = None,
) -> str:
    """Run the lesson's multi-round Reason, Act, Observe agent cycle."""
    selected_client = api_client or get_openai_client()
    messages.append({"role": "user", "content": user_text})

    def observe_tool_result(tool_call_id: str, result: Any) -> dict[str, Any]:
        content = result if isinstance(result, str) else json.dumps(result, default=str)
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }

    for _ in range(max_tool_rounds):
        # REASON: decide whether another tool result is needed.
        response = selected_client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",
        )
        message = response.choices[0].message

        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": message.content,
        }
        if message.tool_calls:
            assistant_entry["tool_calls"] = [
                _tool_call_as_dict(tool_call)
                for tool_call in message.tool_calls
            ]
        messages.append(assistant_entry)

        if not message.tool_calls:
            return message.content or ""

        # ACT + OBSERVE: run each requested function and append its result.
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                tool_args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError as error:
                result: Any = {"error": f"Invalid arguments: {error.msg}."}
            else:
                print(f"ACT: {name}({tool_args})")
                function = node_tools.get(name)
                if function is None:
                    result = {"error": f"Tool '{name}' not found."}
                else:
                    try:
                        result = function(**tool_args) if tool_args else function()
                    except Exception as error:
                        print(f"Tool error in {name}: {type(error).__name__}")
                        result = {
                            "error": f"Tool '{name}' failed: {type(error).__name__}."
                        }
            messages.append(observe_tool_result(tool_call.id, result))

    return "I hit the tool-round limit. Try a simpler request."


SYSTEM_PROMPT = (
    "You are a small data assistant for CSV files stored in resources/. "
    "Use the available tools to do any data work (do not guess). "
    "If no CSV is loaded yet, load one first (or list available CSV files). "
    "Keep answers short and student-friendly."
)

# Q5 uses SYSTEM_PROMPT and run_agent_cycle in main().
# Q6 prints the resulting messages list in main().


# --- Lesson 04: smolagents --------------------------------------------------

@tool
def list_csv_files() -> dict:
    """List available CSV files in resources/.

    Returns:
        A dict with a files list, or a message if none are found.
    """
    return csv_manager.list_csv_files()


@tool
def load_csv(filename: str) -> dict:
    """Load a CSV file from resources/ and make it the active dataset.

    Args:
        filename: CSV filename such as bike_commute.csv.

    Returns:
        A dict with a status message and columns, or an error dict.
    """
    return csv_manager.load_csv(filename)


@tool
def get_columns() -> list[str] | dict:
    """Return column names for the currently loaded CSV.

    Returns:
        A list of column names, or an error dict if no CSV is loaded.
    """
    return csv_manager.get_columns()


@tool
def summarize_columns(columns: list[str] | None = None) -> dict:
    """Return summary statistics for selected columns or all columns.

    Args:
        columns: Column names to summarize. If None, summarize all columns.

    Returns:
        A dict of pandas summary statistics, or an error dict.
    """
    return csv_manager.summarize_columns(columns)


@tool
def describe_column(column: str) -> dict:
    """Return basic statistics for one column in the active CSV.

    Args:
        column: Name of the column to describe.

    Returns:
        A dict of pandas summary statistics, or an error dict.
    """
    return csv_manager.describe_column(column)


@tool
def plot_data(
    y: str,
    x: str | None = None,
    plot_type: str = "line",
) -> str | dict:
    """Plot columns from the active CSV.

    Args:
        y: Column to plot on the y-axis.
        x: Column to plot on the x-axis. If None, use the row index.
        plot_type: Either line or scatter. Scatter requires x and y.

    Returns:
        A short success message, or an error dict.
    """
    return csv_manager.plot_data(y=y, x=x, plot_type=plot_type)


# Q7
@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute Pearson correlation and its p-value for two active CSV columns.

    Args:
        col1: Name of the first numeric column.
        col2: Name of the second numeric column.

    Returns:
        A dict containing both column names, Pearson r, and the p-value, or an
        error dict when data is unavailable or invalid.
    """
    return csv_manager.compute_correlation(col1, col2)


TOOLS = [
    list_csv_files,
    load_csv,
    get_columns,
    summarize_columns,
    describe_column,
    plot_data,
    compute_correlation,
]

# smolagents generates the tool name, description, inputs, and output type from
# the function name, type hints, and Google-style docstring. Compared with Q4's
# handwritten JSON, this removes repetitive schema code. The developer still
# needs precise type hints and a clear docstring with Args and Returns sections.

SMOLAGENTS_SYSTEM_PROMPT = (
    "You are a small data assistant to help analyze files stored in resources/. "
    "Use the available tools to do any work requested (do not guess). "
    "Keep answers short and student-friendly."
)

CODE_INSTRUCTIONS = """
You are a helpful CSV analysis assistant.

You can do two kinds of actions:
1) Call the provided tools.
2) Write and execute Python code when tools are not enough.

Rules:
- Prefer tools for simple tasks.
- IMPORTANT: If the user requests plot styling (color, marker, title text, labels,
  grid, etc.) that plot_data cannot control, DO NOT call plot_data. Write
  matplotlib code directly so the plot matches the request.
- If code execution fails, do not fall back to plot_data when styling was
  requested. Explain what failed and what would be needed to proceed.
- Be honest: only claim an action succeeded if its code or tool actually ran.
- The active dataset lives in csv_manager.df after a CSV is loaded.
"""


def build_smolagents(api_key: str) -> tuple[ToolCallingAgent, CodeAgent]:
    """Create Q8's tool and code agents with one shared model and tool list."""
    model = OpenAIServerModel(
        api_key=api_key,
        model_id=SMOLAGENTS_MODEL_ID,
    )
    tool_agent = ToolCallingAgent(
        tools=TOOLS,
        model=model,
        instructions=SMOLAGENTS_SYSTEM_PROMPT,
    )
    code_agent = CodeAgent(
        tools=TOOLS,
        model=model,
        instructions=CODE_INSTRUCTIONS,
        additional_authorized_imports=[
            "pandas",
            "matplotlib.pyplot",
            "numpy",
        ],
        max_steps=8,
    )
    return tool_agent, code_agent


def main() -> None:
    """Print Q1-Q8 outputs; keep all network-backed work opt-in by execution."""
    print("--- Lesson 02 ---")
    print("Q1")
    for celsius in [0, 100, -40]:
        print(celsius_to_fahrenheit(celsius))

    loaded = load_environment()
    if loaded:
        print(f"Environment variables loaded from {ENV_PATH.name}.")
    else:
        print(f"Warning: could not load {ENV_PATH.name}.")

    api_key = os.getenv("OPENAI_API_KEY")
    live_api_available = bool(api_key)
    if not live_api_available:
        print("Live agent exercises skipped: OPENAI_API_KEY is unavailable.")

    print("\nQ2")
    # Prediction:
    # This should NOT trigger a tool call because the agent only knows the
    # get_current_time tool, which cannot convert temperatures. The model should
    # answer from its own knowledge in one API call. A second call is only needed
    # when the first response requests a tool.
    if live_api_available:
        try:
            response_q2 = run_agent(
                "Convert 100 degrees Celsius to Fahrenheit",
                available_tools=time_only_tools,
                available_node_tools=time_only_node_tools,
            )
            print("Q2 response:", response_q2)
            print("Prediction check: no time tool should have been needed.")
        except Exception as error:
            live_api_available = False
            print("Q2 live run unavailable:", safe_error_summary(error))
    else:
        print("Q2 live run skipped because an API key is unavailable.")

    print("\nQ3")
    if live_api_available:
        try:
            response_a = run_agent(
                "What is 37 degrees Celsius in Fahrenheit?",
                available_tools=tools,
                available_node_tools=minimal_node_tools,
            )
            print("Response A:", response_a)
            # The celsius_to_fahrenheit tool should be called because the prompt
            # asks for an exact conversion that directly matches its schema.

            response_b = run_agent(
                "What is the boiling point of water in plain English?",
                available_tools=tools,
                available_node_tools=minimal_node_tools,
            )
            print("Response B:", response_b)
            # A tool should not be needed: this is a conceptual fact that the model
            # can explain directly, rather than a request for a numeric conversion.
        except Exception as error:
            live_api_available = False
            print("Q3 live run unavailable:", safe_error_summary(error))
    else:
        print("Q3 live runs skipped after the earlier API failure.")

    print("\n--- Lesson 03 ---")
    print("Q4")
    print("Added compute_correlation to CsvManager, tools_schema, and node_tools.")

    print("\nQ5")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    if live_api_available:
        try:
            result = run_agent_cycle(
                messages,
                (
                    "Load bike_commute.csv and compute the correlation between "
                    "avg_traffic_density and avg_speed_kmh."
                ),
            )
            print(result)

            print("\nQ6")
            # system = instructions; user = goal; assistant = each Reason step
            # (including tool requests); tool = the Act result observed on the next
            # loop. Together they make the inspectable ReAct conversation history.
            print(json.dumps(messages, indent=2, default=str))
        except Exception as error:
            live_api_available = False
            print("Q5/Q6 live run unavailable:", safe_error_summary(error))
    else:
        print("Q5/Q6 live run skipped after the earlier API failure.")

    print("\n--- Lesson 04 ---")
    print("Q7")
    print(compute_correlation.description)

    # Q8
    print("\nQ8")
    if live_api_available and api_key:
        try:
            tool_agent, code_agent = build_smolagents(api_key)
            prompt = (
                "Load bike_commute.csv. Plot avg_heart_rate vs duration_min "
                "as a scatter plot with green dots."
            )

            response_tool = tool_agent.run(prompt)
            response_code = code_agent.run(
                prompt,
                additional_args={"csv_manager": csv_manager},
            )
            print("ToolCallingAgent response:", response_tool)
            print("CodeAgent response:", response_code)
        except Exception as error:
            print("Q8 live run unavailable:", safe_error_summary(error))
    else:
        print("Q8 live run skipped after the earlier API failure.")

    # Q8 reflection:
    # The live comparison could not be observed during this run because the API
    # account returned a quota error. Based on the exposed capabilities, the
    # ToolCallingAgent can load the CSV and call plot_data, but plot_data has no
    # color argument, so its scatter plot is expected to use the default color
    # rather than green. The CodeAgent can write matplotlib code such as
    # plt.scatter(..., color="green") and is expected to produce the green dots.
    # ToolCallingAgent is useful when a safe, predictable tool exactly covers the
    # job; CodeAgent is more useful when the task needs a capability or
    # customization that no provided tool offers.


# Q9
# A ToolCallingAgent is a better choice for a production order-status assistant.
# Looking up an order, checking shipment status, and returning approved fields can be
# handled by a small set of narrowly scoped, validated tools. The task has a stable,
# well-defined workflow, so predictability, access control, and auditability matter
# more than the flexibility to invent new code.
#
# A meaningful CodeAgent risk is that it generates and executes code. Faulty or
# malicious generated code could consume excessive resources, expose data, mutate
# files, or otherwise act beyond the intended task if its sandbox is insufficient.
# A ToolCallingAgent can only request the predefined operations developers expose,
# so it does not introduce this same arbitrary-code-execution risk.


if __name__ == "__main__":
    main()
