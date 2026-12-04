
import json
import re

import pandas as pd

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import CHAT_MODEL, validate_config


# ---------------------------------------
# 1. DATASET LOADING
# ---------------------------------------

def load_dataset(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)

    else:
        raise ValueError("Only CSV and Excel files are supported.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(df.columns) > 100:
        raise ValueError("Dataset has too many columns (maximum 100).")

    if len(df) > 100000:
        raise ValueError("Dataset is too large (maximum 100,000 rows).")

    # Clean column names
    df.columns = [
        str(col).strip().replace("\n", " ")
        for col in df.columns
    ]

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    return df


# ---------------------------------------
# 2. DATA CLEANING
# ---------------------------------------

def clean_dataset(df):

    df = df.copy()

    # Remove completely empty rows
    df = df.dropna(how="all")

    # Remove completely empty columns
    df = df.dropna(axis=1, how="all")

    # Remove extra spaces from text columns
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    return df


# ---------------------------------------
# 3. DATASET PROFILING
# ---------------------------------------

def get_dataset_profile(df):

    profile = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "data_types": {
            str(k): str(v)
            for k, v in df.dtypes.items()
        },
        "missing_values": {
            str(k): int(v)
            for k, v in df.isnull().sum().items()
        },
        "numeric_summary": df.describe(
            include="number"
        ).round(2).to_dict(),
    }

    return profile


# ---------------------------------------
# 4. INITIALIZE GEMINI
# ---------------------------------------

def get_llm():

    validate_config()

    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0
    )


# ---------------------------------------
# 5. GENERATE ANALYTICS PLAN
# ---------------------------------------

PLANNER_PROMPT = """
You are a data analytics planner.

Convert the user's business question into one JSON object.

Available operations:

1. describe
   Parameters: {}

2. missing_values
   Parameters: {}

3. value_counts
   Parameters: {"column": "column_name", "top_n": 10}

4. groupby
   Parameters:
   {
     "group_by": "column_name",
     "metric": "numeric_column",
     "aggregation": "sum",
     "top_n": 20
   }

   Allowed aggregation:
   sum, mean, min, max, count

5. top_n
   Parameters:
   {
     "column": "numeric_column",
     "n": 10,
     "ascending": false
   }

6. correlation
   Parameters: {}

Return JSON only, using this format:

{
  "operation": "groupby",
  "parameters": {
    "group_by": "Region",
    "metric": "ClaimAmount",
    "aggregation": "sum",
    "top_n": 10
  },
  "chart_type": "bar",
  "explanation": "Compare total claims by region."
}

Allowed chart_type:
bar, line, pie, scatter, none

Rules:
- Use only column names supplied in the dataset schema.
- Never invent a column.
- Do not return Python code or SQL code.
- Choose the closest supported operation.
- For unsupported questions, use describe.
- Return only one JSON object.
"""


def extract_json(text):

    text = text.strip()

    # Remove Markdown code fences if Gemini adds them
    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text,
        flags=re.IGNORECASE
    )

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError("Gemini did not return valid JSON.")

    return json.loads(match.group(0))


def generate_analytics_plan(df, question):

    llm = get_llm()

    schema = {
        "columns": list(df.columns),
        "data_types": {
            str(k): str(v)
            for k, v in df.dtypes.items()
        },
        "sample_rows": df.head(3).fillna("").to_dict(
            orient="records"
        )
    }

    prompt = f"""
Dataset schema:

{json.dumps(schema, default=str)}

User question:
{question}

Create the appropriate analytics plan.
"""

    response = llm.invoke([
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=prompt)
    ])

    plan = extract_json(str(response.content))

    return plan


# ---------------------------------------
# 6. SAFE ANALYTICS EXECUTION
# ---------------------------------------

def execute_analytics(df, plan):

    operation = plan.get("operation")
    params = plan.get("parameters", {})

    result = None
    chart_type = plan.get("chart_type", "none")

    # Operation 1: Dataset summary
    if operation == "describe":

        result = df.describe(
            include="all"
        ).transpose().reset_index()

    # Operation 2: Missing values
    elif operation == "missing_values":

        result = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

    # Operation 3: Value counts
    elif operation == "value_counts":

        col = params.get("column")
        top_n = int(params.get("top_n", 10))

        if col not in df.columns:
            raise ValueError("Invalid column selected.")

        if not 1 <= top_n <= 50:
            raise ValueError("top_n must be between 1 and 50.")

        result = (
            df[col]
            .value_counts(dropna=False)
            .head(top_n)
            .rename_axis(col)
            .reset_index(name="Count")
        )

    # Operation 4: Group by aggregation
    elif operation == "groupby":

        group_col = params.get("group_by")
        metric = params.get("metric")
        aggregation = params.get("aggregation", "sum")
        top_n = int(params.get("top_n", 20))

        allowed_aggregations = [
            "sum", "mean", "min", "max", "count"
        ]

        if group_col not in df.columns:
            raise ValueError("Invalid grouping column.")

        if metric not in df.columns:
            raise ValueError("Invalid metric column.")

        if aggregation not in allowed_aggregations:
            raise ValueError("Unsupported aggregation.")

        if not 1 <= top_n <= 50:
            raise ValueError("top_n must be between 1 and 50.")

        if aggregation != "count" and not pd.api.types.is_numeric_dtype(df[metric]):
            raise ValueError("Selected metric must be numeric.")

        result = (
            df.groupby(group_col, dropna=False)[metric]
            .agg(aggregation)
            .reset_index()
            .sort_values(metric, ascending=False)
            .head(top_n)
        )

    # Operation 5: Top N
    elif operation == "top_n":

        col = params.get("column")
        n = int(params.get("n", 10))
        ascending = params.get("ascending", False)

        if col not in df.columns:
            raise ValueError("Invalid column selected.")

        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError("Selected column must be numeric.")

        if not 1 <= n <= 50:
            raise ValueError("n must be between 1 and 50.")

        result = df.sort_values(
            col,
            ascending=bool(ascending)
        ).head(n)

    # Operation 6: Correlation
    elif operation == "correlation":

        numeric_df = df.select_dtypes(include="number")

        if numeric_df.shape[1] < 2:
            raise ValueError(
                "At least two numeric columns are required."
            )

        result = numeric_df.corr().round(3).reset_index()

    else:
        raise ValueError("Unsupported analytics operation.")

    return {
        "operation": operation,
        "result": result,
        "chart_type": chart_type,
        "explanation": plan.get("explanation", "")
    }


# ---------------------------------------
# 7. COMPLETE ANALYTICS PIPELINE
# ---------------------------------------

def analyze_question(df, question):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Ask Gemini to create a plan
    plan = generate_analytics_plan(df, question)

    # Execute the validated operation using Pandas
    analysis = execute_analytics(df, plan)

    return {
        "plan": plan,
        "operation": analysis["operation"],
        "result": analysis["result"],
        "chart_type": analysis["chart_type"],
        "explanation": analysis["explanation"]
    }
