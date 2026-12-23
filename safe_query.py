"""
safe_query.py — Checks AI-written pandas expressions before they are run.

Only read-only operations on an allowlist can run. Anything else (reading or
writing files, imports, lambdas, private attributes) is refused.
"""

import ast

import pandas as pd

ALLOWED_METHODS = {
    # selecting and sorting
    "loc", "iloc", "at", "iat", "head", "tail", "nlargest", "nsmallest", "filter",
    "sort_values", "sort_index", "reset_index", "set_index", "drop", "drop_duplicates",
    "rename", "columns", "index", "shape", "size", "dtypes", "dtype", "values", "T",
    "isin", "between", "where", "mask", "copy", "tolist", "to_frame", "item", "unstack",
    # statistics
    "sum", "mean", "median", "min", "max", "std", "var", "count", "nunique", "unique",
    "value_counts", "describe", "quantile", "corr", "idxmax", "idxmin", "mode", "abs",
    "round", "cumsum", "diff", "pct_change", "rank", "any", "all", "add", "sub", "mul", "div",
    # grouping
    "groupby", "agg", "aggregate", "pivot_table", "first", "last", "nth",
    # missing data and types
    "isna", "isnull", "notna", "notnull", "fillna", "dropna", "duplicated", "astype",
    # text and dates
    "str", "contains", "startswith", "endswith", "lower", "upper", "strip", "len",
    "dt", "year", "month", "day", "quarter", "date", "dayofweek", "month_name", "day_name",
    "to_period", "strftime",
}
ALLOWED_PD = {"to_datetime", "to_numeric", "Timestamp", "Timedelta", "isna", "notna"}
ALLOWED_FUNCTIONS = {"len": len, "round": round, "abs": abs, "sum": sum, "min": min,
                     "max": max, "int": int, "float": float, "str": str}
ALLOWED_AGGREGATIONS = {"sum", "mean", "median", "min", "max", "std", "var", "count",
                        "nunique", "size", "first", "last"}

ALLOWED_NODES = (
    ast.Expression, ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice,
    ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Dict,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.BitAnd, ast.BitOr, ast.UnaryOp, ast.Invert, ast.USub, ast.Not,
    ast.BoolOp, ast.And, ast.Or, ast.IfExp,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
)


class UnsafeQuery(ValueError):
    pass


def _aggregation_names(node: ast.AST) -> list[ast.AST]:
    """The parts of an agg()/aggfunc argument that name a function."""
    if isinstance(node, ast.Dict):
        return [n for v in node.values for n in _aggregation_names(v)]
    if isinstance(node, ast.List):
        return [n for v in node.elts for n in _aggregation_names(v)]
    return [node]


def _check_aggregation(node: ast.AST) -> None:
    # pandas looks these strings up as method names, so they need checking too
    for part in _aggregation_names(node):
        if not (isinstance(part, ast.Constant) and part.value in ALLOWED_AGGREGATIONS):
            raise UnsafeQuery("that aggregation is not allowed")


def check_query(code: str, df: pd.DataFrame) -> ast.Expression:
    if len(code) > 1000:
        raise UnsafeQuery("the query is too long")
    try:
        tree = ast.parse(code.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise UnsafeQuery("it is not a single valid expression") from None

    # df.sales style access, but never a column that shares a pandas method name
    columns = {c for c in df.columns if isinstance(c, str) and not c.startswith("_")
               and not hasattr(pd.DataFrame, c) and not hasattr(pd.Series, c)}

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise UnsafeQuery(f"{type(node).__name__} is not allowed")

        if isinstance(node, ast.Name) and node.id not in {"df", "pd", *ALLOWED_FUNCTIONS}:
            raise UnsafeQuery(f"'{node.id}' is not allowed")

        if isinstance(node, ast.Attribute):
            on_pd = isinstance(node.value, ast.Name) and node.value.id == "pd"
            allowed = ALLOWED_PD if on_pd else ALLOWED_METHODS | columns
            if node.attr not in allowed:
                raise UnsafeQuery(f"'{node.attr}' is not allowed")

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                if not isinstance(side, ast.Constant):
                    if isinstance(side, (ast.List, ast.Tuple)):
                        raise UnsafeQuery("repeating a list is not allowed")
                elif not isinstance(side.value, (int, float)):
                    raise UnsafeQuery("repeating text is not allowed")

        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if any(k.arg is None for k in node.keywords):
                raise UnsafeQuery("** arguments are not allowed")
            if name in {"agg", "aggregate"}:
                for arg in node.args:
                    _check_aggregation(arg)
                for k in node.keywords:
                    if k.arg == "axis":
                        continue
                    # named aggregation: total=("sales", "sum")
                    is_pair = isinstance(k.value, ast.Tuple) and len(k.value.elts) == 2
                    _check_aggregation(k.value.elts[1] if is_pair else k.value)
            if name == "pivot_table":
                if len(node.args) > 3:
                    raise UnsafeQuery("pivot_table options must be named")
                for k in node.keywords:
                    if k.arg == "aggfunc":
                        _check_aggregation(k.value)
    return tree


def run_safe_query(df: pd.DataFrame, code: str):
    """Check the expression, then run it on a copy of the data."""
    tree = check_query(code, df)
    names = {"__builtins__": {}, "df": df.copy(), "pd": pd, **ALLOWED_FUNCTIONS}
    return eval(compile(tree, "<query>", "eval"), names)
