"""
Code Executor tool
==================
Lets an agent re-compute numbers (TAM math, CAGR, burn multiples, runway)
instead of trusting the LLM's mental arithmetic.

Safety model (defence in depth, good enough for LLM-written arithmetic, NOT
for hostile code):
  1. AST allow-list: only plain expressions, assignments, loops, comprehensions,
     function defs and imports of a few pure-math modules. No attribute access
     to dunder names, no open/exec/eval/__import__/etc.
  2. The code runs in a separate `python -I` subprocess with a wall-clock timeout,
     an empty environment and, on POSIX, CPU and memory rlimits.
  3. Output is truncated.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

from langchain.tools import tool

ALLOWED_MODULES = {"math", "statistics", "decimal", "fractions", "datetime"}
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "help", "exit", "quit",
    "memoryview", "object", "type", "super", "classmethod", "staticmethod", "property",
}
ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Name, ast.Load,
    ast.Store, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.keyword, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.comprehension,
    ast.For, ast.While, ast.If, ast.Break, ast.Continue, ast.Pass, ast.FunctionDef,
    ast.arguments, ast.arg, ast.Return, ast.Lambda, ast.Attribute, ast.Import, ast.ImportFrom,
    ast.alias, ast.JoinedStr, ast.FormattedValue, ast.Starred,
    ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context,
)

TIMEOUT_SECONDS = 5
MAX_OUTPUT_CHARS = 4000


class UnsafeCodeError(ValueError):
    pass


def validate_code(code: str) -> ast.Module:
    """Parse and allow-list the code. Raises UnsafeCodeError on anything risky."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        raise UnsafeCodeError(f"SyntaxError: {e.msg} (line {e.lineno})") from e

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise UnsafeCodeError(f"'{type(node).__name__}' is not allowed")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            raise UnsafeCodeError(f"name '{node.id}' is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeCodeError(f"attribute '{node.attr}' is not allowed")
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    raise UnsafeCodeError(f"import of '{a.name}' is not allowed")
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                raise UnsafeCodeError(f"import from '{node.module}' is not allowed")
    return tree


def _limit_resources() -> None:  # pragma: no cover - runs in the child
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS))
        mem = 256 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except Exception:
        pass


def _child_env() -> dict:
    """Minimal environment. Windows needs SYSTEMROOT or the child Python cannot start."""
    if os.name == "nt":
        return {k: os.environ[k] for k in ("SYSTEMROOT", "SystemRoot", "TEMP", "TMP") if k in os.environ}
    return {}


def run_python(code: str, timeout: int = TIMEOUT_SECONDS) -> str:
    """Validate and run code; return stdout (and the last expression's value)."""
    code = textwrap.dedent(code).strip()
    tree = validate_code(code)

    # Echo the value of a trailing bare expression, like a REPL.
    last_node = tree.body[-1] if tree.body else None
    is_print = (
        isinstance(last_node, ast.Expr) and isinstance(last_node.value, ast.Call)
        and isinstance(last_node.value.func, ast.Name) and last_node.value.func.id == "print"
    )
    if isinstance(last_node, ast.Expr) and not is_print:
        last = ast.get_source_segment(code, tree.body[-1]) or ""
        lines = code.splitlines()
        start = tree.body[-1].lineno - 1
        code = "\n".join(lines[:start] + [f"print(repr({last}))"])

    kwargs = {}
    if os.name == "posix":
        kwargs["preexec_fn"] = _limit_resources
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", code],
            capture_output=True, text=True, timeout=timeout,
            env=_child_env(), cwd=os.path.dirname(os.path.abspath(__file__)) if os.name != "posix" else "/",
            **kwargs,
        )
    except subprocess.TimeoutExpired:
        return f"Error: execution exceeded {timeout}s timeout"

    out = proc.stdout
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()
        out += f"\nError: {err[-1] if err else 'exit code ' + str(proc.returncode)}"
    out = out.strip() or "(no output: print() the values you need)"
    return out[:MAX_OUTPUT_CHARS]


@tool
def execute_python(code: str) -> str:
    """
    Run a short Python snippet to CHECK NUMBERS: market-size math, CAGR,
    growth rates, unit economics, runway, percentage changes.

    Rules: pure computation only. You may import math, statistics, decimal,
    fractions, datetime. No files, network or other imports. print() what you
    need, or end with an expression and its value is returned.

    Example: "tam = 50e9; share = 0.02; print(tam * share / 1e6, 'M')"
    """
    try:
        return run_python(code)
    except UnsafeCodeError as e:
        return f"Rejected: {e}"
