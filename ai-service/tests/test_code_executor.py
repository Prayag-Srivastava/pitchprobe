import pytest

from pitchprobe.tools.code_executor import UnsafeCodeError, execute_python, run_python, validate_code


def test_basic_arithmetic_echoes_last_expression():
    assert run_python("tam = 50e9\nshare = 0.02\ntam * share / 1e6") == "1000.0"


def test_print_and_math_import():
    out = run_python("import math\nprint(round(math.pow(1.25, 3), 4))")
    assert out == "1.9531"


def test_cagr_calculation():
    assert run_python("round((200/100) ** (1/5) - 1, 4)") == "0.1487"


@pytest.mark.parametrize("code", [
    "import os\nos.system('echo hi')",
    "open('/etc/passwd').read()",
    "__import__('os')",
    "().__class__.__bases__",
    "eval('1+1')",
    "from subprocess import run",
    "class A: pass",
    "with x: pass",
])
def test_rejects_unsafe_code(code):
    with pytest.raises(UnsafeCodeError):
        validate_code(code)


def test_tool_returns_rejection_text_instead_of_raising():
    assert execute_python.invoke({"code": "import socket"}).startswith("Rejected:")


def test_timeout():
    assert "timeout" in run_python("while True:\n    pass", timeout=1)


def test_runtime_error_is_reported():
    assert "ZeroDivisionError" in run_python("1/0")
