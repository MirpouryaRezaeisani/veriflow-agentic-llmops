import ast
import math
import re
import signal
import threading

ALLOWED_NODES = (
    ast.Module, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.comprehension,
    ast.Subscript, ast.Slice, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.Call, ast.Attribute,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
)

SAFE_BUILTINS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "len": len, "range": range, "int": int, "float": float, "pow": pow,
    "enumerate": enumerate, "zip": zip, "sorted": sorted,
}

def extract_code_block(text: str) -> str:
    m = re.search(r"<tool_code>(.*?)</tool_code>", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    m_md = re.search(r"```(?:python)?(.*?)```", text, flags=re.DOTALL)
    if m_md:
        return m_md.group(1).strip()
    return text.strip()

def validate_ast_safety(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            return False, f"SecurityViolation: disallowed AST node {type(node).__name__}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, f"SecurityViolation: dunder access '{node.id}'"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"SecurityViolation: dunder attribute '{node.attr}'"
    return True, "OK"

class _TimeoutError(Exception):
    pass

def _alarm_handler(signum, frame):
    raise _TimeoutError("ExecutionTimeout: exceeded 2s budget")

def execute_sandboxed_python(raw_output: str, timeout_sec: int = 2) -> dict:
    code = extract_code_block(raw_output)
    if not code:
        return {"success": False, "result": None, "error": "EmptyCodeBlock", "code": ""}

    is_safe, msg = validate_ast_safety(code)
    if not is_safe:
        return {"success": False, "result": None, "error": msg, "code": code}

    restricted_globals = {"__builtins__": SAFE_BUILTINS, "math": math}
    local_env: dict = {}

    use_alarm = hasattr(signal, "SIGALRM") and (threading.current_thread() is threading.main_thread())
    if use_alarm:
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(timeout_sec)

    try:
        exec(compile(code, "<veriflow_sandbox>", "exec"), restricted_globals, local_env)
        if "result" not in local_env:
            return {"success": False, "result": None, "error": "MissingVariable: 'result' not assigned", "code": code}
        val = float(local_env["result"])
        if math.isnan(val) or math.isinf(val):
            return {"success": False, "result": None, "error": "NumericError: NaN or Inf result", "code": code}
        return {"success": True, "result": val, "error": None, "code": code}
    except Exception as e:
        return {"success": False, "result": None, "error": f"{type(e).__name__}: {e}", "code": code}
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
