#!/usr/bin/env python3
"""FaultDoctor: a zero-dependency, self-healing runtime for Python scripts.

Pipeline:
    1. Optional static pre-scan of the AST for latent bugs (unreachable code,
       shadowed builtins, bare excepts, mutable defaults, etc.).
    2. Run the target script under subprocess supervision (stdout streamed live).
    3. On a non-zero exit, parse the traceback and locate the last user-code frame.
    4. Slice the failing region with the ast module (enclosing function or a
       context window around the crash line).
    5. Ask the 3-tier router for a fix:
         Tier 1: local Ollama   Tier 2: Groq / OpenAI   Tier 3: static AST heuristics
    6. Validate the candidate patch by compiling it, render a colored unified diff,
       ask for confirmation (or auto-apply in --yes mode), patch the file, re-run
       (up to MAX_REPAIRS repair attempts).

The module is also importable as a library:

    from faultdoctor import heal_file, heal_source
    heal_file("my_script.py", auto=True)
    fixed = heal_source("def f(x): return 1 / 0", error="ZeroDivisionError")
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

__version__ = "0.2.0"

# --------------------------------------------------------------------------- #
# Constants & configuration
# --------------------------------------------------------------------------- #

CONFIG_PATH = Path.home() / ".faultdoctor.json"

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_PING_TIMEOUT = 2
OLLAMA_GENERATE_TIMEOUT = 300
PREFERRED_OLLAMA_MODEL = "qwen2.5-coder:7b"
OLLAMA_MODEL_KEYWORDS = ("qwen2.5-coder", "qwen", "coder", "llama")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
CLOUD_TIMEOUT = 60

MAX_REPAIRS = 5
CONTEXT_RADIUS = 8
MAX_STATIC_FINDINGS = 50

GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"

FRAME_RE = re.compile(
    r'^\s*File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>.+?))?\s*$',
    re.MULTILINE,
)
CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

_DIV_OPS = (ast.Div, ast.FloorDiv, ast.Mod)
_SIMPLE_EXPR = (ast.Name, ast.Attribute, ast.Call, ast.Subscript, ast.Constant)
_SIMPLE_BASE = (ast.Name, ast.Attribute, ast.Subscript, ast.Call)
_MISSING = object()


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    ollama_model: Optional[str] = None
    api_key: Optional[str] = None
    auto: bool = False
    max_repairs: int = MAX_REPAIRS
    static_scan: bool = True
    no_color: bool = False
    backup: bool = True
    verbose: bool = False


@dataclass
class Fault:
    """A parsed crash: where it happened and what the interpreter said."""

    path: str
    line: int
    func: str
    error_type: str
    message: str
    snippet: str = ""


@dataclass
class Region:
    """A 1-indexed, inclusive slice of the source file chosen for repair."""

    start: int
    end: int
    kind: str  # "function" or "module"
    name: Optional[str]
    lines: list[str]


@dataclass
class Patch:
    label: str
    new_lines: list[str]


@dataclass
class StaticFinding:
    """A potential bug discovered by the static pre-scan."""

    line: int
    col: int
    kind: str
    message: str
    suggestion: Optional[str] = None


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()


def color(text: str, code: str, cfg: Config) -> str:
    if cfg.no_color or not supports_color():
        return text
    return f"{code}{text}{RESET}"


def log(message: str = "", cfg: Optional[Config] = None) -> None:
    """Write a FaultDoctor diagnostic to stderr (stdout belongs to the script)."""
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def emit(text: str) -> None:
    """Write script output to stdout, surviving unencodable characters."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    sys.stdout.flush()


def display_path(path: str) -> str:
    try:
        return os.path.relpath(path)
    except ValueError:
        return path


# --------------------------------------------------------------------------- #
# 0. Static pre-scan (find bugs before running)
# --------------------------------------------------------------------------- #

def _is_builtin(name: str) -> bool:
    return name in dir(__builtins__)


class StaticScanner(ast.NodeVisitor):
    """Detects common latent bugs in an AST without executing code."""

    def __init__(self, source: str, filename: str):
        self.source = source
        self.filename = filename
        self.lines = source.split("\n")
        self.findings: list[StaticFinding] = []
        self._seen_builtins: set[str] = set()
        self._assign_targets: dict[str, int] = {}

    def _add(self, node: ast.AST, kind: str, message: str, suggestion: Optional[str] = None) -> None:
        if len(self.findings) >= MAX_STATIC_FINDINGS:
            return
        self.findings.append(
            StaticFinding(
                line=getattr(node, "lineno", 0),
                col=getattr(node, "col_offset", 0),
                kind=kind,
                message=message,
                suggestion=suggestion,
            )
        )

    # --- mutable default arguments ----------------------------------------- #
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_defaults(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_defaults(node)
        self.generic_visit(node)

    def _check_defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for default in node.args.defaults + node.args.kw_defaults:
            if default is None:
                continue
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                self._add(
                    default,
                    "mutable-default",
                    f"Mutable default argument in '{node.name}' is shared across calls.",
                    "Use None as default and initialise inside the function.",
                )

    # --- bare except / except Exception: pass ------------------------------ #
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None:
            self._add(node, "bare-except", "Bare 'except:' catches KeyboardInterrupt and SystemExit.", "Specify the exception type.")
        elif isinstance(node.type, ast.Name) and node.type.id == "Exception":
            body = node.body
            if len(body) == 1 and isinstance(body[0], ast.Pass):
                self._add(node, "swallowed-exception", "Exception is silently swallowed with 'pass'.", "Log or re-raise the exception.")
        self.generic_visit(node)

    # --- shadowed builtins ------------------------------------------------- #
    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store) and _is_builtin(node.id):
            if node.id not in self._seen_builtins:
                self._seen_builtins.add(node.id)
                self._add(node, "shadowed-builtin", f"Variable '{node.id}' shadows a builtin.", f"Rename to avoid shadowing builtin '{node.id}'.")
        self.generic_visit(node)

    # --- unreachable code after return/raise ------------------------------ #
    def _check_unreachable(self, body: list[ast.stmt], context: str) -> None:
        terminated = False
        for stmt in body:
            if terminated:
                self._add(stmt, "unreachable-code", f"Unreachable statement after {context}.")
                continue
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                terminated = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_unreachable(node.body, f"return in '{node.name}'")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_unreachable(node.body, f"return in '{node.name}'")
        self.generic_visit(node)


def static_scan(source: str, filename: str = "<string>") -> list[StaticFinding]:
    """Return a list of potential bugs found by static analysis."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    scanner = StaticScanner(source, filename)
    scanner.visit(tree)
    return scanner.findings


def report_static(findings: Iterable[StaticFinding], cfg: Config) -> None:
    findings = list(findings)
    if not findings:
        return
    log(color("[FaultDoctor] Static pre-scan findings:", YELLOW, cfg), cfg)
    for f in findings[:MAX_STATIC_FINDINGS]:
        line = color(f"line {f.line}", CYAN, cfg)
        msg = f"[{f.kind}] {f.message}"
        if f.suggestion:
            msg += f"  -> {f.suggestion}"
        log(f"  {line}: {msg}", cfg)
    if len(findings) > MAX_STATIC_FINDINGS:
        log(f"  ... and {len(findings) - MAX_STATIC_FINDINGS} more.", cfg)


# --------------------------------------------------------------------------- #
# 1. CLI arguments & settings
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="faultdoctor",
        description="Run a Python script; if it crashes, diagnose and patch it.",
        epilog="Aliases: fdoc. Everything after -- is forwarded to the target script.",
    )
    parser.add_argument("script", nargs="?", help="Python script to run and monitor.")
    parser.add_argument("script_args", nargs=argparse.REMAINDER, help="Arguments forwarded to the target script (use -- to separate).")
    parser.add_argument("--set-key", metavar="KEY", help="Save an API key (Groq 'gsk_...' or OpenAI) to ~/.faultdoctor.json.")
    parser.add_argument("--model", metavar="MODEL", help="Explicit model override (Ollama tag or cloud model name).")
    parser.add_argument("--api-key", metavar="KEY", help="API key for this run (overrides FDOC_API_KEY and the saved key).")
    parser.add_argument("--yes", action="store_true", help="Auto-apply patches without confirmation (CI/CD mode).")
    parser.add_argument("--no-static", action="store_true", help="Disable the static pre-scan.")
    parser.add_argument("--no-backup", action="store_true", help="Do not create .fdoc.bak backups.")
    parser.add_argument("--max-repairs", type=int, default=MAX_REPAIRS, metavar="N", help=f"Maximum repair attempts (default {MAX_REPAIRS}).")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output.")
    parser.add_argument("--verbose", action="store_true", help="Verbose diagnostic output.")
    parser.add_argument("--version", action="version", version=f"faultdoctor {__version__}")
    return parser


def load_config() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_api_key(key: str) -> None:
    config = load_config()
    config["api_key"] = key
    descriptor = os.open(str(CONFIG_PATH), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    try:
        os.chmod(str(CONFIG_PATH), 0o600)
    except OSError:
        pass


def resolve_api_key(args: argparse.Namespace) -> Optional[str]:
    """Precedence: --api-key, then FDOC_API_KEY, then ~/.faultdoctor.json."""
    if args.api_key and args.api_key.strip():
        return args.api_key.strip()
    env_key = os.environ.get("FDOC_API_KEY", "").strip()
    if env_key:
        return env_key
    stored = load_config().get("api_key")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()
    return None


def build_config(args: argparse.Namespace) -> Config:
    return Config(
        ollama_model=args.model,
        api_key=resolve_api_key(args),
        auto=args.yes,
        max_repairs=args.max_repairs,
        static_scan=not args.no_static,
        no_color=args.no_color,
        backup=not args.no_backup,
        verbose=args.verbose,
    )


# --------------------------------------------------------------------------- #
# 2. Monitored execution
# --------------------------------------------------------------------------- #

def _drain_stream(stream, sink: list[str]) -> None:
    for chunk in iter(stream.readline, ""):
        sink.append(chunk)
    stream.close()


def run_monitored(script: str, script_args: Sequence[str], cfg: Config) -> tuple[int, str]:
    """Run the script, stream stdout live, capture stderr. Returns (code, stderr)."""
    # Separate args after '--' if present.
    args = list(script_args)
    if "--" in args:
        sep = args.index("--")
        args = args[sep + 1 :]
    command = [sys.executable or "python3", "-u", script] + args
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    captured: list[str] = []
    reader = threading.Thread(target=_drain_stream, args=(process.stderr, captured), daemon=True)
    reader.start()
    try:
        for line in iter(process.stdout.readline, ""):
            emit(line)
        process.stdout.close()
        process.wait()
    except KeyboardInterrupt:
        process.kill()
        process.wait()
        raise
    reader.join()
    return process.returncode, "".join(captured)


# --------------------------------------------------------------------------- #
# 3. Traceback parsing & AST slicing
# --------------------------------------------------------------------------- #

def is_user_code(path: Optional[str]) -> bool:
    if not path or path.startswith("<"):
        return False
    absolute = os.path.abspath(path)
    if not os.path.isfile(absolute):
        return False
    normalized = absolute.replace("\\", "/").lower()
    if "/site-packages/" in normalized or "/dist-packages/" in normalized:
        return False
    stdlib_file = getattr(os, "__file__", None)
    if stdlib_file:
        stdlib_dir = os.path.normcase(os.path.dirname(os.path.abspath(stdlib_file)))
        if os.path.normcase(absolute).startswith(stdlib_dir + os.sep):
            return False
    return True


def parse_traceback(stderr_text: str) -> Optional[Fault]:
    """Return a Fault for the last user-code frame, or None if nothing usable."""
    marker = "Traceback (most recent call last):"
    block = stderr_text.rsplit(marker, 1)[1] if marker in stderr_text else stderr_text
    block_lines = block.splitlines()

    frames = []
    last_frame_index = -1
    for index, text in enumerate(block_lines):
        match = FRAME_RE.match(text)
        if match:
            frames.append(
                (match.group("file"), int(match.group("line")), match.group("func") or "<module>")
            )
            last_frame_index = index
    if not frames:
        return None

    error_line = None
    for text in block_lines[last_frame_index + 1 :]:
        if text.strip() and not text[0].isspace():
            error_line = text.strip()
            break
    if error_line is None:
        non_empty = [text.strip() for text in block_lines if text.strip()]
        error_line = non_empty[-1] if non_empty else ""

    error_type, _, message = error_line.partition(":")
    error_type = error_type.strip()
    message = message.strip()

    for path, line, func in reversed(frames):
        if is_user_code(path):
            return Fault(os.path.abspath(path), line, func, error_type, message)
    return None


def read_source(path: str) -> tuple[list[str], str, bool]:
    """Return (lines, eol, trailing_newline) with universal newlines normalised."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        raw = handle.read()
    eol = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    trailing = text.endswith("\n")
    lines = text.split("\n")
    if trailing:
        lines = lines[:-1]
    return lines, eol, trailing


def write_source(path: str, lines: list[str], eol: str, trailing: bool) -> None:
    text = eol.join(lines) + (eol if trailing else "")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def parse_source(lines: Sequence[str]) -> Optional[ast.Module]:
    try:
        return ast.parse("\n".join(lines) + "\n")
    except (SyntaxError, ValueError):
        return None


class EnclosingFunctionFinder(ast.NodeVisitor):
    """Finds the innermost FunctionDef / AsyncFunctionDef containing a line."""

    def __init__(self, line: int):
        self.line = line
        self.best: Optional[ast.AST] = None

    def _consider(self, node: ast.AST) -> None:
        first = min([node.lineno] + [getattr(d, "lineno", node.lineno) for d in getattr(node, "decorator_list", [])])
        if first <= self.line <= getattr(node, "end_lineno", self.line):
            self.best = node
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._consider(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._consider(node)


def locate_region(lines: Sequence[str], tree: Optional[ast.Module], line: int) -> Region:
    total = len(lines)
    line = min(max(line, 1), max(total, 1))
    if tree is not None:
        finder = EnclosingFunctionFinder(line)
        finder.visit(tree)
        node = finder.best
        if node is not None:
            start = min([node.lineno] + [getattr(d, "lineno", node.lineno) for d in getattr(node, "decorator_list", [])])
            end = getattr(node, "end_lineno", start)
            name = getattr(node, "name", None)
            return Region(start, end, "function", name, list(lines[start - 1 : end]))
    start = max(1, line - CONTEXT_RADIUS)
    end = min(total, line + CONTEXT_RADIUS)
    return Region(start, end, "module", None, list(lines[start - 1 : end]))


# --------------------------------------------------------------------------- #
# 4. Prompt building & code extraction
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You are FaultDoctor, a deterministic Python code repair engine.\n"
    "Your ONLY job is to return the corrected replacement for the code snippet you are given.\n"
    "\n"
    "HARD RULES:\n"
    "1. Output exactly ONE fenced block that opens with ```python and closes with ```.\n"
    "2. Inside the fence put ONLY the complete replacement code: same function name, same "
    "signature, same decorators, same indentation style.\n"
    "3. NEVER write explanations, apologies, greetings, or any text before or after the fence.\n"
    "4. NEVER output diffs, +/- markers, line numbers, or placeholders such as '...' or "
    "'# rest of code unchanged'.\n"
    "5. NEVER add tests, example usage, or an if __name__ == \"__main__\" block. If you need "
    "an import, place it inside the replacement code.\n"
    "6. NEVER rename, remove, or reorder unrelated code. Make the smallest change that fixes "
    "the crash and keep behaviour identical for inputs that did not crash.\n"
    "7. Preserve the original semantics for non-crashing inputs; only guard the failing path.\n"
)

FEW_SHOT_EXAMPLES = """### EXAMPLE 1
Error: ZeroDivisionError: division by zero
Snippet:
```python
def mean(values):
    return sum(values) / len(values)
```
CORRECT REPLY (the whole reply is exactly this):
```python
def mean(values):
    if not values:
        return 0
    return sum(values) / len(values)
```
INCORRECT REPLIES (never do any of these):
- Starting with chatty text such as "Sure! Here is the fixed function:".
- Adding an explanation after the fence such as "This guards against empty input.".
- Returning a diff, only the changed line, or a comment like "# ... rest unchanged".
- Adding imports, helper functions, tests, or a __main__ block.
- Renaming the function or changing its signature.

### EXAMPLE 2
Error: KeyError: 'email'
Snippet:
```python
def get_email(user):
    return user["email"].lower()
```
CORRECT REPLY (the whole reply is exactly this):
```python
def get_email(user):
    email = user.get("email")
    return email.lower() if email else ""
```
"""

TASK_TEMPLATE = """### YOUR TASK
Error: {error}
Crash location: line {line} of the snippet below, {where}.
Snippet:
```python
{snippet}
```
Reply with ONLY the corrected replacement code inside one ```python fence. No other text."""


def build_prompts(fault: Fault, region: Region, snippet: str, relative_line: int) -> tuple[str, str]:
    where = f"inside function `{region.name}`" if region.kind == "function" else "in module-level code"
    error = f"{fault.error_type}: {fault.message}" if fault.message else fault.error_type
    task = TASK_TEMPLATE.format(error=error, line=relative_line, where=where, snippet=snippet)
    return SYSTEM_PROMPT, FEW_SHOT_EXAMPLES + "\n" + task


def extract_code(text: Optional[str]) -> Optional[str]:
    """Pull the first fenced code block out of a model reply."""
    cleaned = THINK_RE.sub("", text or "").replace("\r\n", "\n")
    match = CODE_FENCE_RE.search(cleaned)
    if not match:
        return None
    code = match.group(1)
    return code if code.strip() else None


def common_margin(lines: Sequence[str]) -> str:
    margins = [line[: len(line) - len(line.lstrip())] for line in lines if line.strip()]
    return os.path.commonprefix(margins) if margins else ""


def dedent_lines(lines: Sequence[str]) -> tuple[list[str], str]:
    margin = common_margin(lines)
    return [line[len(margin) :] if line.strip() else "" for line in lines], margin


def count_blank_edges(lines: Sequence[str]) -> tuple[int, int]:
    lead = 0
    while lead < len(lines) and not lines[lead].strip():
        lead += 1
    if lead == len(lines):
        return lead, 0
    trail = 0
    while not lines[len(lines) - 1 - trail].strip():
        trail += 1
    return lead, trail


# --------------------------------------------------------------------------- #
# 5. Tier 3: deterministic AST heuristics (expanded coverage)
# --------------------------------------------------------------------------- #

def _node_text(raw: bytes, node: ast.AST) -> str:
    """Source text of a node; AST column offsets are UTF-8 byte offsets."""
    return raw[node.col_offset : node.end_col_offset].decode("utf-8")


def _is_nonzero_number(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value != 0
    )


def _select_disjoint(nodes: list[ast.AST]) -> list[ast.AST]:
    """Pick non-overlapping nodes, preferring inner/right-most ones first."""
    chosen: list[ast.AST] = []
    for node in sorted(nodes, key=lambda item: (-item.col_offset, item.end_col_offset)):
        if all(
            node.end_col_offset <= other.col_offset or node.col_offset >= other.end_col_offset
            for other in chosen
        ):
            chosen.append(node)
    return chosen


def _splice(raw: bytes, edits: list[tuple[int, int, str]]) -> bytes:
    for start, end, text in sorted(edits, key=lambda edit: edit[0], reverse=True):
        raw = raw[:start] + text.encode("utf-8") + raw[end:]
    return raw


def _subscript_key(node: ast.Subscript) -> ast.AST:
    key = node.slice
    if isinstance(key, ast.Index):  # Python 3.8 wraps subscripts in ast.Index
        key = key.value
    return key


def _heal_zero_division(tree: ast.Module, lineno: int, text: str) -> Optional[list[str]]:
    """Guard every risky single-line division on the crash line."""
    raw = text.encode("utf-8")
    nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, _DIV_OPS)
        and node.lineno == lineno
        and node.end_lineno == lineno
        and not _is_nonzero_number(node.right)
    ]
    if nodes:
        edits = []
        for node in _select_disjoint(nodes):
            whole = _node_text(raw, node)
            divisor = _node_text(raw, node.right)
            if not isinstance(node.right, _SIMPLE_EXPR):
                divisor = "(" + divisor + ")"
            edits.append((node.col_offset, node.end_col_offset, f"({whole} if {divisor} else 0)"))
        return [_splice(raw, edits).decode("utf-8")]

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, _DIV_OPS)
            and node.lineno == lineno
            and node.end_lineno == lineno
            and not _is_nonzero_number(node.value)
        ):
            prefix = raw[: node.col_offset].decode("utf-8")
            if prefix.strip():
                return None
            statement = _node_text(raw, node)
            suffix = raw[node.end_col_offset :].decode("utf-8")
            divisor = _node_text(raw, node.value)
            if not isinstance(node.value, _SIMPLE_EXPR):
                divisor = "(" + divisor + ")"
            unit = "\t" if "\t" in prefix else "    "
            return [prefix + f"if {divisor}:", prefix + unit + statement + suffix]
    return None


def _heal_key_error(tree: ast.Module, lineno: int, text: str, message: str) -> Optional[list[str]]:
    """Rewrite risky d[key] reads on the crash line into d.get(key)."""
    raw = text.encode("utf-8")
    try:
        missing = ast.literal_eval(message.strip())
    except Exception:
        missing = _MISSING

    def constant_matches(key: ast.AST) -> bool:
        return (
            isinstance(key, ast.Constant)
            and missing is not _MISSING
            and type(key.value) is type(missing)
            and key.value == missing
        )

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Subscript)
            and isinstance(node.op, (ast.Add, ast.Sub))
            and node.lineno == lineno
            and node.end_lineno == lineno
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (int, float))
            and not isinstance(node.value.value, bool)
        ):
            target = node.target
            key = _subscript_key(target)
            if isinstance(key, (ast.Slice, ast.ExtSlice, ast.Tuple, ast.Starred)):
                continue
            if isinstance(key, ast.Constant) and not constant_matches(key) and missing is not _MISSING:
                continue
            prefix = raw[: node.col_offset].decode("utf-8")
            if prefix.strip():
                continue
            suffix = raw[node.end_col_offset :].decode("utf-8")
            base = _node_text(raw, target.value)
            if not isinstance(target.value, _SIMPLE_BASE):
                base = "(" + base + ")"
            symbol = "+" if isinstance(node.op, ast.Add) else "-"
            rewritten = (
                prefix
                + _node_text(raw, target)
                + " = "
                + base
                + ".get("
                + _node_text(raw, key)
                + ", 0) "
                + symbol
                + " "
                + _node_text(raw, node.value)
                + suffix
            )
            return [rewritten]

    subscripts: list[tuple[ast.Subscript, ast.AST]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and node.lineno == lineno
            and node.end_lineno == lineno
        ):
            key = _subscript_key(node)
            if isinstance(key, (ast.Slice, ast.ExtSlice, ast.Tuple, ast.Starred)):
                continue
            subscripts.append((node, key))

    exact = [node for node, key in subscripts if constant_matches(key)]
    loose = [node for node, key in subscripts if not isinstance(key, ast.Constant)]
    if missing is _MISSING:
        loose = [node for node, _ in subscripts]
    chosen = exact or loose
    if not chosen:
        return None

    edits = []
    for node in _select_disjoint(chosen):
        base = _node_text(raw, node.value)
        if not isinstance(node.value, _SIMPLE_BASE):
            base = "(" + base + ")"
        key_text = _node_text(raw, _subscript_key(node))
        edits.append((node.col_offset, node.end_col_offset, f"{base}.get({key_text})"))
    return [_splice(raw, edits).decode("utf-8")]


def _heal_name_error(tree: ast.Module, lineno: int, text: str, message: str) -> Optional[list[str]]:
    """Guess a missing name: suggest defining it or using a sensible default."""
    raw = text.encode("utf-8")
    m = re.search(r"name '([^']+)' is not defined", message)
    if not m:
        return None
    name = m.group(1)
    # If it's used in a call like foo(), suggest a stub definition inserted before the line.
    # Conservative: only act if the name appears as a Name node on this line.
    names_on_line = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Name)
        and n.id == name
        and n.lineno == lineno
        and n.end_lineno == lineno
        and isinstance(n.ctx, ast.Load)
    ]
    if not names_on_line:
        return None
    # Insert a tentative definition line before the crash line (very conservative).
    unit = "\t" if text.startswith("\t") else "    "
    return [f"{unit}{name} = None  # auto-defined by FaultDoctor", text]


def _heal_attribute_error(tree: ast.Module, lineno: int, text: str, message: str) -> Optional[list[str]]:
    """Guard attribute access with getattr default."""
    m = re.search(r"'([^']+)' object has no attribute '([^']+)'", message)
    if not m:
        return None
    obj_repr, attr = m.group(1), m.group(2)
    raw = text.encode("utf-8")
    # Find attribute accesses on this line.
    candidates = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and n.attr == attr
        and n.lineno == lineno
        and n.end_lineno == lineno
        and isinstance(n.ctx, ast.Load)
    ]
    if not candidates:
        return None
    edits = []
    for node in _select_disjoint(candidates):
        base = _node_text(raw, node.value)
        if not isinstance(node.value, _SIMPLE_BASE):
            base = "(" + base + ")"
        edits.append((node.col_offset, node.end_col_offset, f"getattr({base}, {attr!r}, None)"))
    return [_splice(raw, edits).decode("utf-8")]


def _heal_index_error(tree: ast.Module, lineno: int, text: str, message: str) -> Optional[list[str]]:
    """Guard subscript index access with a bounds check or .get()."""
    raw = text.encode("utf-8")
    nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Load)
        and node.lineno == lineno
        and node.end_lineno == lineno
    ]
    if not nodes:
        return None
    edits = []
    for node in _select_disjoint(nodes):
        base = _node_text(raw, node.value)
        if not isinstance(node.value, _SIMPLE_BASE):
            base = "(" + base + ")"
        key_text = _node_text(raw, _subscript_key(node))
        edits.append((node.col_offset, node.end_col_offset, f"({base}[{key_text}] if {key_text} < len({base}) else None)"))
    return [_splice(raw, edits).decode("utf-8")]


def _heal_type_error(tree: ast.Module, lineno: int, text: str, message: str) -> Optional[list[str]]:
    """Very conservative TypeError hints: leave to model, return None."""
    return None


def static_heuristic(fault: Fault, region: Region, lines: list[str], tree: Optional[ast.Module]) -> Optional[list[str]]:
    """Tier 3: deterministic patches for common runtime errors."""
    if tree is None or not (1 <= fault.line <= len(lines)):
        return None
    error_type = fault.error_type.rsplit(".", 1)[-1]
    text = lines[fault.line - 1]
    if error_type == "ZeroDivisionError":
        return _heal_zero_division(tree, fault.line, text)
    if error_type == "KeyError":
        return _heal_key_error(tree, fault.line, text, fault.message)
    if error_type == "NameError":
        return _heal_name_error(tree, fault.line, text, fault.message)
    if error_type == "AttributeError":
        return _heal_attribute_error(tree, fault.line, text, fault.message)
    if error_type == "IndexError":
        return _heal_index_error(tree, fault.line, text, fault.message)
    if error_type == "TypeError":
        return _heal_type_error(tree, fault.line, text, fault.message)
    return None


# --------------------------------------------------------------------------- #
# 6. The 3-tier AI router
# --------------------------------------------------------------------------- #

def pick_ollama_model(names: list[str], override: Optional[str]) -> str:
    if override:
        return override
    if PREFERRED_OLLAMA_MODEL in names:
        return PREFERRED_OLLAMA_MODEL
    for keyword in OLLAMA_MODEL_KEYWORDS:
        for name in names:
            if keyword in name.lower():
                return name
    return names[0] if names else ""


def call_ollama(system: str, user: str, override: Optional[str], cfg: Config) -> Optional[str]:
    """Tier 1: local Ollama. Returns the raw reply text, or None to fall through."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(OLLAMA_TAGS_URL, timeout=OLLAMA_PING_TIMEOUT) as response:
            tags = json.loads(response.read().decode("utf-8"))
    except Exception:
        log("[FaultDoctor] Tier 1 (Ollama): offline.", cfg)
        return None

    models = tags.get("models", []) if isinstance(tags, dict) else []
    names = []
    for entry in models:
        if isinstance(entry, dict):
            name = entry.get("name") or entry.get("model")
            if name:
                names.append(name)
    if not names and not override:
        log("[FaultDoctor] Tier 1 (Ollama): online but no models are installed.", cfg)
        return None

    model = pick_ollama_model(names, override)
    log(f"[FaultDoctor] Tier 1 (Ollama): using model '{model}'...", cfg)
    payload = {
        "model": model,
        "system": system,
        "prompt": user,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": 8192},
    }
    request = urllib.request.Request(
        OLLAMA_GENERATE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(request, timeout=OLLAMA_GENERATE_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body.get("response", "")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        log(f"[FaultDoctor] Tier 1 (Ollama): HTTP {exc.code} - {detail}", cfg)
    except Exception as exc:
        log(f"[FaultDoctor] Tier 1 (Ollama): request failed ({exc}).", cfg)
    return None


def call_cloud(system: str, user: str, api_key: str, override: Optional[str], cfg: Config) -> Optional[str]:
    """Tier 2: Groq (keys starting with 'gsk_') or OpenAI. Returns raw text or None."""
    if api_key.startswith("gsk_"):
        url, provider, default_model = GROQ_URL, "Groq", GROQ_DEFAULT_MODEL
    else:
        url, provider, default_model = OPENAI_URL, "OpenAI", OPENAI_DEFAULT_MODEL
    model = override or default_model
    log(f"[FaultDoctor] Tier 2 ({provider}): sending the code snippet to model '{model}'...", cfg)
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": f"faultdoctor/{__version__}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=CLOUD_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        log(f"[FaultDoctor] Tier 2 ({provider}): HTTP {exc.code} - {detail}", cfg)
    except Exception as exc:
        log(f"[FaultDoctor] Tier 2 ({provider}): request failed ({exc}).", cfg)
    return None


# --------------------------------------------------------------------------- #
# 7. Patch generation & validation
# --------------------------------------------------------------------------- #

def generate_patch(fault: Fault, region: Region, lines: list[str], tree: Optional[ast.Module], cfg: Config) -> Optional[Patch]:
    """Walk Tier 1 -> Tier 2 -> Tier 3 and return the first valid Patch."""
    original = region.lines
    lead, trail = count_blank_edges(original)
    core = original[lead : len(original) - trail]
    if not core:
        return None
    dedented, margin = dedent_lines(core)
    snippet = "\n".join(dedented)
    relative_line = max(1, fault.line - region.start - lead + 1)
    system, user = build_prompts(fault, region, snippet, relative_line)
    original_parsed = tree is not None

    def accept(label: str, new_region: list[str]) -> Optional[Patch]:
        if new_region == original:
            log(f"[FaultDoctor] {label}: proposed no change; trying the next tier.", cfg)
            return None
        candidate = lines[: region.start - 1] + new_region + lines[region.end :]
        if original_parsed and parse_source(candidate) is None:
            log(f"[FaultDoctor] {label}: proposal would introduce a syntax error; rejected.", cfg)
            return None
        return Patch(label, new_region)

    def from_model(label: str, raw_reply: Optional[str]) -> Optional[Patch]:
        if raw_reply is None:
            return None
        code = extract_code(raw_reply)
        if code is None:
            log(f"[FaultDoctor] {label}: reply contained no ```python block; rejected.", cfg)
            return None
        model_lines = [line.rstrip("\r") for line in code.split("\n")]
        model_lead, model_trail = count_blank_edges(model_lines)
        model_core = model_lines[model_lead : len(model_lines) - model_trail]
        model_dedented, _ = dedent_lines(model_core)
        reindented = [margin + line if line.strip() else "" for line in model_dedented]
        new_region = original[:lead] + reindented + original[len(original) - trail :]
        return accept(label, new_region)

    # Tier 1: local Ollama
    patch = from_model("Tier 1 (Ollama)", call_ollama(system, user, cfg.ollama_model, cfg))
    if patch is not None:
        return patch

    # Tier 2: cloud
    api_key = cfg.api_key
    if api_key:
        patch = from_model("Tier 2 (Cloud)", call_cloud(system, user, api_key, cfg.ollama_model, cfg))
        if patch is not None:
            return patch
    else:
        log(
            "[FaultDoctor] Tier 2 (Cloud): no API key "
            "(--api-key, FDOC_API_KEY, or `faultdoctor --set-key KEY`).",
            cfg,
        )

    # Tier 3: static AST heuristic
    log("[FaultDoctor] Tier 3 (AST heuristic): attempting a deterministic patch...", cfg)
    heuristic_region = static_heuristic(fault, region, lines, tree)
    if heuristic_region is not None:
        return accept("Tier 3 (AST heuristic)", heuristic_region)
    log(f"[FaultDoctor] Tier 3 (AST heuristic): no rule applies to {fault.error_type}.", cfg)
    return None


# --------------------------------------------------------------------------- #
# 8. Diff rendering & self-healing loop
# --------------------------------------------------------------------------- #

def render_diff(path: str, old_lines: list[str], new_lines: list[str], cfg: Config) -> list[str]:
    name = display_path(path).replace("\\", "/")
    diff = difflib.unified_diff(
        old_lines, new_lines, fromfile="a/" + name, tofile="b/" + name, lineterm="", n=3
    )
    rendered = []
    for line in diff:
        if line.startswith("+++") or line.startswith("---"):
            rendered.append(color(line, BOLD, cfg))
        elif line.startswith("@@"):
            rendered.append(color(line, CYAN, cfg))
        elif line.startswith("+"):
            rendered.append(color(line, GREEN, cfg))
        elif line.startswith("-"):
            rendered.append(color(line, RED, cfg))
        else:
            rendered.append(line)
    return rendered


def confirm_patch(cfg: Config) -> bool:
    if cfg.auto:
        log("[FaultDoctor] Auto mode: applying patch without confirmation.", cfg)
        return True
    try:
        answer = input("Apply patch and re-run? [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def run_self_healing_loop(script: str, script_args: Sequence[str], args: argparse.Namespace) -> int:
    cfg = build_config(args)
    if os.name == "nt":
        os.system("")  # enables ANSI escape processing in the Windows 10+ console

    # --- Static pre-scan --------------------------------------------------- #
    if cfg.static_scan:
        try:
            with open(script, "r", encoding="utf-8") as handle:
                source = handle.read()
            findings = static_scan(source, script)
            if findings:
                log(color("[FaultDoctor] Static pre-scan complete.", CYAN, cfg), cfg)
                report_static(findings, cfg)
                log("", cfg)
        except OSError as exc:
            log(f"[FaultDoctor] Could not read {script} for static scan: {exc}", cfg)

    backed_up: set[str] = set()
    repairs = 0
    while True:
        code, stderr_text = run_monitored(script, script_args, cfg)
        if stderr_text:
            sys.stderr.write(stderr_text)
            if not stderr_text.endswith("\n"):
                sys.stderr.write("\n")
            sys.stderr.flush()

        if code == 0:
            if repairs:
                log(f"[FaultDoctor] Script now exits cleanly after {repairs} repair(s).", cfg)
            return 0

        fault = parse_traceback(stderr_text)
        if fault is None:
            log(f"[FaultDoctor] Exit code {code}, but no repairable Python traceback was found.", cfg)
            return code

        log("", cfg)
        log(f"[FaultDoctor] Crash detected: {fault.error_type}{': ' + fault.message if fault.message else ''}", cfg)
        log(f"[FaultDoctor] Location: {display_path(fault.path)}:{fault.line} (in {fault.func})", cfg)

        if repairs >= cfg.max_repairs:
            log(f"[FaultDoctor] Reached the limit of {cfg.max_repairs} repair attempts; giving up.", cfg)
            return code

        try:
            lines, eol, trailing = read_source(fault.path)
        except (OSError, UnicodeDecodeError) as exc:
            log(f"[FaultDoctor] Cannot read {display_path(fault.path)}: {exc}", cfg)
            return code
        if not lines:
            return code

        tree = parse_source(lines)
        if tree is None:
            log(f"[FaultDoctor] Source does not parse; falling back to a +/-{CONTEXT_RADIUS} line window.", cfg)
        region = locate_region(lines, tree, fault.line)
        if region.kind == "function":
            log(f"[FaultDoctor] Repair target: function '{region.name}' (lines {region.start}-{region.end}).", cfg)
        else:
            log(f"[FaultDoctor] Repair target: module-level lines {region.start}-{region.end}.", cfg)

        patch = generate_patch(fault, region, lines, tree, cfg)
        if patch is None:
            log("[FaultDoctor] No automatic fix could be generated.", cfg)
            return code

        new_full = lines[: region.start - 1] + patch.new_lines + lines[region.end :]
        diff_lines = render_diff(fault.path, lines, new_full, cfg)
        if not diff_lines:
            log("[FaultDoctor] The proposed patch changes nothing.", cfg)
            return code

        log("", cfg)
        log(f"[FaultDoctor] Proposed fix from {patch.label} (repair attempt {repairs + 1} of {cfg.max_repairs}):", cfg)
        for line in diff_lines:
            log(line, cfg)
        log("", cfg)

        if not confirm_patch(cfg):
            log("[FaultDoctor] Patch declined; leaving the file untouched.", cfg)
            return code

        try:
            if cfg.backup and fault.path not in backed_up:
                backup = Path(fault.path)
                backup = backup.with_name(backup.name + ".fdoc.bak")
                write_source(str(backup), lines, eol, trailing)
                backed_up.add(fault.path)
                log(f"[FaultDoctor] Original saved to {display_path(str(backup))}", cfg)
            write_source(fault.path, new_full, eol, trailing)
        except OSError as exc:
            log(f"[FaultDoctor] Could not write the patch: {exc}", cfg)
            return code

        repairs += 1
        log(f"[FaultDoctor] Patch applied. Re-running {display_path(script)} ...", cfg)
        log("", cfg)


# --------------------------------------------------------------------------- #
# 9. Library API
# --------------------------------------------------------------------------- #

def heal_source(
    source: str,
    error: Optional[str] = None,
    *,
    auto: bool = False,
    max_repairs: int = MAX_REPAIRS,
    run_static_scan: bool = True,
) -> str:
    """Attempt to fix a Python source string.

    Parameters
    ----------
    source:
        The Python source code to heal.
    error:
        Optional error description. If provided, Tier 3 heuristics can apply
        without running the code. Otherwise a static scan is performed.
    auto:
        If True, apply patches without prompting.
    max_repairs:
        Maximum number of repair attempts.
    run_static_scan:
        Run the static pre-scan before attempting repairs.

    Returns
    -------
    str
        The (possibly patched) source code.
    """
    lines = source.split("\n")
    tree = parse_source(lines)
    findings = static_scan(source, "<source>") if run_static_scan else []
    if findings:
        for f in findings:
            sys.stderr.write(f"[FaultDoctor] static [{f.kind}] line {f.line}: {f.message}\n")

    if error:
        error_type, _, message = error.partition(":")
        fault = Fault("<source>", 1, "<module>", error_type.strip(), message.strip())
        region = locate_region(lines, tree, 1)
        patch = generate_patch(fault, region, lines, tree, Config(auto=auto, max_repairs=max_repairs))
        if patch is not None:
            new_full = lines[: region.start - 1] + patch.new_lines + lines[region.end :]
            return "\n".join(new_full)
    return source


def heal_file(
    path: str,
    *,
    auto: bool = False,
    max_repairs: int = MAX_REPAIRS,
    static_scan: bool = True,
    backup: bool = True,
) -> int:
    """Heal a Python file in place by running it and repairing crashes.

    Returns the final exit code of the script (0 if clean).
    """
    class _Args:
        script = path
        script_args: list[str] = []
        model = None
        api_key = None
        yes = auto
        no_static = not static_scan
        no_backup = not backup
        max_repairs = max_repairs
        no_color = True
        verbose = False

    return run_self_healing_loop(path, [], _Args())


def is_healthy(source: str) -> tuple[bool, list[StaticFinding]]:
    """Check whether source parses and has no static findings."""
    try:
        ast.parse(source)
    except SyntaxError:
        return False, []
    return True, static_scan(source)


# --------------------------------------------------------------------------- #
# 10. CLI entry point
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> int:
    if os.name == "nt":
        os.system("")

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.set_key:
        try:
            save_api_key(args.set_key.strip())
        except OSError as exc:
            log(f"[FaultDoctor] Could not save the API key: {exc}")
            return 1
        log(f"[FaultDoctor] API key saved to {CONFIG_PATH}")
        if not args.script:
            return 0

    if not args.script:
        parser.print_usage(sys.stderr)
        return 2

    if not os.path.isfile(args.script):
        log(f"[FaultDoctor] Script not found: {args.script}")
        return 2

    try:
        return run_self_healing_loop(args.script, args.script_args, args)
    except KeyboardInterrupt:
        log("\n[FaultDoctor] Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
