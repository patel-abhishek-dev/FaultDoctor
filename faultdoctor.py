#!/usr/bin/env python3
"""FaultDoctor: a zero-dependency, self-healing runtime for Python scripts.

Pipeline:
    1. Run the target script under subprocess supervision (stdout streamed live).
    2. On a non-zero exit, parse the traceback and locate the last user-code frame.
    3. Use the ast module to slice out the enclosing function (or a +/-5 line window).
    4. Ask a 3-tier router for a fix:
         Tier 1: local Ollama   Tier 2: Groq / OpenAI   Tier 3: static AST heuristics
    5. Show a colored unified diff, ask for confirmation, patch the file, re-run
       (up to 3 repair attempts).
"""

import argparse
import ast
import difflib
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

__version__ = "0.1.0"

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

CONFIG_PATH = Path.home() / ".faultdoctor.json"

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_PING_TIMEOUT = 2
OLLAMA_GENERATE_TIMEOUT = 300
PREFERRED_OLLAMA_MODEL = "qwen3.5:4b"
OLLAMA_MODEL_KEYWORDS = ("qwen", "coder", "llama")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
CLOUD_TIMEOUT = 60

MAX_REPAIRS = 3
CONTEXT_RADIUS = 5

GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

FRAME_RE = re.compile(
    r'^\s*File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>.+?))?\s*$',
    re.MULTILINE,
)
CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #


def log(message=""):
    """Write a FaultDoctor diagnostic to stderr (stdout belongs to the script)."""
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def emit(text):
    """Write script output to stdout, surviving unencodable characters."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    sys.stdout.flush()


def display_path(path):
    try:
        return os.path.relpath(path)
    except ValueError:
        return path


class Fault:
    """A parsed crash: where it happened and what the interpreter said."""

    def __init__(self, path, line, func, error_type, message):
        self.path = path
        self.line = line
        self.func = func
        self.error_type = error_type
        self.message = message


class Region:
    """A 1-indexed, inclusive slice of the source file chosen for repair."""

    def __init__(self, start, end, kind, name, lines):
        self.start = start
        self.end = end
        self.kind = kind  # "function" or "module"
        self.name = name
        self.lines = lines


class Patch:
    def __init__(self, label, new_lines):
        self.label = label
        self.new_lines = new_lines


# --------------------------------------------------------------------------- #
# 1. CLI arguments & settings
# --------------------------------------------------------------------------- #


def build_parser():
    parser = argparse.ArgumentParser(
        prog="faultdoctor",
        description="Run a Python script; if it crashes, diagnose and patch it.",
        epilog="Aliases: fdoc. Everything after the script name is forwarded to the script.",
    )
    parser.add_argument("script", nargs="?", help="Python script to run and monitor.")
    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the target script.",
    )
    parser.add_argument(
        "--set-key",
        metavar="KEY",
        help="Save an API key (Groq 'gsk_...' or OpenAI) to ~/.faultdoctor.json.",
    )
    parser.add_argument(
        "--model",
        metavar="MODEL",
        help="Explicit model override (Ollama tag or cloud model name).",
    )
    parser.add_argument(
        "--api-key",
        metavar="KEY",
        help="API key for this run (overrides FDOC_API_KEY and the saved key).",
    )
    return parser


def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_api_key(key):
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


def resolve_api_key(args):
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


# --------------------------------------------------------------------------- #
# 2. Monitored execution
# --------------------------------------------------------------------------- #


def _drain_stream(stream, sink):
    for chunk in iter(stream.readline, ""):
        sink.append(chunk)
    stream.close()


def run_monitored(script, script_args):
    """Run the script, stream stdout live, capture stderr. Returns (code, stderr)."""
    command = [sys.executable or "python3", "-u", script] + list(script_args)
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
    captured = []
    # stderr is drained on a thread so a chatty child can never deadlock on a full pipe.
    reader = threading.Thread(target=_drain_stream, args=(process.stderr, captured))
    reader.daemon = True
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


def is_user_code(path):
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


def parse_traceback(stderr_text):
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
    for text in block_lines[last_frame_index + 1:]:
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


def read_source(path):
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


def write_source(path, lines, eol, trailing):
    text = eol.join(lines) + (eol if trailing else "")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def parse_source(lines):
    try:
        return ast.parse("\n".join(lines) + "\n")
    except (SyntaxError, ValueError):
        return None


class EnclosingFunctionFinder(ast.NodeVisitor):
    """Finds the innermost FunctionDef / AsyncFunctionDef containing a line."""

    def __init__(self, line):
        self.line = line
        self.best = None

    def _consider(self, node):
        first = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
        if first <= self.line <= node.end_lineno:
            self.best = node  # nested visits happen later, so the innermost wins
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self._consider(node)

    def visit_AsyncFunctionDef(self, node):
        self._consider(node)


def locate_region(lines, tree, line):
    total = len(lines)
    line = min(max(line, 1), max(total, 1))
    if tree is not None:
        finder = EnclosingFunctionFinder(line)
        finder.visit(tree)
        node = finder.best
        if node is not None:
            start = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
            end = node.end_lineno
            return Region(start, end, "function", node.name, lines[start - 1:end])
    start = max(1, line - CONTEXT_RADIUS)
    end = min(total, line + CONTEXT_RADIUS)
    return Region(start, end, "module", None, lines[start - 1:end])


# --------------------------------------------------------------------------- #
# 5. Hardened prompt & code extraction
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
    "the crash and keep behaviour identical for inputs that did not crash."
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


def build_prompts(fault, region, snippet, relative_line):
    where = (
        "inside function `%s`" % region.name
        if region.kind == "function"
        else "in module-level code"
    )
    error = "%s: %s" % (fault.error_type, fault.message) if fault.message else fault.error_type
    task = TASK_TEMPLATE.format(error=error, line=relative_line, where=where, snippet=snippet)
    return SYSTEM_PROMPT, FEW_SHOT_EXAMPLES + "\n" + task


def extract_code(text):
    """Pull the first fenced code block out of a model reply."""
    cleaned = THINK_RE.sub("", text or "").replace("\r\n", "\n")
    match = CODE_FENCE_RE.search(cleaned)
    if not match:
        return None
    code = match.group(1)
    return code if code.strip() else None


def common_margin(lines):
    margins = [line[: len(line) - len(line.lstrip())] for line in lines if line.strip()]
    return os.path.commonprefix(margins) if margins else ""


def dedent_lines(lines):
    margin = common_margin(lines)
    return [line[len(margin):] if line.strip() else "" for line in lines], margin


def count_blank_edges(lines):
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
# 4. The 3-tier AI router
# --------------------------------------------------------------------------- #


def pick_ollama_model(names, override):
    if override:
        return override
    if PREFERRED_OLLAMA_MODEL in names:
        return PREFERRED_OLLAMA_MODEL
    for keyword in OLLAMA_MODEL_KEYWORDS:
        for name in names:
            if keyword in name.lower():
                return name
    return names[0]


def call_ollama(system, user, override):
    """Tier 1: local Ollama. Returns the raw reply text, or None to fall through."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(OLLAMA_TAGS_URL, timeout=OLLAMA_PING_TIMEOUT) as response:
            tags = json.loads(response.read().decode("utf-8"))
    except Exception:
        log("[FaultDoctor] Tier 1 (Ollama): offline.")
        return None

    models = tags.get("models", []) if isinstance(tags, dict) else []
    names = []
    for entry in models:
        if isinstance(entry, dict):
            name = entry.get("name") or entry.get("model")
            if name:
                names.append(name)
    if not names and not override:
        log("[FaultDoctor] Tier 1 (Ollama): online but no models are installed.")
        return None

    model = pick_ollama_model(names, override)
    log("[FaultDoctor] Tier 1 (Ollama): using model '%s'..." % model)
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
        log("[FaultDoctor] Tier 1 (Ollama): HTTP %s - %s" % (exc.code, detail))
    except Exception as exc:
        log("[FaultDoctor] Tier 1 (Ollama): request failed (%s)." % exc)
    return None


def call_cloud(system, user, api_key, override):
    """Tier 2: Groq (keys starting with 'gsk_') or OpenAI. Returns raw text or None."""
    if api_key.startswith("gsk_"):
        url, provider, default_model = GROQ_URL, "Groq", GROQ_DEFAULT_MODEL
    else:
        url, provider, default_model = OPENAI_URL, "OpenAI", OPENAI_DEFAULT_MODEL
    model = override or default_model
    log("[FaultDoctor] Tier 2 (%s): sending the code snippet to model '%s'..." % (provider, model))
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
            "User-Agent": "faultdoctor/" + __version__,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=CLOUD_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        log("[FaultDoctor] Tier 2 (%s): HTTP %s - %s" % (provider, exc.code, detail))
    except Exception as exc:
        log("[FaultDoctor] Tier 2 (%s): request failed (%s)." % (provider, exc))
    return None


# ----- Tier 3: deterministic AST heuristics --------------------------------- #

_DIV_OPS = (ast.Div, ast.FloorDiv, ast.Mod)
_SIMPLE_EXPR = (ast.Name, ast.Attribute, ast.Call, ast.Subscript, ast.Constant)
_SIMPLE_BASE = (ast.Name, ast.Attribute, ast.Subscript, ast.Call)
_MISSING = object()


def _node_text(raw, node):
    """Source text of a node; AST column offsets are UTF-8 byte offsets."""
    return raw[node.col_offset:node.end_col_offset].decode("utf-8")


def _is_nonzero_number(node):
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value != 0
    )


def _select_disjoint(nodes):
    """Pick non-overlapping nodes, preferring inner/right-most ones first."""
    chosen = []
    for node in sorted(nodes, key=lambda item: (-item.col_offset, item.end_col_offset)):
        if all(
            node.end_col_offset <= other.col_offset or node.col_offset >= other.end_col_offset
            for other in chosen
        ):
            chosen.append(node)
    return chosen


def _splice(raw, edits):
    for start, end, text in sorted(edits, key=lambda edit: edit[0], reverse=True):
        raw = raw[:start] + text.encode("utf-8") + raw[end:]
    return raw


def _subscript_key(node):
    key = node.slice
    if type(key).__name__ == "Index":  # Python 3.8 wraps subscripts in ast.Index
        key = key.value
    return key


def _heal_zero_division(tree, lineno, text):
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
            edits.append(
                (node.col_offset, node.end_col_offset, "(" + whole + " if " + divisor + " else 0)")
            )
        return [_splice(raw, edits).decode("utf-8")]

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, _DIV_OPS)
            and node.lineno == lineno
            and node.end_lineno == lineno
            and not _is_nonzero_number(node.value)
        ):
            prefix = raw[:node.col_offset].decode("utf-8")
            if prefix.strip():
                return None
            statement = _node_text(raw, node)
            suffix = raw[node.end_col_offset:].decode("utf-8")
            divisor = _node_text(raw, node.value)
            if not isinstance(node.value, _SIMPLE_EXPR):
                divisor = "(" + divisor + ")"
            unit = "\t" if "\t" in prefix else "    "
            return [prefix + "if " + divisor + ":", prefix + unit + statement + suffix]
    return None


def _heal_key_error(tree, lineno, text, message):
    """Rewrite risky d[key] reads on the crash line into d.get(key)."""
    raw = text.encode("utf-8")
    try:
        missing = ast.literal_eval(message.strip())
    except Exception:
        missing = _MISSING

    def constant_matches(key):
        return (
            isinstance(key, ast.Constant)
            and missing is not _MISSING
            and type(key.value) is type(missing)
            and key.value == missing
        )

    # Counter-style statements: d[k] += 1  ->  d[k] = d.get(k, 0) + 1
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
            if type(key).__name__ in ("Slice", "ExtSlice", "Tuple", "Starred"):
                continue
            if isinstance(key, ast.Constant) and not constant_matches(key) and missing is not _MISSING:
                continue
            prefix = raw[:node.col_offset].decode("utf-8")
            if prefix.strip():
                continue
            suffix = raw[node.end_col_offset:].decode("utf-8")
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

    subscripts = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and node.lineno == lineno
            and node.end_lineno == lineno
        ):
            key = _subscript_key(node)
            if type(key).__name__ in ("Slice", "ExtSlice", "Tuple", "Starred"):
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
        edits.append((node.col_offset, node.end_col_offset, base + ".get(" + key_text + ")"))
    return [_splice(raw, edits).decode("utf-8")]


def static_heuristic(fault, region, lines, tree):
    """Tier 3: deterministic patches for ZeroDivisionError and KeyError."""
    if tree is None or not (1 <= fault.line <= len(lines)):
        return None
    error_type = fault.error_type.rsplit(".", 1)[-1]
    text = lines[fault.line - 1]
    if error_type == "ZeroDivisionError":
        replacement = _heal_zero_division(tree, fault.line, text)
    elif error_type == "KeyError":
        replacement = _heal_key_error(tree, fault.line, text, fault.message)
    else:
        return None
    if replacement is None:
        return None
    index = fault.line - region.start
    new_region = list(region.lines)
    new_region[index:index + 1] = replacement
    return new_region


# ----- Router ---------------------------------------------------------------- #


def generate_patch(fault, region, lines, tree, args):
    """Walk Tier 1 -> Tier 2 -> Tier 3 and return the first valid Patch."""
    original = region.lines
    lead, trail = count_blank_edges(original)
    core = original[lead:len(original) - trail]
    if not core:
        return None
    dedented, margin = dedent_lines(core)
    snippet = "\n".join(dedented)
    relative_line = max(1, fault.line - region.start - lead + 1)
    system, user = build_prompts(fault, region, snippet, relative_line)
    original_parsed = tree is not None

    def accept(label, new_region):
        if new_region == original:
            log("[FaultDoctor] %s: proposed no change; trying the next tier." % label)
            return None
        candidate = lines[:region.start - 1] + new_region + lines[region.end:]
        if original_parsed and parse_source(candidate) is None:
            log("[FaultDoctor] %s: proposal would introduce a syntax error; rejected." % label)
            return None
        return Patch(label, new_region)

    def from_model(label, raw_reply):
        if raw_reply is None:
            return None
        code = extract_code(raw_reply)
        if code is None:
            log("[FaultDoctor] %s: reply contained no ```python block; rejected." % label)
            return None
        model_lines = [line.rstrip("\r") for line in code.split("\n")]
        model_lead, model_trail = count_blank_edges(model_lines)
        model_core = model_lines[model_lead:len(model_lines) - model_trail]
        model_dedented, _ = dedent_lines(model_core)
        reindented = [margin + line if line.strip() else "" for line in model_dedented]
        new_region = original[:lead] + reindented + original[len(original) - trail:]
        return accept(label, new_region)

    patch = from_model("Tier 1 (Ollama)", call_ollama(system, user, args.model))
    if patch is not None:
        return patch

    api_key = resolve_api_key(args)
    if api_key:
        patch = from_model("Tier 2 (Cloud)", call_cloud(system, user, api_key, args.model))
        if patch is not None:
            return patch
    else:
        log(
            "[FaultDoctor] Tier 2 (Cloud): no API key "
            "(--api-key, FDOC_API_KEY, or `faultdoctor --set-key KEY`)."
        )

    log("[FaultDoctor] Tier 3 (AST heuristic): attempting a deterministic patch...")
    heuristic_region = static_heuristic(fault, region, lines, tree)
    if heuristic_region is not None:
        return accept("Tier 3 (AST heuristic)", heuristic_region)
    log("[FaultDoctor] Tier 3 (AST heuristic): no rule applies to %s." % fault.error_type)
    return None


# --------------------------------------------------------------------------- #
# 6. Diff rendering & the self-healing loop
# --------------------------------------------------------------------------- #


def render_diff(path, old_lines, new_lines):
    name = display_path(path).replace("\\", "/")
    diff = difflib.unified_diff(
        old_lines, new_lines, fromfile="a/" + name, tofile="b/" + name, lineterm="", n=3
    )
    rendered = []
    for line in diff:
        if line.startswith("+++") or line.startswith("---"):
            rendered.append(BOLD + line + RESET)
        elif line.startswith("@@"):
            rendered.append(CYAN + line + RESET)
        elif line.startswith("+"):
            rendered.append(GREEN + line + RESET)
        elif line.startswith("-"):
            rendered.append(RED + line + RESET)
        else:
            rendered.append(line)
    return rendered


def confirm_patch():
    try:
        answer = input("Apply patch and re-run? [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def run_self_healing_loop(script, script_args, args):
    backed_up = set()
    repairs = 0
    while True:
        code, stderr_text = run_monitored(script, script_args)
        if stderr_text:
            sys.stderr.write(stderr_text)
            if not stderr_text.endswith("\n"):
                sys.stderr.write("\n")
            sys.stderr.flush()

        if code == 0:
            if repairs:
                log("[FaultDoctor] Script now exits cleanly after %d repair(s)." % repairs)
            return 0

        fault = parse_traceback(stderr_text)
        if fault is None:
            log("[FaultDoctor] Exit code %s, but no repairable Python traceback was found." % code)
            return code

        log("")
        log("[FaultDoctor] Crash detected: %s%s" % (
            fault.error_type, (": " + fault.message) if fault.message else ""))
        log("[FaultDoctor] Location: %s:%d (in %s)" % (
            display_path(fault.path), fault.line, fault.func))

        if repairs >= MAX_REPAIRS:
            log("[FaultDoctor] Reached the limit of %d repair attempts; giving up." % MAX_REPAIRS)
            return code

        try:
            lines, eol, trailing = read_source(fault.path)
        except (OSError, UnicodeDecodeError) as exc:
            log("[FaultDoctor] Cannot read %s: %s" % (display_path(fault.path), exc))
            return code
        if not lines:
            return code

        tree = parse_source(lines)
        if tree is None:
            log("[FaultDoctor] Source does not parse; falling back to a +/-%d line window." % CONTEXT_RADIUS)
        region = locate_region(lines, tree, fault.line)
        if region.kind == "function":
            log("[FaultDoctor] Repair target: function '%s' (lines %d-%d)." % (
                region.name, region.start, region.end))
        else:
            log("[FaultDoctor] Repair target: module-level lines %d-%d." % (region.start, region.end))

        patch = generate_patch(fault, region, lines, tree, args)
        if patch is None:
            log("[FaultDoctor] No automatic fix could be generated.")
            return code

        new_full = lines[:region.start - 1] + patch.new_lines + lines[region.end:]
        diff_lines = render_diff(fault.path, lines, new_full)
        if not diff_lines:
            log("[FaultDoctor] The proposed patch changes nothing.")
            return code

        log("")
        log("[FaultDoctor] Proposed fix from %s (repair attempt %d of %d):" % (
            patch.label, repairs + 1, MAX_REPAIRS))
        for line in diff_lines:
            log(line)
        log("")

        if not confirm_patch():
            log("[FaultDoctor] Patch declined; leaving the file untouched.")
            return code

        try:
            if fault.path not in backed_up:
                backup = Path(fault.path)
                backup = backup.with_name(backup.name + ".fdoc.bak")
                write_source(str(backup), lines, eol, trailing)
                backed_up.add(fault.path)
                log("[FaultDoctor] Original saved to %s" % display_path(str(backup)))
            write_source(fault.path, new_full, eol, trailing)
        except OSError as exc:
            log("[FaultDoctor] Could not write the patch: %s" % exc)
            return code

        repairs += 1
        log("[FaultDoctor] Patch applied. Re-running %s ..." % display_path(script))
        log("")


def main(argv=None):
    if os.name == "nt":
        os.system("")  # enables ANSI escape processing in the Windows 10+ console

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.set_key:
        try:
            save_api_key(args.set_key.strip())
        except OSError as exc:
            log("[FaultDoctor] Could not save the API key: %s" % exc)
            return 1
        log("[FaultDoctor] API key saved to %s" % CONFIG_PATH)
        if not args.script:
            return 0

    if not args.script:
        parser.print_usage(sys.stderr)
        return 2

    if not os.path.isfile(args.script):
        log("[FaultDoctor] Script not found: %s" % args.script)
        return 2

    try:
        return run_self_healing_loop(args.script, args.script_args, args)
    except KeyboardInterrupt:
        log("\n[FaultDoctor] Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())