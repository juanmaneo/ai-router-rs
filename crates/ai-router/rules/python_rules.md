# Python rules

Adds to `generic_rules.md`; wins over it for Python. Baseline: Python 3.12+,
PEP 8 (style) and PEP 257 (docstrings) are MANDATORY, enforced by tools, not by eye.

## 1. Done means verified
1. Minimum: `python3 -m py_compile file.py` (syntax only: a misspelled name still passes).
2. Full, every check clean before saying "done":
   - `ruff format --check .` (layout: indentation, spaces, blank lines, quotes, line breaks),
   - `ruff check .` (PEP 8 naming and layout, PEP 257, bugs, security, simplifications),
   - `mypy .` in strict mode (types),
   - the tests (`pytest`, or `python3 -m unittest` when the project has no pytest).
3. `ruff check --fix` / `ruff format` may fix the code; read what changed, then run every check again.
4. Never silence a finding with `# noqa` or `# type: ignore` without the rule code and a comment saying
   WHY (`# noqa: S603  -- argv is a fixed list, no shell`).

## 2. PEP 8, enforced
1. The configuration below goes in `pyproject.toml` when the project has none. A project that already
   configures ruff keeps its configuration; PEP 8 lets a team raise `line-length` up to 99, never beyond.
   ```toml
   [tool.ruff]
   line-length = 79

   [tool.ruff.lint]
   preview = true    # turns on the pycodestyle E1/E2/E3 whitespace and blank-line rules
   select = ["E", "W", "N", "D", "F", "B", "I", "UP", "SIM", "RET", "PTH", "BLE", "TRY", "S",
             "ANN", "PL", "RUF", "PERF", "ERA", "T20", "A", "C4", "FBT"]

   [tool.ruff.lint.pycodestyle]
   max-doc-length = 72    # PEP 8: docstrings and comments at 72

   [tool.ruff.lint.pydocstyle]
   convention = "pep257"

   [tool.ruff.lint.per-file-ignores]
   "tests/**" = ["S101", "D", "PLR2004"]

   [tool.mypy]
   strict = true
   ```
2. What it enforces, from PEP 8: 4-space indentation, no tabs; lines at 79 (code) and 72 (docstrings,
   comments); two blank lines around top-level definitions, one around methods; one import per line,
   grouped stdlib / third party / local, at the top of the file; spaces around operators and after commas,
   none inside brackets; two spaces before an inline comment; one statement per line.
3. Naming (PEP 8): `snake_case` functions, variables and modules; `CapWords` classes and exceptions
   (exceptions end in `Error`); `UPPER_CASE` module constants; `_leading_underscore` for non-public names.
   Never `l`, `O` or `I` as a name. Never a name that hides a builtin (`list`, `id`, `type`, `input`).
4. PEP 8 programming advice: `is` / `is not` for `None`; `isinstance()` instead of comparing types;
   `startswith()` / `endswith()` instead of slicing; empty sequences are falsy (`if not items:`);
   `def` instead of assigning a lambda to a name; `return` either always with a value or never.

## 3. Errors
1. Never a bare `except:`, never `except Exception: pass`. Catch the narrowest exception that can happen.
2. Never swallow: a caught exception is handled, or re-raised with context: `raise ConfigError(...) from
   err` keeps the cause chain. Only best-effort cleanup may ignore one, with a comment saying WHY.
3. One exception hierarchy per package (`class AppError(Exception)`, subclasses per failure). Never
   return `None`, `False` or an error string in place of raising.
4. `try` blocks hold only the line that can fail; the rest goes in `else`.
5. `with` for every resource (files, locks, connections, temp dirs). No `open()` outside a `with`.
6. `assert` is for tests and impossible states only: `python -O` removes it, so never use it to validate.
7. Error text only at the edges (CLI message, HTTP response, log line).

## 4. Types and data
1. Type hints on every function signature (`mypy --strict` passes). `Any` only at a boundary that really
   is untyped (raw JSON), converted to typed data right there.
2. `@dataclass(frozen=True, slots=True)` or `NamedTuple` for records, `Enum` for closed sets of values,
   instead of dicts with string keys or bool flags.
3. Keyword-only arguments (`*,`) for flags and for any function with more than three parameters.
4. No mutable default arguments (`def f(items=[])`): use `None` and create the value inside.
5. No shadowing: never rebind a name to a different meaning, never reuse a loop variable after the loop,
   never reassign a parameter. Ruff catches part of it (`A`, `PLW2901`, `F811`); the rest is on you.

## 5. Standard library first
1. `pathlib.Path` for paths, not `os.path` string juggling.
2. `subprocess.run([...], check=True)` with an argument list: NEVER `shell=True` with built strings.
3. `logging` for diagnostics, not `print` (`print` only for a CLI's real output).
4. `json`, `tomllib`, `csv`, `argparse`, `itertools`, `functools` before any dependency.
5. Comprehensions and generators over manual loops that build lists, as long as they stay readable.

## 6. Security
1. No `eval`, `exec`, `pickle` of untrusted data, `yaml.load` (use `yaml.safe_load`).
2. SQL through parameterized queries only (see `sql_rules.md`).
3. Secrets from the environment, never in source or in logs.

## 7. Tests
1. Tests in `tests/`, through the public API, never `_private` functions.
2. Fake what lies below the API (temp dirs with `tmp_path`, a local test server, environment of a
   spawned process), never a test-only parameter in production code.
3. One behaviour per test; the assertion message says what should have happened.

## 8. Packaging and environment
1. Project metadata, dependencies and tool settings in `pyproject.toml` (one file, DRY).
2. Never `pip install` into the system Python: use a virtualenv (`python3 -m venv .venv`), `uv` or `pipx`.
3. Scripts start with `if __name__ == "__main__":` calling a `main()` that returns an exit code.
4. Plain `.py` files only: no Jupyter/IPython notebooks or magics (`!cmd`, `%pip`, `%%time`). Shell commands
   go in their own `sh` block (see `shell_rules.md`).
