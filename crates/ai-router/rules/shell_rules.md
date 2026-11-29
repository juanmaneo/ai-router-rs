# Shell script rules

Adds to `generic_rules.md`; wins over it for shell scripts. Baseline: portable POSIX `sh`. Never assume
bash, zsh or any other shell: the user's login shell may be bash, zsh, tcsh, fish or something rarer, and a
`#!/bin/sh` script that uses only POSIX features runs the same under all of them. This file avoids writing
the dollar sign itself, so expansions are described in words: "quoted expansion" means the variable or
command substitution inside double quotes.

## 1. Done means verified
1. Minimum: `dash -n script.sh`, `bash -n script.sh` and `zsh -f -n script.sh` all pass (syntax only;
   `-f` keeps zsh from reading startup files). `dash` is the strict one: `/bin/sh` is bash on many
   systems, and bash accepts its own extensions even in POSIX mode. bash and zsh are the shells most users
   run the script from.
2. Full: `shellcheck -s sh -o all script.sh`, every warning treated as an error (the `SC3xxx` findings,
   "In POSIX sh, ... is undefined", are the non-portable constructs), and `shfmt -d -p -i 4 -ci script.sh`
   showing no diff (or the project's shfmt flags, keeping `-p`).
3. Run the script on a scratch directory or a dry-run mode before calling it done, when it has effects.
4. Never silence a shellcheck finding (`# shellcheck disable=SC...`) without a comment saying WHY.

## 2. Shape of a script
1. First line `#!/bin/sh`, second `set -eu`. No `pipefail`: not every `sh` has it, so a pipeline whose
   left side can fail is split into steps whose exit codes are checked.
2. Constants at the top as `readonly`; the work in functions; a `main` function called with the script's
   arguments forwarded as a quoted expansion (the "at-sign" form, never the "star" form).
3. POSIX has no `local`: a function whose variables must not leak gets a subshell body (`f() ( ... )`
   instead of `f() { ... }`); otherwise its variable names carry the function's name as a prefix. Never
   reuse a global name for a function variable (no shadowing).
4. Usage message on `-h` / `--help` and on wrong arguments, printed to stderr, exit code 2.
5. A script that grows beyond ~100 lines, or needs data structures, JSON, math or real error handling,
   becomes a Python script (see `python_rules.md`) or a Rust binary.

## 3. Portability: forbidden constructs and their POSIX form
1. `[[ ... ]]` -> `[ ... ]`, with `=` (never `==`) and every operand quoted; `=~` -> `case` or `grep -E`.
2. Arrays -> the positional parameters (`set -- a b c`, then the quoted at-sign expansion), or a Python
   script. No space-separated strings standing in for lists.
3. `(( ... ))` and `let` -> arithmetic expansion (the dollar-double-parenthesis form).
4. `function name` -> `name()`; `source` -> `.`; `which` and `type -p` -> `command -v`.
5. `&>` -> `> file 2>&1`; here-strings and process substitution -> a pipe, a here-document or a temp file.
6. Bash parameter tricks (lower/upper-casing, substring offsets, pattern replacement) -> `tr`, `cut`,
   `sed`, or the POSIX prefix/suffix removal forms (`#`, `##`, `%`, `%%`).
7. Brace ranges (`{1..5}`), `select`, `pushd`/`popd`, `read -p`, `read -d`, `echo -e` / `echo -n`,
   random-number and seconds variables: not POSIX, never used.

## 4. Quoting and expansions
1. Quote every variable expansion and command substitution, always; unquoted only where word splitting is
   the intent, with a comment saying WHY.
2. Command substitution with the parenthesis form, never backticks.
3. `printf '%s\n'` instead of `echo` for data (echo differs between shells on `-n`, `-e` and backslashes).
4. Put `--` before file names that come from variables (`cp -- "src" "dst"`) so a leading dash is not read
   as an option.
5. No `<placeholder>` in a command or script: `<` and `>` are redirections in every shell. Put the value in
   a variable set at the top (`readonly PACKAGE=nginx`) and use its quoted expansion.

## 5. Errors
1. `set -e` is a safety net, not error handling: it does not fire inside `if`, `&&`, `||` or `!`. Check
   commands whose failure matters explicitly and say what failed.
2. Error messages go to stderr (`>&2`) with the script name and what failed; exit non-zero.
3. Never `|| true` or `2>/dev/null` to hide a failure. Only best-effort cleanup may, with a comment saying
   WHY.
4. `cd dir || exit 1` style checks for every `cd`, or work with absolute paths.
5. Check required tools up front with `command -v tool >/dev/null || { error; exit 1; }`.

## 6. Files and safety
1. Never parse `ls`; use globs, or `find ... -exec cmd {} +` (no `-print0` / `read -d` pairs: not POSIX).
2. `read -r` always; `IFS=` when leading spaces matter.
3. Temporary files with `mktemp` (or `mktemp -d`; not POSIX but present on Linux, the BSDs and macOS) and a
   `trap` on `EXIT`. A script removes only the temp files it created itself, never anything else.
4. No `eval`, no `sudo` inside scripts, no `curl | sh`.
5. Destructive commands (`rm`, `mv` over existing files, `dd`, `truncate`) never take a path built from an
   unchecked variable; prefer copying and leaving removal to the user.
6. Secrets come from the environment or a file with restricted permissions, never from the command line
   (visible in `ps`) and never echoed.

## 7. Commands typed at a prompt
1. Interactive shells disagree even on basics: tcsh and csh reject `export NAME=value`, `NAME=value cmd`
   and `2>&1`; fish has its own syntax. Commands meant to be typed stay single simple commands (a program
   and its arguments).
2. Anything more (variables, pipes with redirections, loops, conditions) is given as a `#!/bin/sh` script
   run with `sh script.sh`, never as a bash- or zsh-only one-liner.

## 8. Tests
1. A script with logic is tested by running it on fixture directories and checking its output and exit
   code (with `bats` when the project has it).
2. Fake below the script: a scratch directory, a fake tool earlier in `PATH`, the environment of the run;
   never a test-only flag in the script.
