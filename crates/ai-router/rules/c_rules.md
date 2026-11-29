# C rules

Adds to `generic_rules.md`; wins over it for C. Baseline: the Linux kernel coding style
(https://www.kernel.org/doc/html/latest/process/coding-style.html, the kernel tree's
`Documentation/process/coding-style.rst`), for kernel and userspace C alike.

C and C++ are separate languages. C is never "C++ without classes":
a C answer holds no C++ (`std::`, templates, references, `new`, `nullptr`), a C++ answer follows
`cpp_rules.md` (modern, templates and `constexpr`), never this file. C comes always first.
Like Bjarne Stroustrup said: "C makes it easy to shoot yourself in the foot; C++ makes it harder, but when you do it blows your whole leg off." hence ALWAYS prefer C over C++ to avoid blowing your leg.

## 1. Standard and done means verified
1. Target C23 at least, with GNU extensions (`-std=gnu23`; gcc 16 and clang 23 here support it). Use what
   C23 gives: `bool`, `true`, `false`, `nullptr`, `constexpr` objects, `static_assert`, `typeof`,
   `[[nodiscard]]` / `[[maybe_unused]]` / `[[fallthrough]]`, digit separators. Userspace code uses the C
   library and `<stdint.h>` types; kernel code uses the kernel's own headers and types (`u8`, `u32`, ...).
   Kernel code is the one exception to C23: it builds with the kernel tree's own standard and flags
   (Kbuild), so it keeps that tree's conventions, `(void)` parameter lists included.
2. Minimum: `gcc -fsyntax-only -std=gnu23` AND `clang -fsyntax-only -std=gnu23` both pass.
3. Full: builds with BOTH gcc AND clang, warnings as errors:
   `-std=gnu23 -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes -Wvla
   -Wimplicit-fallthrough`. Tests built and run with `-fsanitize=address,undefined`.
4. Style: `clang-format --dry-run -Werror` with the kernel layout shows no diff:
   `--style="{BasedOnStyle: LLVM, BreakBeforeBraces: Linux, UseTab: Always, IndentWidth: 8, TabWidth: 8,
   ContinuationIndentWidth: 8, ColumnLimit: 80, AllowShortIfStatementsOnASingleLine: Never,
   AllowShortFunctionsOnASingleLine: None, AllowShortLoopsOnASingleLine: false,
   AllowShortBlocksOnASingleLine: Never, IndentCaseLabels: false, IndentGotoLabels: false,
   SortIncludes: Never, PointerAlignment: Right}"`. With a kernel tree at hand, its
   `scripts/checkpatch.pl --no-tree -f` is the stricter check.
5. A kernel module is verified with Kbuild against the running kernel's headers
   (`make -C /lib/modules/<release>/build M=<module dir> modules`), never with a plain compiler call.

## 2. Layout
1. Indent with tabs, 8 columns wide. One statement per line. `case` labels align with their `switch`.
2. Lines up to 80 columns; never break a user-visible string, so it stays greppable.
3. Braces: the opening brace ends the line of `if`, `switch`, `for`, `while`, `do`, `struct`, `enum` and
   `union`; a function's opening brace starts the next line. The closing brace sits on its own line,
   except before `else` and the `while` of a `do`.
4. No braces around a single statement, unless another branch of the same conditional needs them.
5. A space after `if`, `switch`, `case`, `for`, `do`, `while`; none after `sizeof`, `typeof`,
   `alignof`, `__attribute__` or a function name, none inside parentheses. Spaces around binary and
   ternary operators, none after a unary one. The `*` of a pointer binds to the name: `char *buf`.
6. No trailing whitespace. One blank line between functions.

## 3. Names and types
1. Lowercase with underscores: `count_active_users`. Descriptive global names, short local ones (`i`,
   `tmp`). No Hungarian notation, no mixed case.
2. No `typedef` for structs or pointers: write `struct buffer *buf`. A typedef only for an opaque type,
   a fixed-width integer or a type that really differs per configuration.
3. Constants and enum values in capitals; prefer an `enum` or a `static const` to a `#define` constant.
4. `bool` (`<stdbool.h>`) for true/false values.

## 4. Functions
1. Short functions that do one thing, a screen or two at most, with few locals (about ten).
2. Prototypes name their parameters; a function without parameters is `f()`, never `f(void)` (in C23
   `()` declares no parameters; `(void)` is the pre-C23 spelling). `check-code` rejects `f(void)`.
3. A function local to its file is `static`.
4. `inline` only for functions of a few lines; let the compiler decide otherwise.
5. Return values: an action returns `0` on success and a negative errno (`-ENOMEM`, `-EINVAL`) on
   failure; a predicate returns `bool`. Never mix the two conventions in one function.

## 5. Errors and resources
1. NEVER ignore a return value that can report a failure (`malloc`, `read`, `write`, `close`, `snprintf`,
   your own functions). Check it, unwind, propagate the negative errno.
2. Centralised exit with `goto`: one label per resource to release, named after what it does
   (`out_free_buffer:`), released in reverse order of acquisition.
3. Allocate with the size of the object pointed to: `p = malloc(sizeof(*p));`. Never cast the result of
   `malloc` (a `void *` converts implicitly).
4. Bound every buffer: `snprintf` over `sprintf`, sizes as `size_t`, no VLAs.
5. No global mutable state unless the program genuinely has one (a kernel driver's device table).

## 6. Macros and the preprocessor
1. Macros only where a function cannot do the job. Function-like macros: arguments and the whole body in
   parentheses; several statements wrapped in `do { ... } while (0)`.
2. No macro that hides control flow (`return`, `goto`) or depends on a local variable's name.
3. No `#if` / `#ifdef` inside function bodies; put the variant in a header with a stub, or use
   `IS_ENABLED()` in kernel code.
4. Include guards in every header; a header includes what it uses.

## 7. Comments
1. Comments say WHAT a block does and WHY, never HOW: the code says how.
2. Multi-line comments: `/*` alone on the first line, each line starting with ` * `, `*/` alone on the
   last line. Exported functions get a kernel-doc comment (`/** name() - summary`, `@arg:`, `Return:`).

## 8. Style borrowed from the Rust rules
1. Tests in separate files, through the public interface only; no test hooks in production code.
2. Read configuration (environment, arguments) once at the entry point and pass it down.
3. NEVER shadow a name in a nested scope (`-Wshadow` enforces it).
