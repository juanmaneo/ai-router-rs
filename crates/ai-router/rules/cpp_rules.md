# C++ rules

Adds to `generic_rules.md`; wins over it for C++. Main inspiration: the C++ Core Guidelines
(https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines); the ids in brackets point to them.

## 1. Standard and done means verified
1. `constexpr`-oriented C++, never older than C++17. Target C++26 (gcc 16 and clang 23 here support it);
   fall back to C++23, then C++20, only when the toolchain lacks the newer one, and say which one the code
   needs. No compiler extensions (`-std=c++26`, not gnu++26).
2. C++ is harder to validate than Rust: the code MUST compile with BOTH gcc AND clang, warnings as errors:
   `-std=c++26 -Wall -Wextra -Wpedantic -Werror -Wshadow -Wconversion -Wsign-conversion
   -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual -Wnull-dereference -Wimplicit-fallthrough`.
   A proposal that fails on either compiler is not done.
3. Full: `clang-tidy` with `cppcoreguidelines-*`, `bugprone-*`, `modernize-*`, `performance-*` checks;
   tests built and run with `-fsanitize=address,undefined` (and `thread` for concurrent code);
   `clang-format` with the project's style.
4. Compiling proves little about undefined behaviour: the sanitizers and the tests are part of "done".

## 2. Resources and ownership [R]
1. RAII for every resource: memory, files, locks, sockets, handles [R.1, E.6].
2. NEVER call `new` / `delete` (or `malloc` / `free`) directly [R.11]. Use `std::make_unique` [R.23];
   `std::make_shared` only when ownership is really shared [R.21, R.22].
3. For non-owning access to an object that must exist, ALWAYS prefer `T&` / `const T&` over a raw
   pointer. Use `std::optional<std::reference_wrapper<T>>` when an optional reference is needed.
   Reserve raw pointers for genuine pointer arithmetic or C interop; prefer spans, ranges, and references
   everywhere else. Pointer arithmetic should be exceptional, not routine (roughly 1% of C++ code).
   If a design depends pervasively on raw pointers and manual pointer manipulation, use proper C++
   abstractions—or choose plain C deliberately instead of writing C++ in a C-like style.
4. Heap ownership belongs in `std::unique_ptr` by default. Use `std::shared_ptr` only for genuine shared
   ownership, and use `std::weak_ptr` for non-owning observation when shared ownership must not be
   extended (including to break ownership cycles) [R.20]. Raw pointers and references never own [R.3, I.11].
5. Prefer scoped objects; do not heap-allocate without a reason [R.5].
6. Rule of zero: do not define copy/move/destructor when members manage themselves [C.20]. If one is
   defined or deleted, define or delete all five [C.21].
7. Containers over C arrays: `std::array`, `std::vector` [SL.con.1]; `std::span` to pass a range, never
   pointer + length [I.13]; `std::string_view` for read-only strings [SL.str.2].

## 3. Errors [E]
1. NEVER swallow an error: no empty `catch`, no `catch (...)` that continues silently, no ignored return
   codes. `[[nodiscard]]` on every function whose result must be checked.
2. One error style per codebase:
   - exceptions for "cannot do its task" [E.2]: throw by value, catch by reference [E.15], derive from
     `std::exception` types, carry context and the cause (`std::throw_with_nested`);
   - or `std::expected<T, Error>` (C++23) with an `enum class` or struct error type, propagated
     explicitly, when exceptions are disabled or failures are routine.
   Never mix them at random; never use `int`, `bool` or `errno`-style codes for new APIs.
3. `noexcept` on functions that cannot throw, always on move operations and destructors [E.12, C.66].
4. Errors become text only at the edges (log, UI, response): `what()` / formatting there, nowhere else.

## 4. Types, initialization, const [ES, Con]
1. Always initialize [ES.20]; prefer `{}` initialization (it rejects narrowing) [ES.23].
2. `const` / `constexpr` by default [Con.1, ES.25]; member functions `const` unless they modify [Con.2];
   compile-time over run-time checks: `constexpr`, `static_assert`, concepts [P.5]. Every function and
   variable that can be `constexpr` (or `consteval` / `constinit`) is.
9. A function without parameters is `f()`, never `f(void)` (clang-tidy `modernize-redundant-void-arg`;
   `check-code` rejects it too).
3. NEVER shadow a name in a nested scope [ES.12] (`-Wshadow` enforces it).
4. No C-style casts; avoid casts; when unavoidable, the named cast, and never cast away `const` [ES.48,
   ES.49, ES.50]. No lossy conversions: narrow explicitly and check [ES.46].
5. `nullptr`, never `0` or `NULL` [ES.47]. `enum class`, never plain `enum` [Enum.3].
6. `auto` to avoid repeating a type, not to hide an important one [ES.11].
7. No macros for constants or functions [ES.31]: `constexpr`, `inline`, templates. Macros only for
   include guards and conditional compilation.
8. Strong types for units and ids instead of bare `int` / `double`.

## 5. Functions and interfaces [F, I]
1. Small functions, one job, few parameters [F.2, F.3, I.23].
2. Cheap inputs by value, others by `const&` [F.16]; output by return value, not out-parameters [F.20];
   several outputs as a struct [F.21].
3. Single-argument constructors are `explicit` [C.46]; default member initializers [C.48].
4. Virtual functions say exactly one of `virtual`, `override` or `final` [C.128]. A base class destructor
   is public virtual or protected non-virtual [C.35].
5. Templates constrain their parameters with concepts [T.10].
6. Algorithms and ranges (`std::ranges::`) over hand-written loops; range-for over index loops [ES.71].

## 6. Concurrency [CP]
1. No data races [CP.2]; prefer immutable shared data and message passing.
2. Locks through RAII only (`std::scoped_lock`, `std::unique_lock`), never manual lock/unlock [CP.20].
3. `std::jthread` over `std::thread` (joins on destruction) [CP.25].
4. No `volatile` for synchronization: `std::atomic` [CP.8].

## 7. Headers and layout [SF]
1. Include guards or `#pragma once` in every header [SF.8].
2. No `using namespace` at global scope in a header [SF.7].
3. A header includes what it uses and compiles on its own [SF.11].
4. Prefer modules only when both gcc and clang build them in the project's setup.

## 8. Style borrowed from the Rust rules
1. Tests in separate files, through the public interface only; no test hooks in production code.
2. No `std::getenv` / `setenv` sprinkled through the code: read configuration once at the entry point
   and pass it down.
3. Comments say WHY; names say WHAT.
4. Avoid "OSS C++ habits" that the guidelines reject: owning raw pointers, two-phase `init()`, output
   parameters, `NULL`, C casts, `#define` constants, `catch (...) {}`, deep inheritance for code reuse.
