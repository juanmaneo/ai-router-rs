# JavaScript / TypeScript rules

Adds to `generic_rules.md`; wins over it for JS and TS. Baseline: ECMAScript 2024, ES modules, Node JS or a web browser.

## 1. Done means verified
1. Minimum: `node --check file.mjs` (syntax only: a misspelled name still passes).
2. Full, the closest to `cargo check`, type checking plain JS through its JSDoc:
   `tsc --noEmit --allowJs --checkJs --strict --target es2024 --module nodenext --lib es2024,dom file.mjs`
   (drop `dom` for Node-only code; add `--jsx preserve` for JSX). TypeScript: `tsc --noEmit` with the
   project's `tsconfig.json`, which has `"strict": true`.
3. Tests: `node --test` (built-in `node:test` + `node:assert/strict`) unless the project has a runner.
4. When the project has ESLint / Prettier, they pass too; ESLint's `no-shadow`, `no-floating-promises`
   (typescript-eslint) and `eqeqeq` are on.
5. Never silence a finding (`// @ts-ignore`, `eslint-disable`) without a comment saying WHY.
   `// @ts-expect-error` over `// @ts-ignore`: it fails once the error is gone.

## 2. Language
1. `const` by default, `let` when the value changes, NEVER `var`.
2. `===` / `!==` only, never `==` / `!=`.
3. ES modules (`import` / `export`, `.mjs` or `"type": "module"`), not CommonJS, in new code.
   Node built-ins with the `node:` prefix (`node:fs/promises`, `node:path`).
4. No implicit globals, no `with`, no `eval`, no `new Function`, no `arguments` (use rest parameters).
5. No shadowing: an inner scope never redeclares a name of an outer one.
6. Optional chaining `?.` and nullish coalescing `??` instead of `&&` chains and `||` defaults
   (`||` replaces `0` and `""` too).
7. Template literals instead of string concatenation; never build HTML, SQL or shell commands with them.
8. Plain objects and classes stay shallow; prefer pure functions and immutable updates (spread,
   `structuredClone`) over mutating shared objects.

## 3. Types
1. Plain JS files start with `// @ts-check` and document exported functions with JSDoc types
   (`@param`, `@returns`, `@typedef`), so `tsc --checkJs` checks them.
2. TypeScript: no `any` (use `unknown` and narrow), no non-null `!` assertion without a comment saying
   WHY it cannot be null, `readonly` and `as const` by default, discriminated unions instead of flag fields.
3. Validate external data (JSON, form input, API responses) at the boundary before trusting its type.

## 4. Errors and async
1. Throw `Error` objects (or subclasses with a `name`), never strings or plain objects.
2. Re-throw with the cause: `throw new ConfigError("cannot read config", { cause: err })`.
3. NEVER an empty `catch`, never `catch` that only logs and goes on as if it worked.
4. Every promise is awaited, returned or explicitly handled: no floating promise, no `async` callback
   passed to `forEach`. `async` / `await` over `.then()` chains.
5. Independent async work runs in parallel with `Promise.all` (or `Promise.allSettled` when partial
   failure is acceptable and each failure is handled).
6. `fetch` does not reject on HTTP errors: check `response.ok` and throw.
7. Error text only at the edges (UI message, HTTP response, log line).

## 5. Web and security
1. DOM text through `textContent`, never `innerHTML` with data that is not a constant.
2. No secrets in front-end code: everything shipped to the browser is public.
3. Untrusted input never reaches `eval`, `setTimeout(string)`, a URL `javascript:` or a child process.
4. Use the platform first: `fetch`, `URL`, `URLSearchParams`, `AbortController`, `Intl`, before a library.

## 6. Tests
1. Tests in separate files (`*.test.mjs` under `tests/` or next to the module, as the project does),
   through the exported API only.
2. Fake below the API (a local HTTP server, temp dirs, the environment of a spawned process), never a
   test-only export from production code.

## 7. Dependencies
1. Standard library and platform APIs first. A new npm package needs a reason, a permissive license and
   active maintenance; avoid packages that only wrap one platform call.
2. Lockfile committed by the user; `npm ci` in automation, not `npm install`.
