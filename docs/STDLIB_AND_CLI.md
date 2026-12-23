# Tbench Zero Standard Library & CLI Reference (v0.3)

Complete reference for:
1. Every Tier-1 Native Host Language built-in function compiled by `native/zeroc`
2. Every `zeroc` standalone native compiler command & flag (zero Python runtime)
3. Every `zero` Stage-0 ecosystem CLI command & flag (`bind`, `grad`, `test`, `plan`, `bench`, `eval`, `pkg`, `lsp`)

---

## 1. Tier-1 Host Standard Library Built-Ins (`native/zeroc`)

All functions below compile directly to zero-dependency C11 (`runtime/zero_tensor.c` + inline helpers) with no Python runtime and no GC.

### 1.1 Native 16-Byte Aligned Tensors (`Tensor`, `TensorBF16`, `TensorFP16`)
| Function | Signature | Behavior |
|---|---|---|
| `tensor_f32` | `(n: i64) -> Tensor` | Allocates a 16-byte aligned 1D `f32` tensor of `n` elements (exits on OOM) |
| `tensor_bf16` | `(n: i64) -> TensorBF16` | Allocates a 16-byte aligned 1D `bf16` (`uint16_t`) tensor of `n` elements |
| `tensor_fp16` | `(n: i64) -> TensorFP16` | Allocates a 16-byte aligned 1D `fp16` (`uint16_t`) tensor of `n` elements |
| `tensor_fill` | `(t: Tensor, value: f32) -> i32` | Fills every element of `t` with `value` (returns `0` on success) |
| `tensor_get` | `(t: Tensor\|BF16\|FP16, i: i64) -> f32` | Bounds-checked element read; unpacks `bf16`/`fp16` to `f32` automatically |
| `tensor_set` | `(t: Tensor\|BF16\|FP16, i: i64, v: f32) -> void` | Bounds-checked element write; rounds `f32` to `bf16`/`fp16` when needed |
| `tensor_len` | `(t: Tensor\|BF16\|FP16) -> i64` | Returns total element count (`numel`) |
| `tensor_free` | `(t: Tensor\|BF16\|FP16) -> void` | Releases underlying heap storage |
| `tensor_zeros` / `tensor_ones` | `(n: i64) -> Tensor` | Allocates zero- or one-filled 16-byte aligned `f32` tensor |
| `tensor_copy` | `(dst: Tensor, src: Tensor) -> i32` | Copies elements between tensors (converting `f32`/`bf16`/`fp16` automatically) |
| `tensor_sum` / `tensor_max` / `tensor_l2_norm` | `(t: Tensor) -> f32` | Native C11 sum, max, and L2 norm reductions |
| `tensor_dot` | `(a: Tensor, b: Tensor) -> f32` | Native FP64-accumulated dot product |
| `tensor_add` / `tensor_mul` | `(a: Tensor, b: Tensor, out: Tensor) -> i32` | Elementwise tensor addition and multiplication |
| `tensor_scale` | `(a: Tensor, alpha: f32, out: Tensor) -> i32` | Scales every element of `a` by `alpha` into `out` |
| `tensor_matmul` | `(a, b, out: Tensor, m, n, k: i64) -> i32` | Row-major `[m,k] x [k,n] -> [m,n]` matrix multiplication |
| `tensor_save` / `tensor_load` | `(t, path) -> i32` / `(path: str) -> Tensor` | Portable binary `.zt` tensor persistence |

### 1.6 Native TCP Networking, HTTP/1.1, JSON, OS, Z3 FFI & Live Collectives (`runtime/zero_std.c`, `runtime/zero_dist.c`)
| Function | Signature | Behavior |
|---|---|---|
| `tcp_listen` / `tcp_local_port` / `tcp_accept` | `(port: i64) -> i64`, `(fd: i64) -> i64` | Bind loopback TCP listener (`port=0` for ephemeral), query port, accept peer |
| `tcp_connect` / `tcp_send` / `tcp_recv` / `tcp_close` | `(host: str, port: i64) -> i64`, etc. | Cross-platform POSIX/Winsock2 TCP client I/O |
| `http_get` / `http_post` / `http_respond` | `(host, port, path[, body]) -> str` / `(fd, status, ctype, body) -> i32` | Zero-dependency HTTP/1.1 client and server responder |
| `json_has_key` / `json_get_str` / `json_get_i64` / `json_escape` | `(json: str, key: str) -> bool\|str\|i64` | Native JSON field extractor and string escaper |
| `env_get` / `dir_create` / `exec_cmd` | `(name/path/cmd: str) -> str\|i32` | Environment variables, recursive directory creation, process execution |
| `z3_check_smt2` / `z3_last_model` | `(smt2: str) -> i64` / `() -> str` | Live `libz3` SMT-LIB2 check directly from Zero (`0=unsat`, `1=sat`, `2=unknown`, `-1=err`) |
| `dist_allreduce_avg` / `dist_allreduce_sum` | `(host, port, [weight,] tensor) -> i32` | Live cross-vendor TCP All-Reduce over `zero_tensor_t` (`runtime/zero_dist.c`) |
| `dist_broadcast` / `dist_barrier` / `dist_diloco_step` | `(host, port, ...) -> i32` | Live TCP root broadcast, barrier sync, and DiLoCo outer Nesterov optimizer step |

### 1.2 Dynamic String Buffer (`StrBuf`)
| Function | Signature | Behavior |
|---|---|---|
| `buf_new` | `() -> StrBuf` | Allocates an empty heap-backed growable string buffer (initial cap 256 bytes) |
| `buf_push_str` | `(b: StrBuf, s: str) -> void` | Appends null-terminated string `s` to `b` |
| `buf_push_byte` | `(b: StrBuf, c: i64) -> void` | Appends single ASCII/UTF-8 byte `(c & 0xff)` to `b` |
| `buf_push_i64` | `(b: StrBuf, v: i64) -> void` | Formats signed 64-bit integer `v` as decimal text and appends to `b` |
| `buf_push_slice` | `(b: StrBuf, src: str, pos: i64, len: i64) -> void` | Appends `len` bytes from `src[pos .. pos+len]` to `b` |
| `buf_str` | `(b: StrBuf) -> str` | Returns null-terminated `str` view of current buffer contents |
| `buf_free` | `(b: StrBuf) -> void` | Frees the buffer and its backing array |

### 1.3 Dynamic Integer Vector (`IVec`)
| Function | Signature | Behavior |
|---|---|---|
| `ivec_new` | `() -> IVec` | Allocates an empty growable `i64` vector (initial cap 64 elements) |
| `ivec_push` | `(v: IVec, x: i64) -> void` | Appends `x` to the end of `v` |
| `ivec_get` | `(v: IVec, i: i64) -> i64` | Bounds-checked read at index `i` (exits with status `1` if OOB) |
| `ivec_set` | `(v: IVec, i: i64, x: i64) -> void` | Bounds-checked write at index `i` (exits with status `1` if OOB) |
| `ivec_len` | `(v: IVec) -> i64` | Returns current element count |
| `ivec_free` | `(v: IVec) -> void` | Frees the vector and its backing array |

### 1.4 Strings, Slices, Files & CLI Arguments
| Function | Signature | Behavior |
|---|---|---|
| `str_len` | `(s: str) -> i64` | Byte length of `s` (`strlen`) |
| `str_byte` | `(s: str, i: i64) -> i64` | Unsigned byte value (`0..255`) at offset `i` |
| `str_eq` | `(a: str, b: str) -> bool` | Exact byte equality (`strcmp(a, b) == 0`) |
| `str_eq_slice` | `(src: str, pos: i64, len: i64, lit: str) -> bool` | Compares slice `src[pos .. pos+len]` against null-terminated string `lit` |
| `str_slice_eq` | `(src: str, p1: i64, l1: i64, p2: i64, l2: i64) -> bool` | Compares two slices within `src` for exact byte equality |
| `file_read` | `(path: str) -> str` | Reads entire file into a null-terminated string (returns `""` if unreadable) |
| `file_write` | `(path: str, content: str) -> i32` | Writes `content` to `path` (`0` on success, `1` on I/O error) |
| `args_count` | `() -> i64` | Number of process command-line arguments (`argc`) |
| `args_get` | `(i: i64) -> str` | Returns `argv[i]` (or `""` if `i` is out of range) |

### 1.5 Math, Casting, Printing & Assertions
| Function | Signature | Behavior |
|---|---|---|
| `f32` / `i64` / `i32` | `(x: numeric) -> f32\|i64\|i32` | Explicit scalar numeric conversion |
| `sqrt` / `exp` / `log` / `sin` / `cos` / `abs` | `(x: f32) -> f32` | IEEE-754 binary32 math functions (`sqrtf`, `expf`, `logf`, `sinf`, `cosf`, `fabsf`) |
| `max` / `min` | `(a: f32, b: f32) -> f32` | Two-argument binary32 max/min (`fmaxf`, `fminf`) |
| `print` | `(arg0, arg1, ...) -> void` | Prints any number of `str`, `i64`/`i32`, `f32` (`%.6f`), and `bool` values followed by `\n` |
| `assert` | `(cond: bool) -> void` | Exits with code `1` and source line number if `cond` is false |
| `launch` | `launch kernel_name(args...) -> i32` | Launches a verified `@kernel` defined in the same module, returning launcher `rc` (`0` = OK) |

---

## 2. Standalone Native Compiler CLI (`native/zeroc`)

Build `zeroc` once with any C11 compiler (zero Python dependency):
```bash
cc -std=c11 -O2 -Wall -Wextra -Werror \
  native/zeroc.c native/zero_lexer_parser.c native/zero_verify_native.c native/zero_codegen_native.c \
  -o native/zeroc -ldl -lm
```

Environment variables respected by `zeroc`:
- `ZERO_Z3_LIB`: explicit path to `libz3.so` / `libz3.dylib` / `libz3.dll` (overridden by `--z3`)
- `ZERO_CC`: C11 compiler for `compile`/`run` (default: `cc` on Linux/macOS, `gcc` on Windows; overridden by `--cc`)

### `zeroc` Subcommands
| Command | Usage & Flags | What It Does |
|---|---|---|
| `version` | `zeroc version [--z3 <libz3>]` | Prints `zeroc` version (`0.3.0-native`) and detected `libz3` version/path |
| `check` | `zeroc check <file.zero> [--target all\|<id>] [--z3 <libz3>]` | Parses Tier-1/Tier-2 code and runs native `libz3` formal verification on all `@kernel`s |
| `build` | `zeroc build <file.zero> [--target all\|<id>] [--out <dir>] [--z3 <libz3>]` | Verifies via `libz3` and emits `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.metal`, `.comp`, `.c`, `.h` into `<dir>` (default: `native_dist`) |
| `compile` | `zeroc compile <file.zero> -o <exe> [--emit-c <file.c>] [--cc <cc>] [--runtime <dir>] [--z3 <libz3>]` | Verifies all `@kernel`s, emits strict C11, and links a standalone native OS executable |
| `run` | `zeroc run <file.zero> [--cc <cc>] [--runtime <dir>] [--z3 <libz3>] [-- <prog_args...>]` | Compiles to a temporary native executable, runs it with optional `-- <prog_args...>`, and cleans up |
| `replay` | `zeroc replay <file.smt2> [--z3 <libz3>]` | Replays an exported SMT-LIB2 certificate directly against `libz3` and prints `unsat`/`sat`/`unknown` |

Valid `--target` values for `zeroc`: `all`, `cuda`, `cuda:sm90`, `cuda:sm100`, `hip`, `hip:gfx942`, `metal`, `metal:apple`, `vulkan`, `vulkan:spirv`, `cpu`, `cpu:c11`.

---

## 3. Ecosystem CLI (`zero` — Stage-0 Python Tooling)

Install with `pip install -e ".[verify,test]"`.

| Subcommand | Key Flags | Purpose |
|---|---|---|
| `zero inspect <file.zero>` | — | Parse, type-check, and pretty-print the typed Zero IR |
| `zero check <file.zero>` | `--target`, `--cpu-subgroup 32\|64`, `--timeout-ms`, `--format text\|json`, `--out`, `--dump-smt <dir>` | Formal Z3 verification across target profiles with optional `.smt2` certificate export |
| `zero build <file.zero>` | `--target`, `--cpu-subgroup`, `--timeout-ms`, `--out <dir>`, `--compile` | Verify and emit `.cu`, `.hip`, `.metal`, `.comp`, `.c`/`.h`, `.abi.json`, `.verify.json`, and `proofs/*.smt2` |
| `zero test <file.zero>` | `--backend auto\|cpu\|sim`, `--cpu-subgroup 32\|64`, `--timeout-ms`, `--seed` | Verify and run offline differential numerical tests against reference oracles |
| `zero bind <file.zero>` | `--lang pytorch\|rust\|go\|all`, `--out <dir>` | Generate PyTorch CUDA/ROCm C++ extensions, Rust `extern "C"` FFI, and Go `cgo` bindings |
| `zero grad <file.zero>` | `--out <bwd.zero>`, `--grad-bound`, `--check`, `--target`, `--timeout-ms` | Synthesize a Z3-verifiable backward `.zero` kernel via reverse-mode autodiff |
| `zero plan <fleet.json>` | `--global-batch`, `--layers`, `--layer-vram-gb`, `--diloco-steps` | Plan heterogeneous multi-vendor GPU micro-batching, pipeline stages, and DiLoCo sync |
| `zero bench <file.zero>` | `--warmup`, `--iters`, `--cpu-subgroup` | Reproducible local CPU C11 latency & arithmetic-intensity benchmarks |
| `zero eval <file.zero>` | `--target`, `--timeout-ms` | Deterministic RLVR proof-oracle evaluation for candidate AI-generated `.zero` kernels |
| `zero lsp` | `--target` | Start stdio JSON-RPC 2.0 Language Server for live Z3 diagnostics in VS Code / Cursor |
| `zero pkg init <name>` | `--dir`, `--entry` | Scaffold a `zero.toml` manifest for a proof-carrying Zero kernel package |
| `zero pkg pack <src> <build_dir>` | — | Create `zero.pkg.json` manifest with SHA-256 hashes over emitted artifacts and `.smt2` proofs |
| `zero pkg verify <bundle_dir>` | `--timeout-ms` | Verify SHA-256 digests and replay every bundled `.smt2` certificate in Z3 |
| `zero pkg install <bundle_dir>` | `--registry-dir`, `--lockfile`, `--timeout-ms` | Verify SHA-256 + live Z3 proofs, refuse tampered bundles, install into `.zero_packages/`, pin `zero.lock.json` |
| `zero pkg list` | `--lockfile` | List all proof-verified installed Zero packages from `zero.lock.json` |
