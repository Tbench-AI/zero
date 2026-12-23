# Tbench Zero v0.3 Language Specification

Tbench Zero (`.zero`) is a statically typed, indentation-scoped, **two-tier native systems and GPU kernel language** designed for multi-vendor AI compute and standalone native tooling:

- **Tier 1 — Zero Host Language (`fn`, `struct`, `let`, `var`, `if`/`elif`/`else`, `for`, `while`, `break`, `continue`, `return`, `launch`):** Compiles directly to standalone native C11 OS executables via `native/zeroc` with zero Python runtime, zero GIL, and zero garbage collector.
- **Tier 2 — Verified `@kernel` Accelerator Subset:** Formally verified ahead-of-time via Z3 SMT and outward-rounded IEEE-754 `f32` interval arithmetic across NVIDIA CUDA (`sm_90`, `sm_100`), AMD ROCm HIP (`gfx942`), Apple Silicon Metal (`MSL 3.1`), Vulkan GLSL 4.50 -> SPIR-V, and portable CPU C11.

Both tiers can live in the same `.zero` source file. Source files are parsed by the standalone C11 recursive-descent parser ([native/zero_lexer_parser.c](native/zero_lexer_parser.c)) in `zeroc`, and by the Stage-0 whitelist AST frontend ([src/tbench_zero/frontend.py](src/tbench_zero/frontend.py)) for GPU-kernel ecosystem tools (`zero bind`, `zero grad`, `zero test`, `zero pkg`, `zero lsp`). Zero source files are **never** executed with Python `eval`, `exec`, or `import`.

---

## 1. Lexical Structure

### 1.1 Encoding, Comments & Indentation
- Source files are UTF-8 plain text with LF (`\n`) or CRLF (`\r\n`) line endings.
- Single-line comments begin with `#` and run to the end of the line.
- Blocks are delimited by significant indentation (`INDENT` / `DEDENT` tokens), identical in structure to Python:
  - Leading spaces count as 1 column; leading tabs expand to 4 columns.
  - Blank lines and comment-only lines do not emit `INDENT`/`DEDENT` tokens.
  - Newlines inside `(...)` or `[...]` are ignored (implicit line continuation).
  - Maximum nesting depth is 64 indentation levels.

### 1.2 Reserved Keywords
```text
fn        def       struct    let       var
if        elif      else      for       in
while     break     continue  return    launch
and       or        not       True      true
False     false
```

Contextual keywords (recognized as identifiers in specific syntactic positions):
- `const` (top-level constant annotation `NAME: const = ...`)
- `kernel`, `grid`, `block` (inside `@kernel(...)`)
- `requires`, `shared`, `range` (statement/loop forms)
- `In`, `Out` (tensor parameter access qualifiers)
- Built-in type names (`dim`, `i32`, `i64`, `f32`, `bool`, `str`, `void`, `StrBuf`, `IVec`, `Tensor`, `TensorF32`, `TensorBF16`, `TensorFP16`, `bf16`, `fp16`)

### 1.3 Literals
- **Integer literals (`i64`):** Decimal digits `[0-9]+` parsed as signed 64-bit integers (`int64_t`).
- **Float literals (`f32`):** Decimal floats `[0-9]+\.[0-9]+` or scientific notation `[0-9]+(\.[0-9]+)?[eE][+-]?[0-9]+`.
- **Boolean literals (`bool`):** `true`, `True`, `false`, `False`.
- **String literals (`str`, Tier 1 only):** Single-quoted `'...'` or double-quoted `"..."` strings (up to 1,023 bytes per literal). Supported escape sequences: `\n`, `\t`, `\r`, `\"`, `\'`, `\\`.

### 1.4 Operators & Delimiters
| Category | Tokens |
|---|---|
| Arithmetic | `+` `-` `*` `/` `//` `%` |
| Comparison | `==` `!=` `<` `<=` `>` `>=` (chained comparisons supported: `a <= x <= b` lowers to `(a <= x) and (x <= b)`) |
| Logical | `not` `and` `or` |
| Assignment / Typing | `=` `:` `->` `@` |
| Delimiters | `(` `)` `[` `]` `,` `.` |

### 1.5 Operator Precedence (Highest to Lowest)
1. Primary literals, identifiers, `(expr)`, `launch kernel(args...)`
2. Postfix: function/struct call `f(args...)`, indexing `a[i, ...]`, field access `s.field`
3. Unary: `-x`, `not x`
4. Multiplicative: `*`, `/`, `//`, `%` (left-associative)
5. Additive: `+`, `-` (left-associative)
6. Comparison: `==`, `!=`, `<`, `<=`, `>`, `>=` (chained left-to-right via `and`)
7. Logical AND: `and` (left-associative)
8. Logical OR: `or` (left-associative)
9. Conditional select expression: `<then_expr> if <cond_expr> else <else_expr>` (right-associative)

---

## 2. Formal Grammar (EBNF)

```ebnf
module          ::= { top_item } EOF ;
top_item        ::= const_def | struct_def | kernel_def | fn_def ;

(* Top-level compile-time integer constant *)
const_def       ::= IDENT ":" "const" "=" expr NEWLINE ;

(* Tier-1 Host Struct *)
struct_def      ::= "struct" IDENT ":" NEWLINE INDENT { struct_field }+ DEDENT ;
struct_field    ::= IDENT ":" type_name NEWLINE ;

(* Tier-2 Verified GPU Kernel *)
kernel_def      ::= "@" "kernel" "(" kernel_cfg { "," kernel_cfg } [ "," ] ")" NEWLINE
                    "def" IDENT "(" [ param_list ] ")" ":" NEWLINE block ;
kernel_cfg      ::= ( "grid" | "block" ) "=" "(" expr [ "," [ expr [ "," ] ] ] ")" ;

(* Tier-1 Host Function *)
fn_def          ::= "fn" IDENT "(" [ param_list ] ")" [ "->" type_name ] ":" NEWLINE block ;

param_list      ::= param { "," param } [ "," ] ;
param           ::= IDENT ":" ( tensor_type | type_name ) ;
tensor_type     ::= ( "In" | "Out" ) "[" ( "f32" | "bf16" | "fp16" ) "," dim_ref { "," dim_ref } "]" ;
dim_ref         ::= INT | IDENT ;
type_name       ::= "dim" | "i32" | "i64" | "f32" | "bool" | "str" | "void"
                  | "StrBuf" | "IVec"
                  | "Tensor" | "TensorF32" | "TensorBF16" | "TensorFP16"
                  | IDENT ; (* user-defined struct name *)

(* Blocks & Statements *)
block           ::= INDENT { stmt } DEDENT ;
stmt            ::= let_stmt
                  | var_stmt
                  | return_stmt
                  | if_stmt
                  | while_stmt
                  | for_stmt
                  | "break" NEWLINE
                  | "continue" NEWLINE
                  | assign_or_expr_stmt ;

let_stmt        ::= "let" IDENT [ ":" type_name ] "=" expr NEWLINE ;
var_stmt        ::= "var" IDENT [ ":" type_name ] "=" expr NEWLINE ;
return_stmt     ::= "return" [ expr ] NEWLINE ;

if_stmt         ::= "if" expr ":" NEWLINE block
                    { "elif" expr ":" NEWLINE block }
                    [ "else" ":" NEWLINE block ] ;
while_stmt      ::= "while" expr ":" NEWLINE block ;
for_stmt        ::= "for" IDENT "in" "range" "(" expr [ "," expr [ "," expr ] ] ")" ":" NEWLINE block ;

assign_or_expr_stmt ::= expr [ "=" expr ] NEWLINE ;
  (* Recognized special forms:
     - `buf = shared(f32, d0, ...)` inside @kernel
     - `requires(pred)` as leading statements inside @kernel
     - `name = expr`, `arr[i0, ...] = expr`, `s.field = expr` *)

(* Expressions *)
expr            ::= or_expr [ "if" or_expr "else" expr ] ;
or_expr         ::= and_expr { "or" and_expr } ;
and_expr        ::= cmp_expr { "and" cmp_expr } ;
cmp_expr        ::= add_expr { ( "==" | "!=" | "<" | "<=" | ">" | ">=" ) add_expr } ;
add_expr        ::= mul_expr { ( "+" | "-" ) mul_expr } ;
mul_expr        ::= unary_expr { ( "*" | "/" | "//" | "%" ) unary_expr } ;
unary_expr      ::= ( "-" | "not" ) unary_expr | postfix_expr ;
postfix_expr    ::= primary { "(" [ arg_list ] ")" | "[" arg_list "]" | "." IDENT } ;
arg_list        ::= expr { "," expr } [ "," ] ;
primary         ::= INT | FLOAT | STR | "True" | "true" | "False" | "false"
                  | "launch" IDENT "(" [ arg_list ] ")"
                  | IDENT
                  | "(" expr ")" ;
```

### 2.1 Compiler Capacity Limits (`native/zero_ast.h`)
| Limit | Value |
|---|---|
| Max identifier length | 63 bytes |
| Max string literal length | 1,023 bytes |
| Max top-level `const` / `struct` / `@kernel` / `fn` per module | 64 / 32 / 32 / 128 |
| Max parameters / call arguments / struct fields | 24 / 24 / 16 |
| Max tensor dimensions / `shared` declarations / `requires` per kernel | 4 / 16 / 32 |
| Max statements per block | 512 |

---

## 3. Type System

### 3.1 Scalar & Value Types
| Zero Type | Tier | C11 / Host ABI Type | Semantics |
|---|---|---|---|
| `dim` | Tier 2 param | `uint64_t` (checked `<= 2^31 - 1`) | Immutable nonnegative symbolic tensor dimension |
| `i32` | Tier 1 & 2 | `int32_t` | Signed 32-bit integer (return type of `main()` and `launch`) |
| `i64` | Tier 1 & 2 | `int64_t` | Signed 64-bit integer; overflow proved absent in Tier 2 (`Z1002`) |
| `f32` | Tier 1 & 2 | `float` | IEEE-754 binary32 under `strict-f32` profile |
| `bool` | Tier 1 & 2 | `bool` | Logical boolean (`true`/`false` or `True`/`False`) |
| `void` | Tier 1 return | `void` | Default return type when `-> Type` is omitted on `fn` |
| `str` | Tier 1 | `const char *` | Null-terminated immutable byte string |
| `StrBuf` | Tier 1 | `zero_strbuf_t` | Heap-allocated growable mutable byte/string buffer |
| `IVec` | Tier 1 | `zero_ivec_t` | Heap-allocated growable dynamic `i64` vector (bounds-checked) |
| `struct Name` | Tier 1 | `typedef struct { ... } Name;` | Value-typed record constructed positionally via `Name(a, b, ...)` |

### 3.2 Tensor & Vector Types
| Zero Type | Tier | C11 / Device ABI Type | Semantics |
|---|---|---|---|
| `Tensor` / `TensorF32` | Tier 1 | `zero_tensor_t` (`ZERO_DTYPE_F32`) | 16-byte aligned heap tensor storing `float` elements |
| `TensorBF16` | Tier 1 | `zero_tensor_t` (`ZERO_DTYPE_BF16`) | 16-byte aligned heap tensor storing IEEE bfloat16 (`uint16_t`) |
| `TensorFP16` | Tier 1 | `zero_tensor_t` (`ZERO_DTYPE_FP16`) | 16-byte aligned heap tensor storing IEEE half (`uint16_t`) |
| `In[f32, d0, ...]` | Tier 2 param | `const float *` | Read-only row-major FP32 buffer; writes rejected (`Z0040`) |
| `Out[f32, d0, ...]` | Tier 2 param | `float *` | Write-only row-major FP32 buffer; reads rejected (`Z0028`) |
| `In[bf16\|fp16, d0, ...]` | Tier 2 param | `const uint16_t *` | Read-only BF16/FP16 storage; unpacked to `f32` on load |
| `Out[bf16\|fp16, d0, ...]` | Tier 2 param | `uint16_t *` | Write-only BF16/FP16 storage; rounded from `f32` on store |
| `vec4_f32` | Tier 2 inferred | `float4` / `zero_f32x4` / `vec4` | 4-lane `f32` vector returned by `load4(...)` and elementwise ops |

---

## 4. Tier 1: Zero Host Language Semantics

### 4.1 Entrypoint & Function Definitions
- Host functions are declared with `fn name(param: Type, ...) -> RetType:`. Omitting `-> RetType` defaults to `void`.
- Functions may be defined in any order (forward declarations are emitted automatically by `zeroc`).
- An executable program defines `fn main() -> i32:` (or `fn main():`, which exits with status `0`).
- Command-line arguments are read via `args_count() -> i64` and `args_get(index: i64) -> str`.

### 4.2 Bindings, Type Inference & Mutability
- `let x = expr` or `let x: Type = expr` binds a local variable.
- `var x = expr` or `var x: Type = expr` binds a mutable local variable that can be reassigned with `x = new_expr` (or `s.field = new_expr` for struct fields).
- When `: Type` is omitted, `zeroc` infers the type from the initializer expression (e.g., integer literals -> `i64`, float literals -> `f32`, strings -> `str`, `tensor_f32(...)` -> `Tensor`, `StructName(...)` -> `StructName`, `launch k(...)` -> `i32`).
- Local bindings are lexically scoped to their enclosing `if`/`else`, `while`, or `for` block.

### 4.3 Control Flow
- **`if` / `elif` / `else`:** Arbitrary branching; conditions convert to `bool`.
- **`while cond:`** General loop with `break` and `continue` support.
- **`for i in range(stop):` / `range(start, stop):` / `range(start, stop, step):`**
  - Loop variable `i` is bound as `i64`.
  - `stop` is evaluated **once** before loop entry.
  - `step` (when provided) must be a strictly positive compile-time constant integer expression.

### 4.4 Launching Verified Kernels from Host Code
```python
let rc: i32 = launch swiglu_fused(n, gate, up, out)
```
- `launch <kernel>(args...)` validates pointers and grid dimensions, unwraps Tier-1 `Tensor` values to their underlying 16-byte aligned `float*` / `uint16_t*` data pointers automatically, executes the Z3-verified kernel, and returns the integer status code (`0` on success; see Section 6.5).
- Every `@kernel` in a module compiled with `zeroc compile` or `zeroc run` is verified by `libz3` **before** any C11 code is emitted.

### 4.5 Memory Management (Stage-2 Explicit Ownership)
Tier-1 heap resources (`Tensor`, `StrBuf`, `IVec`) have no garbage collector and no runtime pause overhead. Free them explicitly when finished:
- `tensor_free(t)` for `tensor_f32` / `tensor_bf16` / `tensor_fp16`
- `buf_free(b)` for `buf_new()`
- `ivec_free(v)` for `ivec_new()`

---

## 5. Tier 2: Verified `@kernel` Subset Semantics

### 5.1 Top-Level Constants & Launch Geometry
- Compile-time integer constants use `NAME: const = <const_int_expr>` supporting integer literals, earlier `const` names, unary `-`, and binary `+`, `-`, `*`, `//`, `%` (division/modulo by zero rejected with `Z0004`).
- `@kernel(grid=(gx,) | (gx, gy), block=(bx,) | (bx, by))`:
  - `grid` must be a 1-tuple or 2-tuple of integer expressions referencing `dim` parameters, `const` names, or `ceildiv(...)`. Every grid axis must be proved `> 0` (`Z1105`).
  - `block` must be a 1-tuple or 2-tuple of positive compile-time constants with `1 <= bx * by <= 1024` (`Z1103`).
  - If `block_sum(...)` or `block_max(...)` is called, `bx * by` must be divisible by `target.subgroup_width` (`32` on CUDA/Metal/Vulkan, `64` on AMD `hip:gfx942`; `Z1104`).
- Parameters inside `@kernel` are strictly immutable (`Z0042`). Local variables keep a fixed static type (`Z0041`). `while`, `break`, `continue`, `str`, `struct`, and heap allocations are disallowed inside `@kernel` so static Z3 verification remains decidable.

### 5.2 Kernel Built-In Intrinsics
| Intrinsic | Allowed Context | Behavior & Proof Obligation |
|---|---|---|
| `requires(pred)` | Leading statements inside `@kernel` | Symbolic precondition; proved satisfiable (`Z1501`) and enforced at host launch |
| `isfinite(x)` | Inside `requires(...)` | Asserts scalar `f32` param `x` is finite (not `NaN` or `+/-Inf`) |
| `bounded(T, limit)` | Inside `requires(...)` | Asserts every element `v` of `In[...]` tensor `T` satisfies `|v| <= limit` |
| `shared(f32, d0, ...)` | Kernel top-level assignment | Allocates static workgroup shared memory / AMD LDS / Metal threadgroup `f32` buffer; checked against target byte budget (`Z1102`) |
| `bid(axis)` | Kernel body | Workgroup index (`blockIdx.x` / `blockIdx.y`); `axis < len(grid)` |
| `tid(axis)` | Kernel body | Thread index within workgroup (`threadIdx.x` / `threadIdx.y`); `axis < len(block)` |
| `ceildiv(a, b)` | `grid` or kernel body | Ceiling division `(a + b - 1) // b`; proves `a >= 0`, constant `b > 0`, no overflow (`Z1002`) |
| `f32(x)` | Kernel body | Explicit conversion from integer (`i32`/`i64`/`dim`) to `f32` |
| `sqrt(x)` | Kernel body | IEEE-754 binary32 square root; proves `x >= 0.0` (`Z1302`) |
| `exp(x)` | Kernel body | IEEE-754 binary32 exponential; proves `x <= 88.0` and finite (`Z1302`) |
| `log(x)` | Kernel body | IEEE-754 binary32 natural logarithm; proves `x > 0.0` and finite (`Z1302`) |
| `sin(x)`, `cos(x)`, `abs(x)` | Kernel body | Binary32 trig and absolute value |
| `max(a, b)`, `min(a, b)` | Kernel body | Binary32 two-argument max/min (`fmaxf`/`fminf`, `metal::fmax`/`fmin`, GLSL `max`/`min`) |
| `load4(T, i0, ...)` | Kernel body | Aligned 4-lane vector load from `In[...]`; proves `offset % 4 == 0` (`Z1201`) and `offset + 3 < size` (`Z1202`) |
| `store4(T, i0, ..., v)` | Kernel body | Aligned 4-lane vector store to `Out[...]`; same alignment and tail bounds proofs |
| `dot4(a, b)` | Kernel body | 4-lane `vec4_f32` dot product returning `f32`: `(a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w)` |
| `sync_threads()` | Uniform control flow | Full workgroup barrier (`__syncthreads()` / `threadgroup_barrier` / `barrier()`); divergent calls rejected (`Z1401`) |
| `block_sum(v)` | Direct RHS of assignment, uniform control flow | Workgroup-wide sum reduction of `f32` across all threads in the block |
| `block_max(v)` | Direct RHS of assignment, uniform control flow | Workgroup-wide max reduction of `f32` across all threads in the block |

---

## 6. Portable Numeric Semantics, Host ABI & Exit Codes

### 6.1 Portable Integer Division & Modulo (`Z1002`)
C/CUDA/HIP/Metal/GLSL truncate integer division toward zero while Z3 uses Euclidean division. Inside `@kernel`, every `a // b` and `a % b` requires a Z3 proof that `a >= 0` and `b > 0` under the active path condition so all targets produce identical results.

### 6.2 Signed 64-Bit Overflow Freedom (`Z1002`)
Inside `@kernel`, every integer `+`, `-`, `*`, unary `-`, `ceildiv` numerator `a + b - 1`, and loop-terminal increment `idx + step` is proved to remain within `[-2^63, 2^63 - 1]`.

### 6.3 Strict Binary32 Numerical Profile (`strict-f32`)
Float bounds use sound outward-rounded IEEE-754 binary32 interval arithmetic, rejecting division by zero (`Z1301`), negative `sqrt`, non-positive `log`, `exp > 88.0` overflow (`Z1302`), and unbounded multiplicative loop growth.

### 6.4 Target Hardware Profiles
| Target ID | Backend | Arch | Subgroup Width | Max Threads/Block | Static Shared / LDS Limit |
|---|---|---|---|---|---|
| `cuda:sm90` | CUDA C++17 | `sm_90` (H100) | 32 | 1024 | 48 KiB (49,152 B) |
| `cuda:sm100` | CUDA C++17 | `sm_100` (B200) | 32 | 1024 | 48 KiB (49,152 B) |
| `hip:gfx942` | ROCm HIP C++17 | `gfx942` (MI300X) | 64 | 1024 | 64 KiB (65,536 B) |
| `metal:apple` | Metal MSL 3.1 | `apple_silicon` | 32 | 1024 | 32 KiB (32,768 B) |
| `vulkan:spirv` | Vulkan GLSL 4.50 | `spirv1.3` | 32 | 1024 | 32 KiB (32,768 B) |
| `cpu:c11` | Portable C11 | `c11` | 32 (or 64 in `zero`) | 1024 | 48 KiB (49,152 B) |

### 6.5 Host Launcher Return Codes (`rc`)
Generated CUDA, HIP, and C11 launchers enforce runtime preconditions before dispatching work:
- `0`: Success.
- `1`: `NULL` tensor pointer.
- `2`: Tensor pointer not aligned (`16B` for `f32` `load4`/`store4`, `8B` for `bf16`/`fp16` `load4`/`store4`).
- `3`: Non-finite `f32` scalar parameter (`NaN` or `+/-Inf`).
- `4`: `dim` out of ABI range (`> 2^31 - 1`), failed `requires(...)` predicate, or invalid (`<= 0`) launch grid.
- `5`: Underlying CUDA/HIP runtime kernel launch error.
- `6`: Overlapping byte ranges between any `Out` buffer and any `In` or other `Out` buffer.

### 6.6 Compiler CLI Exit Codes (`zeroc` and `zero`)
| Exit Code | Meaning |
|---|---|
| `0` | Verification passed, artifacts/binary emitted, or command succeeded |
| `1` | Verification counterexample, parse/type error, link failure, or runtime assertion failure |
| `2` | CLI usage error, file I/O error, unknown target, or missing `libz3` / `z3-solver` |
| `3` | Inconclusive SMT proof (`unknown` or solver timeout exceeded) |
