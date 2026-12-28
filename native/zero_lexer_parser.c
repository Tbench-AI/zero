/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/*
 * Tbench Zero — Native Stage-1 Hand-Written Lexer & Recursive-Descent Parser (C11)
 * Parses both Tier-1 Zero Host Language (`fn`, `struct`, `let`, `var`, `launch`, `while`, `for`)
 * and Tier-2 Verified `@kernel` definitions with zero Python dependency.
 *
 * Licensed under the Apache 2.0-NC License (LicenseRef-Apache-2.0-NC).
 */

#include "zero_ast.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    TOK_EOF = 0,
    TOK_NEWLINE,
    TOK_INDENT,
    TOK_DEDENT,
    TOK_IDENT,
    TOK_INT,
    TOK_FLOAT,
    TOK_STR,
    TOK_AT,
    TOK_COLON,
    TOK_COMMA,
    TOK_DOT,
    TOK_ARROW,
    TOK_LPAREN,
    TOK_RPAREN,
    TOK_LBRACKET,
    TOK_RBRACKET,
    TOK_PLUS,
    TOK_MINUS,
    TOK_STAR,
    TOK_SLASH,
    TOK_FLOORDIV,
    TOK_PERCENT,
    TOK_ASSIGN,
    TOK_EQ,
    TOK_NEQ,
    TOK_LT,
    TOK_LTE,
    TOK_GT,
    TOK_GTE,
    /* Keywords */
    TOK_KW_FN,
    TOK_KW_DEF,
    TOK_KW_STRUCT,
    TOK_KW_LET,
    TOK_KW_VAR,
    TOK_KW_IF,
    TOK_KW_ELIF,
    TOK_KW_ELSE,
    TOK_KW_FOR,
    TOK_KW_IN,
    TOK_KW_WHILE,
    TOK_KW_BREAK,
    TOK_KW_CONTINUE,
    TOK_KW_RETURN,
    TOK_KW_LAUNCH,
    TOK_KW_AND,
    TOK_KW_OR,
    TOK_KW_NOT,
    TOK_KW_TRUE,
    TOK_KW_FALSE,
} zc_tok_kind_t;

typedef struct {
    zc_tok_kind_t kind;
    int line;
    int col;
    int64_t ival;
    double fval;
    char text[ZC_MAX_STR];
} zc_tok_t;

typedef struct {
    zc_tok_t *data;
    int count;
    int cap;
} zc_tok_vec_t;

static void tok_push(zc_tok_vec_t *v, zc_tok_t t) {
    if (v->count >= v->cap) {
        int ncap = v->cap ? v->cap * 2 : 512;
        zc_tok_t *nd = (zc_tok_t *)realloc(v->data, (size_t)ncap * sizeof(zc_tok_t));
        if (!nd) return;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->count++] = t;
}

static zc_tok_kind_t lookup_kw(const char *s) {
    if (strcmp(s, "fn") == 0) return TOK_KW_FN;
    if (strcmp(s, "def") == 0) return TOK_KW_DEF;
    if (strcmp(s, "struct") == 0) return TOK_KW_STRUCT;
    if (strcmp(s, "let") == 0) return TOK_KW_LET;
    if (strcmp(s, "var") == 0) return TOK_KW_VAR;
    if (strcmp(s, "if") == 0) return TOK_KW_IF;
    if (strcmp(s, "elif") == 0) return TOK_KW_ELIF;
    if (strcmp(s, "else") == 0) return TOK_KW_ELSE;
    if (strcmp(s, "for") == 0) return TOK_KW_FOR;
    if (strcmp(s, "in") == 0) return TOK_KW_IN;
    if (strcmp(s, "while") == 0) return TOK_KW_WHILE;
    if (strcmp(s, "break") == 0) return TOK_KW_BREAK;
    if (strcmp(s, "continue") == 0) return TOK_KW_CONTINUE;
    if (strcmp(s, "return") == 0) return TOK_KW_RETURN;
    if (strcmp(s, "launch") == 0) return TOK_KW_LAUNCH;
    if (strcmp(s, "and") == 0) return TOK_KW_AND;
    if (strcmp(s, "or") == 0) return TOK_KW_OR;
    if (strcmp(s, "not") == 0) return TOK_KW_NOT;
    if (strcmp(s, "True") == 0 || strcmp(s, "true") == 0) return TOK_KW_TRUE;
    if (strcmp(s, "False") == 0 || strcmp(s, "false") == 0) return TOK_KW_FALSE;
    return TOK_IDENT;
}

static bool tokenize(const char *src, zc_tok_vec_t *out, char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    int indent_stack[64];
    int indent_top = 0;
    indent_stack[0] = 0;

    int paren_depth = 0;
    int line = 1;
    int col = 1;
    const char *p = src;
    bool at_line_start = true;

    while (*p) {
        if (at_line_start && paren_depth == 0) {
            int spaces = 0;
            const char *q = p;
            while (*q == ' ' || *q == '\t') {
                spaces += (*q == '\t') ? 4 : 1;
                q++;
            }
            if (*q == '\r') q++;
            if (*q == '\n' || *q == '#' || *q == '\0') {
                while (*q && *q != '\n') q++;
                if (*q == '\n') {
                    q++;
                    line++;
                    col = 1;
                }
                p = q;
                continue;
            }
            p = q;
            col = spaces + 1;
            at_line_start = false;

            if (spaces > indent_stack[indent_top]) {
                if (indent_top + 1 >= 64) {
                    snprintf(err_buf, err_cap, "Line %d: indentation depth exceeded.", line);
                    return false;
                }
                indent_stack[++indent_top] = spaces;
                zc_tok_t t = {TOK_INDENT, line, col, 0, 0.0, ""};
                tok_push(out, t);
            } else {
                while (spaces < indent_stack[indent_top]) {
                    indent_top--;
                    zc_tok_t t = {TOK_DEDENT, line, col, 0, 0.0, ""};
                    tok_push(out, t);
                }
                if (spaces != indent_stack[indent_top]) {
                    snprintf(err_buf, err_cap, "Line %d: inconsistent dedent (got %d spaces).", line, spaces);
                    return false;
                }
            }
        }

        char c = *p;
        if (c == ' ' || c == '\t' || c == '\r') {
            p++;
            col++;
            continue;
        }
        if (c == '#') {
            while (*p && *p != '\n') p++;
            continue;
        }
        if (c == '\n') {
            if (paren_depth == 0) {
                if (out->count > 0 && out->data[out->count - 1].kind != TOK_NEWLINE &&
                    out->data[out->count - 1].kind != TOK_INDENT &&
                    out->data[out->count - 1].kind != TOK_DEDENT) {
                    zc_tok_t t = {TOK_NEWLINE, line, col, 0, 0.0, ""};
                    tok_push(out, t);
                }
                at_line_start = true;
            }
            p++;
            line++;
            col = 1;
            continue;
        }

        int scol = col;
        if (c == '"' || c == '\'') {
            char quote = c;
            p++;
            col++;
            zc_tok_t t = {TOK_STR, line, scol, 0, 0.0, ""};
            int k = 0;
            while (*p && *p != quote) {
                char ch = *p++;
                col++;
                if (ch == '\\' && *p) {
                    char esc = *p++;
                    col++;
                    if (esc == 'n') ch = '\n';
                    else if (esc == 't') ch = '\t';
                    else if (esc == 'r') ch = '\r';
                    else if (esc == '"') ch = '"';
                    else if (esc == '\'') ch = '\'';
                    else if (esc == '\\') ch = '\\';
                    else ch = esc;
                }
                if (k + 1 < ZC_MAX_STR) t.text[k++] = ch;
            }
            if (*p != quote) {
                snprintf(err_buf, err_cap, "Line %d:%d: unterminated string literal.", line, scol);
                return false;
            }
            p++;
            col++;
            t.text[k] = '\0';
            tok_push(out, t);
            continue;
        }

        if (isdigit((unsigned char)c)) {
            const char *start = p;
            bool is_float = false;
            while (isdigit((unsigned char)*p)) { p++; col++; }
            if (*p == '.' && isdigit((unsigned char)p[1])) {
                is_float = true;
                p++; col++;
                while (isdigit((unsigned char)*p)) { p++; col++; }
            }
            if (*p == 'e' || *p == 'E') {
                is_float = true;
                p++; col++;
                if (*p == '+' || *p == '-') { p++; col++; }
                while (isdigit((unsigned char)*p)) { p++; col++; }
            }
            zc_tok_t t = {is_float ? TOK_FLOAT : TOK_INT, line, scol, 0, 0.0, ""};
            size_t len = (size_t)(p - start);
            if (len >= ZC_MAX_STR) len = ZC_MAX_STR - 1;
            memcpy(t.text, start, len);
            t.text[len] = '\0';
            if (is_float) t.fval = strtod(t.text, NULL);
            else t.ival = strtoll(t.text, NULL, 10);
            tok_push(out, t);
            continue;
        }

        if (isalpha((unsigned char)c) || c == '_') {
            const char *start = p;
            while (isalnum((unsigned char)*p) || *p == '_') { p++; col++; }
            size_t len = (size_t)(p - start);
            zc_tok_t t = {TOK_IDENT, line, scol, 0, 0.0, ""};
            if (len >= ZC_MAX_STR) len = ZC_MAX_STR - 1;
            memcpy(t.text, start, len);
            t.text[len] = '\0';
            t.kind = lookup_kw(t.text);
            tok_push(out, t);
            continue;
        }

        /* Two-char operators */
        if (c == '-' && p[1] == '>') {
            zc_tok_t t = {TOK_ARROW, line, scol, 0, 0.0, "->"};
            tok_push(out, t); p += 2; col += 2; continue;
        }
        if (c == '/' && p[1] == '/') {
            zc_tok_t t = {TOK_FLOORDIV, line, scol, 0, 0.0, "//"};
            tok_push(out, t); p += 2; col += 2; continue;
        }
        if (c == '=' && p[1] == '=') {
            zc_tok_t t = {TOK_EQ, line, scol, 0, 0.0, "=="};
            tok_push(out, t); p += 2; col += 2; continue;
        }
        if (c == '!' && p[1] == '=') {
            zc_tok_t t = {TOK_NEQ, line, scol, 0, 0.0, "!="};
            tok_push(out, t); p += 2; col += 2; continue;
        }
        if (c == '<' && p[1] == '=') {
            zc_tok_t t = {TOK_LTE, line, scol, 0, 0.0, "<="};
            tok_push(out, t); p += 2; col += 2; continue;
        }
        if (c == '>' && p[1] == '=') {
            zc_tok_t t = {TOK_GTE, line, scol, 0, 0.0, ">="};
            tok_push(out, t); p += 2; col += 2; continue;
        }

        zc_tok_t t = {TOK_EOF, line, scol, 0, 0.0, ""};
        t.text[0] = c;
        t.text[1] = '\0';
        switch (c) {
            case '@': t.kind = TOK_AT; break;
            case ':': t.kind = TOK_COLON; break;
            case ',': t.kind = TOK_COMMA; break;
            case '.': t.kind = TOK_DOT; break;
            case '(': t.kind = TOK_LPAREN; paren_depth++; break;
            case ')': t.kind = TOK_RPAREN; if (paren_depth > 0) paren_depth--; break;
            case '[': t.kind = TOK_LBRACKET; paren_depth++; break;
            case ']': t.kind = TOK_RBRACKET; if (paren_depth > 0) paren_depth--; break;
            case '+': t.kind = TOK_PLUS; break;
            case '-': t.kind = TOK_MINUS; break;
            case '*': t.kind = TOK_STAR; break;
            case '/': t.kind = TOK_SLASH; break;
            case '%': t.kind = TOK_PERCENT; break;
            case '=': t.kind = TOK_ASSIGN; break;
            case '<': t.kind = TOK_LT; break;
            case '>': t.kind = TOK_GT; break;
            default:
                snprintf(err_buf, err_cap, "Line %d:%d: unexpected character '%c'.", line, scol, c);
                return false;
        }
        tok_push(out, t);
        p++;
        col++;
    }

    if (out->count > 0 && out->data[out->count - 1].kind != TOK_NEWLINE &&
        out->data[out->count - 1].kind != TOK_DEDENT) {
        zc_tok_t nl = {TOK_NEWLINE, line, col, 0, 0.0, ""};
        tok_push(out, nl);
    }
    while (indent_top > 0) {
        indent_top--;
        zc_tok_t dd = {TOK_DEDENT, line, col, 0, 0.0, ""};
        tok_push(out, dd);
    }
    zc_tok_t eof = {TOK_EOF, line, col, 0, 0.0, ""};
    tok_push(out, eof);
    return true;
}

/* --- Module arena helpers --- */

void zc_module_init(zc_module_t *mod, const char *filename) {
    memset(mod, 0, sizeof(*mod));
    snprintf(mod->filename, sizeof(mod->filename), "%s", filename ? filename : "<memory>");
    mod->expr_cap = 131072;
    mod->expr_pool = (zc_expr_t *)calloc((size_t)mod->expr_cap, sizeof(zc_expr_t));
    mod->stmt_cap = 32768;
    mod->stmt_pool = (zc_stmt_t *)calloc((size_t)mod->stmt_cap, sizeof(zc_stmt_t));
    mod->stmt_ptr_cap = 65536;
    mod->stmt_ptr_pool = (zc_stmt_t **)calloc((size_t)mod->stmt_ptr_cap, sizeof(zc_stmt_t *));
}

void zc_module_free(zc_module_t *mod) {
    if (!mod) return;
    free(mod->expr_pool);
    free(mod->stmt_pool);
    free(mod->stmt_ptr_pool);
    memset(mod, 0, sizeof(*mod));
}

static zc_expr_t *alloc_expr(zc_module_t *m, zc_expr_kind_t k, int line, int col) {
    if (m->expr_used >= m->expr_cap) return NULL;
    zc_expr_t *e = &m->expr_pool[m->expr_used++];
    memset(e, 0, sizeof(*e));
    e->kind = k;
    e->line = line;
    e->col = col;
    return e;
}

static zc_stmt_t *alloc_stmt(zc_module_t *m, zc_stmt_kind_t k, int line, int col) {
    if (m->stmt_used >= m->stmt_cap) return NULL;
    zc_stmt_t *s = &m->stmt_pool[m->stmt_used++];
    memset(s, 0, sizeof(*s));
    s->kind = k;
    s->line = line;
    s->col = col;
    return s;
}

static zc_stmt_t **alloc_stmt_list(zc_module_t *m, zc_stmt_t **tmp, int n) {
    if (n <= 0) return NULL;
    if (m->stmt_ptr_used + n > m->stmt_ptr_cap) return NULL;
    zc_stmt_t **dst = &m->stmt_ptr_pool[m->stmt_ptr_used];
    memcpy(dst, tmp, (size_t)n * sizeof(zc_stmt_t *));
    m->stmt_ptr_used += n;
    return dst;
}

bool zc_lookup_const(const zc_module_t *mod, const char *name, int64_t *out_val) {
    for (int i = 0; i < mod->n_consts; ++i) {
        if (strcmp(mod->consts[i].name, name) == 0) {
            *out_val = mod->consts[i].value;
            return true;
        }
    }
    return false;
}

const zc_kernel_t *zc_find_kernel(const zc_module_t *mod, const char *name) {
    for (int i = 0; i < mod->n_kernels; ++i) {
        if (strcmp(mod->kernels[i].name, name) == 0) return &mod->kernels[i];
    }
    return NULL;
}

const zc_struct_t *zc_find_struct(const zc_module_t *mod, const char *name) {
    for (int i = 0; i < mod->n_structs; ++i) {
        if (strcmp(mod->structs[i].name, name) == 0) return &mod->structs[i];
    }
    return NULL;
}

/* --- Recursive-descent parser --- */

typedef struct {
    zc_tok_t *toks;
    int count;
    int pos;
    zc_module_t *mod;
    char *err_buf;
    size_t err_cap;
    bool has_err;
    zc_kernel_t *cur_kernel;
} zc_parser_t;

static zc_tok_t *peek(zc_parser_t *p) { return &p->toks[p->pos < p->count ? p->pos : p->count - 1]; }
static zc_tok_t *peek2(zc_parser_t *p) { return &p->toks[(p->pos + 1) < p->count ? (p->pos + 1) : p->count - 1]; }
static zc_tok_t *advance(zc_parser_t *p) { zc_tok_t *t = peek(p); if (p->pos < p->count - 1) p->pos++; return t; }

static void p_error(zc_parser_t *p, const zc_tok_t *t, const char *fmt, ...) {
    if (p->has_err) return;
    p->has_err = true;
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    snprintf(p->err_buf, p->err_cap, "%s:%d:%d: %s", p->mod->filename, t->line, t->col, msg);
}

static bool expect(zc_parser_t *p, zc_tok_kind_t k, const char *what) {
    if (peek(p)->kind == k) {
        advance(p);
        return true;
    }
    p_error(p, peek(p), "expected %s, got '%s'", what, peek(p)->text);
    return false;
}

static void skip_newlines(zc_parser_t *p) {
    while (peek(p)->kind == TOK_NEWLINE) advance(p);
}

static zc_expr_t *parse_expr(zc_parser_t *p);
static zc_stmt_t **parse_block(zc_parser_t *p, int *out_n);

static bool eval_const_expr(const zc_module_t *m, const zc_expr_t *e, int64_t *out) {
    if (!e) return false;
    if (e->kind == ZEX_INT) { *out = e->ival; return true; }
    if (e->kind == ZEX_VAR) return zc_lookup_const(m, e->name, out);
    if (e->kind == ZEX_UNARY && strcmp(e->op, "-") == 0) {
        int64_t v = 0;
        if (!eval_const_expr(m, e->lhs, &v)) return false;
        *out = -v;
        return true;
    }
    if (e->kind == ZEX_BINOP) {
        int64_t l = 0, r = 0;
        if (!eval_const_expr(m, e->lhs, &l) || !eval_const_expr(m, e->rhs, &r)) return false;
        if (strcmp(e->op, "+") == 0) { *out = l + r; return true; }
        if (strcmp(e->op, "-") == 0) { *out = l - r; return true; }
        if (strcmp(e->op, "*") == 0) { *out = l * r; return true; }
        if (strcmp(e->op, "//") == 0 && r != 0) { *out = l / r; return true; }
        if (strcmp(e->op, "%") == 0 && r != 0) { *out = l % r; return true; }
    }
    return false;
}

static void zc_copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static bool parse_type_name(zc_parser_t *p, zc_type_t *out_ty, char *struct_name, size_t sn_cap) {
    if (struct_name && sn_cap > 0) struct_name[0] = '\0';
    zc_tok_t *t = peek(p);
    if (t->kind != TOK_IDENT) {
        p_error(p, t, "expected type name");
        return false;
    }
    advance(p);
    if (strcmp(t->text, "dim") == 0) { *out_ty = ZTY_DIM; return true; }
    if (strcmp(t->text, "i32") == 0) { *out_ty = ZTY_I32; return true; }
    if (strcmp(t->text, "i64") == 0) { *out_ty = ZTY_I64; return true; }
    if (strcmp(t->text, "f32") == 0) { *out_ty = ZTY_F32; return true; }
    if (strcmp(t->text, "bool") == 0) { *out_ty = ZTY_BOOL; return true; }
    if (strcmp(t->text, "str") == 0) { *out_ty = ZTY_STR; return true; }
    if (strcmp(t->text, "StrBuf") == 0) { *out_ty = ZTY_STRBUF; return true; }
    if (strcmp(t->text, "IVec") == 0) { *out_ty = ZTY_IVEC; return true; }
    if (strcmp(t->text, "void") == 0) { *out_ty = ZTY_VOID; return true; }
    if (strcmp(t->text, "Tensor") == 0 || strcmp(t->text, "TensorF32") == 0) { *out_ty = ZTY_TENSOR_F32; return true; }
    if (strcmp(t->text, "TensorBF16") == 0) { *out_ty = ZTY_TENSOR_BF16; return true; }
    if (strcmp(t->text, "TensorFP16") == 0) { *out_ty = ZTY_TENSOR_FP16; return true; }
    *out_ty = ZTY_STRUCT;
    if (struct_name && sn_cap > 0) zc_copy_str(struct_name, sn_cap, t->text);
    return true;
}

static zc_expr_t *parse_primary(zc_parser_t *p) {
    zc_tok_t *t = peek(p);
    if (t->kind == TOK_INT) {
        advance(p);
        zc_expr_t *e = alloc_expr(p->mod, ZEX_INT, t->line, t->col);
        if (e) e->ival = t->ival;
        return e;
    }
    if (t->kind == TOK_FLOAT) {
        advance(p);
        zc_expr_t *e = alloc_expr(p->mod, ZEX_FLOAT, t->line, t->col);
        if (e) e->fval = t->fval;
        return e;
    }
    if (t->kind == TOK_STR) {
        advance(p);
        zc_expr_t *e = alloc_expr(p->mod, ZEX_STR, t->line, t->col);
        if (e) snprintf(e->sval, sizeof(e->sval), "%s", t->text);
        return e;
    }
    if (t->kind == TOK_KW_TRUE || t->kind == TOK_KW_FALSE) {
        advance(p);
        zc_expr_t *e = alloc_expr(p->mod, ZEX_BOOL, t->line, t->col);
        if (e) e->bval = (t->kind == TOK_KW_TRUE);
        return e;
    }
    if (t->kind == TOK_KW_LAUNCH) {
        advance(p);
        zc_tok_t *kname = peek(p);
        if (kname->kind != TOK_IDENT) {
            p_error(p, kname, "expected kernel name after `launch`");
            return NULL;
        }
        advance(p);
        if (!expect(p, TOK_LPAREN, "'('")) return NULL;
        zc_expr_t *e = alloc_expr(p->mod, ZEX_LAUNCH, t->line, t->col);
        if (!e) return NULL;
        zc_copy_str(e->name, sizeof(e->name), kname->text);
        while (!p->has_err && peek(p)->kind != TOK_RPAREN && peek(p)->kind != TOK_EOF) {
            if (e->n_args >= ZC_MAX_ARGS) { p_error(p, peek(p), "too many launch arguments"); return NULL; }
            e->args[e->n_args++] = parse_expr(p);
            if (peek(p)->kind == TOK_COMMA) advance(p);
            else break;
        }
        expect(p, TOK_RPAREN, "')'");
        return e;
    }
    if (t->kind == TOK_IDENT) {
        advance(p);
        zc_expr_t *e = alloc_expr(p->mod, ZEX_VAR, t->line, t->col);
        if (e) zc_copy_str(e->name, sizeof(e->name), t->text);
        return e;
    }
    if (t->kind == TOK_LPAREN) {
        advance(p);
        zc_expr_t *e = parse_expr(p);
        expect(p, TOK_RPAREN, "')'");
        return e;
    }
    p_error(p, t, "unexpected token '%s' in expression", t->text);
    return NULL;
}

static zc_expr_t *parse_postfix(zc_parser_t *p) {
    zc_expr_t *e = parse_primary(p);
    while (!p->has_err && e) {
        if (peek(p)->kind == TOK_LPAREN && e->kind == ZEX_VAR) {
            zc_tok_t *lp = advance(p);
            zc_expr_t *call = alloc_expr(p->mod, ZEX_CALL, lp->line, lp->col);
            if (!call) return NULL;
            snprintf(call->name, sizeof(call->name), "%s", e->name);
            if (p->cur_kernel) {
                if (strcmp(call->name, "block_sum") == 0) p->cur_kernel->uses_block_sum = true;
                if (strcmp(call->name, "block_max") == 0) p->cur_kernel->uses_block_max = true;
                if (strcmp(call->name, "load4") == 0 || strcmp(call->name, "store4") == 0) p->cur_kernel->uses_vec4 = true;
                if (strcmp(call->name, "mma_tile16") == 0) {
                    p->cur_kernel->uses_tile_mma = true;
                    p->cur_kernel->uses_vec4 = true;
                }
                if (strcmp(call->name, "mma_tile64x128") == 0) {
                    p->cur_kernel->uses_tile_mma64x128 = true;
                    p->cur_kernel->uses_vec4 = true;
                }
            }
            while (!p->has_err && peek(p)->kind != TOK_RPAREN && peek(p)->kind != TOK_EOF) {
                if (call->n_args >= ZC_MAX_ARGS) { p_error(p, peek(p), "too many call arguments"); return NULL; }
                call->args[call->n_args++] = parse_expr(p);
                if (peek(p)->kind == TOK_COMMA) advance(p);
                else break;
            }
            expect(p, TOK_RPAREN, "')'");
            e = call;
        } else if (peek(p)->kind == TOK_LBRACKET) {
            zc_tok_t *lb = advance(p);
            zc_expr_t *idx = alloc_expr(p->mod, ZEX_INDEX, lb->line, lb->col);
            if (!idx) return NULL;
            idx->lhs = e;
            if (e->kind == ZEX_VAR) snprintf(idx->name, sizeof(idx->name), "%s", e->name);
            while (!p->has_err && peek(p)->kind != TOK_RBRACKET && peek(p)->kind != TOK_EOF) {
                if (idx->n_args >= ZC_MAX_DIMS) { p_error(p, peek(p), "too many index dimensions"); return NULL; }
                idx->args[idx->n_args++] = parse_expr(p);
                if (peek(p)->kind == TOK_COMMA) advance(p);
                else break;
            }
            expect(p, TOK_RBRACKET, "']'");
            e = idx;
        } else if (peek(p)->kind == TOK_DOT) {
            zc_tok_t *dt = advance(p);
            zc_tok_t *fld = peek(p);
            if (fld->kind != TOK_IDENT) {
                p_error(p, fld, "expected field name after '.'");
                return NULL;
            }
            advance(p);
            zc_expr_t *fe = alloc_expr(p->mod, ZEX_FIELD, dt->line, dt->col);
            if (!fe) return NULL;
            fe->lhs = e;
            zc_copy_str(fe->name, sizeof(fe->name), fld->text);
            e = fe;
        } else {
            break;
        }
    }
    return e;
}

static zc_expr_t *parse_unary(zc_parser_t *p) {
    zc_tok_t *t = peek(p);
    if (t->kind == TOK_MINUS || t->kind == TOK_KW_NOT) {
        advance(p);
        zc_expr_t *op = parse_unary(p);
        zc_expr_t *u = alloc_expr(p->mod, ZEX_UNARY, t->line, t->col);
        if (!u) return NULL;
        snprintf(u->op, sizeof(u->op), "%s", t->kind == TOK_MINUS ? "-" : "not");
        u->lhs = op;
        return u;
    }
    return parse_postfix(p);
}

static zc_expr_t *parse_mul(zc_parser_t *p) {
    zc_expr_t *lhs = parse_unary(p);
    while (!p->has_err && (peek(p)->kind == TOK_STAR || peek(p)->kind == TOK_SLASH ||
                           peek(p)->kind == TOK_FLOORDIV || peek(p)->kind == TOK_PERCENT)) {
        zc_tok_t *op = advance(p);
        zc_expr_t *rhs = parse_unary(p);
        zc_expr_t *b = alloc_expr(p->mod, ZEX_BINOP, op->line, op->col);
        if (!b) return NULL;
        zc_copy_str(b->op, sizeof(b->op), op->text);
        b->lhs = lhs;
        b->rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static zc_expr_t *parse_add(zc_parser_t *p) {
    zc_expr_t *lhs = parse_mul(p);
    while (!p->has_err && (peek(p)->kind == TOK_PLUS || peek(p)->kind == TOK_MINUS)) {
        zc_tok_t *op = advance(p);
        zc_expr_t *rhs = parse_mul(p);
        zc_expr_t *b = alloc_expr(p->mod, ZEX_BINOP, op->line, op->col);
        if (!b) return NULL;
        zc_copy_str(b->op, sizeof(b->op), op->text);
        b->lhs = lhs;
        b->rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static bool is_cmp_tok(zc_tok_kind_t k) {
    return k == TOK_EQ || k == TOK_NEQ || k == TOK_LT || k == TOK_LTE || k == TOK_GT || k == TOK_GTE;
}

static zc_expr_t *parse_cmp(zc_parser_t *p) {
    zc_expr_t *lhs = parse_add(p);
    if (!is_cmp_tok(peek(p)->kind)) return lhs;
    zc_expr_t *acc = NULL;
    zc_expr_t *cur_l = lhs;
    while (!p->has_err && is_cmp_tok(peek(p)->kind)) {
        zc_tok_t *op = advance(p);
        zc_expr_t *rhs = parse_add(p);
        zc_expr_t *cmp = alloc_expr(p->mod, ZEX_BINOP, op->line, op->col);
        if (!cmp) return NULL;
        zc_copy_str(cmp->op, sizeof(cmp->op), op->text);
        cmp->lhs = cur_l;
        cmp->rhs = rhs;
        if (!acc) {
            acc = cmp;
        } else {
            zc_expr_t *and_e = alloc_expr(p->mod, ZEX_BINOP, op->line, op->col);
            if (!and_e) return NULL;
            snprintf(and_e->op, sizeof(and_e->op), "and");
            and_e->lhs = acc;
            and_e->rhs = cmp;
            acc = and_e;
        }
        cur_l = rhs;
    }
    return acc;
}

static zc_expr_t *parse_and(zc_parser_t *p) {
    zc_expr_t *lhs = parse_cmp(p);
    while (!p->has_err && peek(p)->kind == TOK_KW_AND) {
        zc_tok_t *op = advance(p);
        zc_expr_t *rhs = parse_cmp(p);
        zc_expr_t *b = alloc_expr(p->mod, ZEX_BINOP, op->line, op->col);
        if (!b) return NULL;
        snprintf(b->op, sizeof(b->op), "and");
        b->lhs = lhs;
        b->rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static zc_expr_t *parse_or(zc_parser_t *p) {
    zc_expr_t *lhs = parse_and(p);
    while (!p->has_err && peek(p)->kind == TOK_KW_OR) {
        zc_tok_t *op = advance(p);
        zc_expr_t *rhs = parse_and(p);
        zc_expr_t *b = alloc_expr(p->mod, ZEX_BINOP, op->line, op->col);
        if (!b) return NULL;
        snprintf(b->op, sizeof(b->op), "or");
        b->lhs = lhs;
        b->rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static zc_expr_t *parse_expr(zc_parser_t *p) {
    zc_expr_t *e = parse_or(p);
    if (!p->has_err && peek(p)->kind == TOK_KW_IF) {
        zc_tok_t *ift = advance(p);
        zc_expr_t *cond = parse_or(p);
        if (!expect(p, TOK_KW_ELSE, "'else'")) return NULL;
        zc_expr_t *else_e = parse_expr(p);
        zc_expr_t *sel = alloc_expr(p->mod, ZEX_SELECT, ift->line, ift->col);
        if (!sel) return NULL;
        sel->cond = cond;
        sel->lhs = e;
        sel->rhs = else_e;
        return sel;
    }
    return e;
}

static zc_stmt_t *parse_stmt(zc_parser_t *p) {
    zc_tok_t *t = peek(p);

    if (t->kind == TOK_KW_LET || t->kind == TOK_KW_VAR) {
        bool is_let = (t->kind == TOK_KW_LET);
        advance(p);
        zc_tok_t *nm = peek(p);
        if (nm->kind != TOK_IDENT) { p_error(p, nm, "expected variable name"); return NULL; }
        advance(p);
        zc_stmt_t *st = alloc_stmt(p->mod, is_let ? ZST_LET : ZST_VAR, t->line, t->col);
        if (!st) return NULL;
        zc_copy_str(st->name, sizeof(st->name), nm->text);
        if (peek(p)->kind == TOK_COLON) {
            advance(p);
            st->has_decl_ty = true;
            parse_type_name(p, &st->decl_ty, st->struct_type_name, sizeof(st->struct_type_name));
        }
        if (!expect(p, TOK_ASSIGN, "'='")) return NULL;
        st->expr = parse_expr(p);
        skip_newlines(p);
        return st;
    }

    if (t->kind == TOK_KW_RETURN) {
        advance(p);
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_RETURN, t->line, t->col);
        if (!st) return NULL;
        if (peek(p)->kind != TOK_NEWLINE && peek(p)->kind != TOK_DEDENT && peek(p)->kind != TOK_EOF) {
            st->expr = parse_expr(p);
        }
        skip_newlines(p);
        return st;
    }

    if (t->kind == TOK_KW_IF) {
        advance(p);
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_IF, t->line, t->col);
        if (!st) return NULL;
        st->cond = parse_expr(p);
        if (!expect(p, TOK_COLON, "':'")) return NULL;
        st->then_body = parse_block(p, &st->n_then);

        zc_stmt_t *cur_if = st;
        while (!p->has_err && peek(p)->kind == TOK_KW_ELIF) {
            zc_tok_t *et = advance(p);
            zc_stmt_t *elif_st = alloc_stmt(p->mod, ZST_IF, et->line, et->col);
            if (!elif_st) return NULL;
            elif_st->cond = parse_expr(p);
            if (!expect(p, TOK_COLON, "':'")) return NULL;
            elif_st->then_body = parse_block(p, &elif_st->n_then);
            zc_stmt_t *arr[1] = {elif_st};
            cur_if->else_body = alloc_stmt_list(p->mod, arr, 1);
            cur_if->n_else = 1;
            cur_if = elif_st;
        }
        if (!p->has_err && peek(p)->kind == TOK_KW_ELSE) {
            advance(p);
            if (!expect(p, TOK_COLON, "':'")) return NULL;
            cur_if->else_body = parse_block(p, &cur_if->n_else);
        }
        return st;
    }

    if (t->kind == TOK_KW_BREAK) {
        advance(p);
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_BREAK, t->line, t->col);
        skip_newlines(p);
        return st;
    }

    if (t->kind == TOK_KW_CONTINUE) {
        advance(p);
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_CONTINUE, t->line, t->col);
        skip_newlines(p);
        return st;
    }

    if (t->kind == TOK_KW_WHILE) {
        advance(p);
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_WHILE, t->line, t->col);
        if (!st) return NULL;
        st->cond = parse_expr(p);
        if (!expect(p, TOK_COLON, "':'")) return NULL;
        st->then_body = parse_block(p, &st->n_then);
        return st;
    }

    if (t->kind == TOK_KW_FOR) {
        advance(p);
        zc_tok_t *lv = peek(p);
        if (lv->kind != TOK_IDENT) { p_error(p, lv, "expected loop variable"); return NULL; }
        advance(p);
        if (!expect(p, TOK_KW_IN, "'in'")) return NULL;
        zc_tok_t *rg = peek(p);
        if (rg->kind != TOK_IDENT || strcmp(rg->text, "range") != 0) {
            p_error(p, rg, "expected `range(...)` in for loop");
            return NULL;
        }
        advance(p);
        if (!expect(p, TOK_LPAREN, "'('")) return NULL;
        zc_expr_t *rargs[3] = {NULL, NULL, NULL};
        int nr = 0;
        while (!p->has_err && peek(p)->kind != TOK_RPAREN && nr < 3) {
            rargs[nr++] = parse_expr(p);
            if (peek(p)->kind == TOK_COMMA) advance(p);
            else break;
        }
        if (!expect(p, TOK_RPAREN, "')'")) return NULL;
        if (!expect(p, TOK_COLON, "':'")) return NULL;
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_FOR, t->line, t->col);
        if (!st) return NULL;
        zc_copy_str(st->name, sizeof(st->name), lv->text);
        if (nr == 1) {
            st->start = alloc_expr(p->mod, ZEX_INT, t->line, t->col);
            st->start->ival = 0;
            st->stop = rargs[0];
            st->step = 1;
        } else if (nr == 2) {
            st->start = rargs[0];
            st->stop = rargs[1];
            st->step = 1;
        } else if (nr == 3) {
            st->start = rargs[0];
            st->stop = rargs[1];
            if (!eval_const_expr(p->mod, rargs[2], &st->step) || st->step <= 0) {
                p_error(p, t, "for-loop step must be a positive compile-time constant");
                return NULL;
            }
        } else {
            p_error(p, t, "range() requires 1, 2, or 3 arguments");
            return NULL;
        }
        st->then_body = parse_block(p, &st->n_then);
        return st;
    }

    /* Parse LHS expression to distinguish assignment / requires / shared / expression statement */
    zc_expr_t *lhs = parse_expr(p);
    if (!lhs || p->has_err) return NULL;

    if (peek(p)->kind == TOK_ASSIGN) {
        zc_tok_t *eq = advance(p);
        zc_expr_t *rhs = parse_expr(p);
        skip_newlines(p);
        if (!rhs || p->has_err) return NULL;

        /* shared(f32, d0, ...) */
        if (lhs->kind == ZEX_VAR && rhs->kind == ZEX_CALL && strcmp(rhs->name, "shared") == 0) {
            zc_stmt_t *st = alloc_stmt(p->mod, ZST_SHARED, eq->line, eq->col);
            if (!st) return NULL;
            snprintf(st->name, sizeof(st->name), "%s", lhs->name);
            for (int i = 1; i < rhs->n_args && st->n_shared_dims < ZC_MAX_DIMS; ++i) {
                int64_t dv = 0;
                if (!eval_const_expr(p->mod, rhs->args[i], &dv) || dv <= 0) {
                    p_error(p, eq, "shared() dimensions must be positive compile-time constants");
                    return NULL;
                }
                st->shared_dims[st->n_shared_dims++] = dv;
            }
            return st;
        }
        if (lhs->kind == ZEX_VAR) {
            zc_stmt_t *st = alloc_stmt(p->mod, ZST_ASSIGN, eq->line, eq->col);
            if (!st) return NULL;
            snprintf(st->name, sizeof(st->name), "%s", lhs->name);
            st->expr = rhs;
            return st;
        }
        if (lhs->kind == ZEX_INDEX) {
            zc_stmt_t *st = alloc_stmt(p->mod, ZST_INDEX_ASSIGN, eq->line, eq->col);
            if (!st) return NULL;
            snprintf(st->name, sizeof(st->name), "%s", lhs->name);
            st->n_indices = lhs->n_args;
            for (int i = 0; i < lhs->n_args; ++i) st->indices[i] = lhs->args[i];
            st->expr = rhs;
            return st;
        }
        if (lhs->kind == ZEX_FIELD && lhs->lhs && lhs->lhs->kind == ZEX_VAR) {
            zc_stmt_t *st = alloc_stmt(p->mod, ZST_FIELD_ASSIGN, eq->line, eq->col);
            if (!st) return NULL;
            snprintf(st->name, sizeof(st->name), "%s", lhs->lhs->name);
            snprintf(st->field, sizeof(st->field), "%s", lhs->name);
            st->expr = rhs;
            return st;
        }
        p_error(p, eq, "invalid assignment target");
        return NULL;
    }

    skip_newlines(p);
    if (lhs->kind == ZEX_CALL && strcmp(lhs->name, "requires") == 0 && lhs->n_args == 1) {
        zc_stmt_t *st = alloc_stmt(p->mod, ZST_REQUIRES, lhs->line, lhs->col);
        if (!st) return NULL;
        st->expr = lhs->args[0];
        return st;
    }

    zc_stmt_t *st = alloc_stmt(p->mod, ZST_EXPR, lhs->line, lhs->col);
    if (!st) return NULL;
    st->expr = lhs;
    return st;
}

static zc_stmt_t **parse_block(zc_parser_t *p, int *out_n) {
    *out_n = 0;
    skip_newlines(p);
    if (!expect(p, TOK_INDENT, "indented block")) return NULL;
    zc_stmt_t *tmp[ZC_MAX_STMTS];
    int n = 0;
    while (!p->has_err && peek(p)->kind != TOK_DEDENT && peek(p)->kind != TOK_EOF) {
        skip_newlines(p);
        if (peek(p)->kind == TOK_DEDENT || peek(p)->kind == TOK_EOF) break;
        if (n >= ZC_MAX_STMTS) { p_error(p, peek(p), "block exceeds max statements"); return NULL; }
        zc_stmt_t *st = parse_stmt(p);
        if (st) tmp[n++] = st;
    }
    if (!p->has_err) expect(p, TOK_DEDENT, "dedent");
    *out_n = n;
    return alloc_stmt_list(p->mod, tmp, n);
}

static bool parse_kernel_param(zc_parser_t *p, zc_param_t *out) {
    memset(out, 0, sizeof(*out));
    zc_tok_t *nm = peek(p);
    if (nm->kind != TOK_IDENT) { p_error(p, nm, "expected parameter name"); return false; }
    zc_copy_str(out->name, sizeof(out->name), nm->text);
    out->line = nm->line;
    advance(p);
    if (!expect(p, TOK_COLON, "':'")) return false;
    zc_tok_t *tyt = peek(p);
    if (tyt->kind == TOK_IDENT && (strcmp(tyt->text, "In") == 0 || strcmp(tyt->text, "Out") == 0)) {
        out->access = (strcmp(tyt->text, "In") == 0) ? ZACC_IN : ZACC_OUT;
        advance(p);
        if (!expect(p, TOK_LBRACKET, "'['")) return false;
        zc_tok_t *dt = peek(p);
        if (dt->kind != TOK_IDENT) { p_error(p, dt, "expected tensor element dtype"); return false; }
        if (strcmp(dt->text, "f32") == 0) out->ty = ZTY_TENSOR_F32;
        else if (strcmp(dt->text, "bf16") == 0) { out->ty = ZTY_TENSOR_BF16; if (p->cur_kernel) p->cur_kernel->uses_bf16 = true; }
        else if (strcmp(dt->text, "fp16") == 0) { out->ty = ZTY_TENSOR_FP16; if (p->cur_kernel) p->cur_kernel->uses_fp16 = true; }
        else { p_error(p, dt, "unsupported tensor dtype '%s'", dt->text); return false; }
        advance(p);
        while (!p->has_err && peek(p)->kind == TOK_COMMA) {
            advance(p);
            if (out->n_dims >= ZC_MAX_DIMS) { p_error(p, peek(p), "too many tensor dims"); return false; }
            zc_dim_ref_t *dr = &out->dims[out->n_dims++];
            zc_tok_t *d = peek(p);
            if (d->kind == TOK_INT) {
                dr->is_const = true;
                dr->const_val = d->ival;
                advance(p);
            } else if (d->kind == TOK_IDENT) {
                int64_t cv = 0;
                if (zc_lookup_const(p->mod, d->text, &cv)) {
                    dr->is_const = true;
                    dr->const_val = cv;
                } else {
                    dr->is_const = false;
                    zc_copy_str(dr->name, sizeof(dr->name), d->text);
                }
                advance(p);
            } else {
                p_error(p, d, "expected tensor dimension");
                return false;
            }
        }
        return expect(p, TOK_RBRACKET, "']'");
    }
    return parse_type_name(p, &out->ty, out->struct_name, sizeof(out->struct_name));
}

static bool parse_kernel_def(zc_parser_t *p) {
    if (p->mod->n_kernels >= ZC_MAX_KERNELS) { p_error(p, peek(p), "too many kernels"); return false; }
    zc_kernel_t *k = &p->mod->kernels[p->mod->n_kernels++];
    memset(k, 0, sizeof(*k));
    p->cur_kernel = k;

    expect(p, TOK_AT, "'@'");
    zc_tok_t *dec = peek(p);
    if (dec->kind != TOK_IDENT || strcmp(dec->text, "kernel") != 0) {
        p_error(p, dec, "expected `@kernel(grid=..., block=...)`");
        return false;
    }
    advance(p);
    if (!expect(p, TOK_LPAREN, "'('")) return false;
    while (!p->has_err && peek(p)->kind != TOK_RPAREN && peek(p)->kind != TOK_EOF) {
        zc_tok_t *kw = peek(p);
        if (kw->kind != TOK_IDENT) { p_error(p, kw, "expected `grid` or `block`"); return false; }
        advance(p);
        if (!expect(p, TOK_ASSIGN, "'='")) return false;
        if (!expect(p, TOK_LPAREN, "'('")) return false;
        if (strcmp(kw->text, "grid") == 0) {
            while (!p->has_err && peek(p)->kind != TOK_RPAREN) {
                if (k->n_grid >= 2) { p_error(p, peek(p), "grid supports at most 2 axes"); return false; }
                k->grid[k->n_grid++] = parse_expr(p);
                if (peek(p)->kind == TOK_COMMA) advance(p);
                else break;
            }
        } else if (strcmp(kw->text, "block") == 0) {
            while (!p->has_err && peek(p)->kind != TOK_RPAREN) {
                if (k->n_block >= 2) { p_error(p, peek(p), "block supports at most 2 axes"); return false; }
                zc_expr_t *be = parse_expr(p);
                int64_t bv = 0;
                if (!eval_const_expr(p->mod, be, &bv) || bv <= 0) {
                    p_error(p, kw, "block dimensions must be positive compile-time constants");
                    return false;
                }
                k->block[k->n_block++] = bv;
                if (peek(p)->kind == TOK_COMMA) advance(p);
                else break;
            }
        } else {
            p_error(p, kw, "unknown @kernel keyword '%s'", kw->text);
            return false;
        }
        if (!expect(p, TOK_RPAREN, "')'")) return false;
        if (peek(p)->kind == TOK_COMMA) advance(p);
    }
    if (!expect(p, TOK_RPAREN, "')'")) return false;
    skip_newlines(p);
    if (!expect(p, TOK_KW_DEF, "'def'")) return false;
    zc_tok_t *knm = peek(p);
    if (knm->kind != TOK_IDENT) { p_error(p, knm, "expected kernel name"); return false; }
    zc_copy_str(k->name, sizeof(k->name), knm->text);
    k->line = knm->line;
    advance(p);
    if (!expect(p, TOK_LPAREN, "'('")) return false;
    while (!p->has_err && peek(p)->kind != TOK_RPAREN && peek(p)->kind != TOK_EOF) {
        if (k->n_params >= ZC_MAX_PARAMS) { p_error(p, peek(p), "too many kernel parameters"); return false; }
        parse_kernel_param(p, &k->params[k->n_params++]);
        if (peek(p)->kind == TOK_COMMA) advance(p);
        else break;
    }
    if (!expect(p, TOK_RPAREN, "')'")) return false;
    if (!expect(p, TOK_COLON, "':'")) return false;

    int raw_n = 0;
    zc_stmt_t **raw_body = parse_block(p, &raw_n);
    zc_stmt_t *exec_tmp[ZC_MAX_STMTS];
    int exec_n = 0;
    for (int i = 0; i < raw_n; ++i) {
        if (raw_body[i]->kind == ZST_REQUIRES) {
            if (k->n_requires < ZC_MAX_REQUIRES) k->requires_list[k->n_requires++] = raw_body[i]->expr;
        } else if (raw_body[i]->kind == ZST_SHARED) {
            if (k->n_shared < ZC_MAX_SHARED) k->shared_list[k->n_shared++] = raw_body[i];
        } else {
            exec_tmp[exec_n++] = raw_body[i];
        }
    }
    k->body = alloc_stmt_list(p->mod, exec_tmp, exec_n);
    k->n_body = exec_n;
    p->cur_kernel = NULL;
    return !p->has_err;
}

static bool parse_fn_def(zc_parser_t *p) {
    if (p->mod->n_funcs >= ZC_MAX_FUNCS) { p_error(p, peek(p), "too many host functions"); return false; }
    zc_func_t *fn = &p->mod->funcs[p->mod->n_funcs++];
    memset(fn, 0, sizeof(*fn));
    expect(p, TOK_KW_FN, "'fn'");
    zc_tok_t *nm = peek(p);
    if (nm->kind != TOK_IDENT) { p_error(p, nm, "expected function name"); return false; }
    zc_copy_str(fn->name, sizeof(fn->name), nm->text);
    fn->line = nm->line;
    advance(p);
    if (!expect(p, TOK_LPAREN, "'('")) return false;
    while (!p->has_err && peek(p)->kind != TOK_RPAREN && peek(p)->kind != TOK_EOF) {
        if (fn->n_params >= ZC_MAX_PARAMS) { p_error(p, peek(p), "too many function params"); return false; }
        parse_kernel_param(p, &fn->params[fn->n_params++]);
        if (peek(p)->kind == TOK_COMMA) advance(p);
        else break;
    }
    if (!expect(p, TOK_RPAREN, "')'")) return false;
    fn->ret_ty = ZTY_VOID;
    if (peek(p)->kind == TOK_ARROW) {
        advance(p);
        parse_type_name(p, &fn->ret_ty, fn->ret_struct, sizeof(fn->ret_struct));
    }
    if (!expect(p, TOK_COLON, "':'")) return false;
    fn->body = parse_block(p, &fn->n_body);
    return !p->has_err;
}

static bool parse_struct_def(zc_parser_t *p) {
    if (p->mod->n_structs >= ZC_MAX_STRUCTS) { p_error(p, peek(p), "too many structs"); return false; }
    zc_struct_t *st = &p->mod->structs[p->mod->n_structs++];
    memset(st, 0, sizeof(*st));
    expect(p, TOK_KW_STRUCT, "'struct'");
    zc_tok_t *nm = peek(p);
    if (nm->kind != TOK_IDENT) { p_error(p, nm, "expected struct name"); return false; }
    zc_copy_str(st->name, sizeof(st->name), nm->text);
    st->line = nm->line;
    advance(p);
    if (!expect(p, TOK_COLON, "':'")) return false;
    skip_newlines(p);
    if (!expect(p, TOK_INDENT, "indented struct fields")) return false;
    while (!p->has_err && peek(p)->kind != TOK_DEDENT && peek(p)->kind != TOK_EOF) {
        skip_newlines(p);
        if (peek(p)->kind == TOK_DEDENT || peek(p)->kind == TOK_EOF) break;
        if (st->n_fields >= ZC_MAX_FIELDS) { p_error(p, peek(p), "too many struct fields"); return false; }
        zc_tok_t *fnm = peek(p);
        if (fnm->kind != TOK_IDENT) { p_error(p, fnm, "expected field name"); return false; }
        advance(p);
        if (!expect(p, TOK_COLON, "':'")) return false;
        zc_type_t fty = ZTY_VOID;
        parse_type_name(p, &fty, NULL, 0);
        zc_copy_str(st->field_names[st->n_fields], ZC_MAX_NAME, fnm->text);
        st->field_types[st->n_fields] = fty;
        st->n_fields++;
        skip_newlines(p);
    }
    if (!p->has_err) expect(p, TOK_DEDENT, "dedent");
    return !p->has_err;
}

bool zc_parse_source(const char *src, zc_module_t *mod, char *err_buf, size_t err_cap) {
    zc_tok_vec_t vec;
    if (!tokenize(src, &vec, err_buf, err_cap)) {
        free(vec.data);
        return false;
    }

    zc_parser_t p;
    memset(&p, 0, sizeof(p));
    p.toks = vec.data;
    p.count = vec.count;
    p.mod = mod;
    p.err_buf = err_buf;
    p.err_cap = err_cap;

    while (!p.has_err && peek(&p)->kind != TOK_EOF) {
        skip_newlines(&p);
        zc_tok_t *t = peek(&p);
        if (t->kind == TOK_EOF) break;
        if (t->kind == TOK_AT) {
            parse_kernel_def(&p);
        } else if (t->kind == TOK_KW_FN) {
            parse_fn_def(&p);
        } else if (t->kind == TOK_KW_STRUCT) {
            parse_struct_def(&p);
        } else if (t->kind == TOK_IDENT && peek2(&p)->kind == TOK_COLON) {
            /* NAME: const = <expr> */
            zc_tok_t *cnm = advance(&p);
            advance(&p); /* : */
            zc_tok_t *ckw = peek(&p);
            if (ckw->kind != TOK_IDENT || strcmp(ckw->text, "const") != 0) {
                p_error(&p, ckw, "top-level annotation must be `NAME: const = <int_expr>`");
                break;
            }
            advance(&p);
            if (!expect(&p, TOK_ASSIGN, "'='")) break;
            zc_expr_t *ce = parse_expr(&p);
            int64_t cval = 0;
            if (!eval_const_expr(mod, ce, &cval)) {
                p_error(&p, cnm, "failed to evaluate compile-time constant '%s'", cnm->text);
                break;
            }
            if (mod->n_consts < ZC_MAX_CONSTS) {
                zc_copy_str(mod->consts[mod->n_consts].name, ZC_MAX_NAME, cnm->text);
                mod->consts[mod->n_consts].value = cval;
                mod->consts[mod->n_consts].line = cnm->line;
                mod->n_consts++;
            }
            skip_newlines(&p);
        } else {
            p_error(&p, t, "unexpected top-level token '%s'", t->text);
            break;
        }
    }

    free(vec.data);
    return !p.has_err;
}
