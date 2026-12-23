/*
 * Tbench Zero — Stage-1 Standalone Native Compiler CLI (`zeroc`)
 * Zero Python dependency. Links libz3 dynamically at runtime and compiles
 * Tier-1 Zero Host Language (`fn`, `struct`, native tensors) + Tier-2 Verified `@kernel`s
 * directly into standalone native OS executables.
 *
 * Commands:
 *   zeroc version
 *   zeroc check   <file.zero> [--target all|cuda:sm90|hip:gfx942|metal:apple|vulkan:spirv|cpu:c11]
 *   zeroc compile <file.zero> -o <out_binary> [--emit-c <file.c>] [--cc <compiler>] [--runtime <dir>]
 *   zeroc run     <file.zero> [--cc <compiler>] [--runtime <dir>]
 *   zeroc replay  <file.smt2>
 *
 * Licensed under the Apache License, Version 2.0.
 */

#include "zero_ast.h"
#include "zero_z3_dyn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ZEROC_VERSION "0.3.0-native"

static const zc_target_t ALL_TARGETS[] = {
    {"cuda:sm90",    "cuda",   "sm_90",         32, 1024, 49152},
    {"cuda:sm100",   "cuda",   "sm_100",        32, 1024, 49152},
    {"hip:gfx942",   "hip",    "gfx942",        64, 1024, 65536},
    {"metal:apple",  "metal",  "apple_silicon", 32, 1024, 32768},
    {"vulkan:spirv", "vulkan", "spirv1.3",      32, 1024, 32768},
    {"cpu:c11",      "cpu",    "c11",           32, 1024, 49152},
};

static char *read_entire_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    buf[got] = '\0';
    fclose(f);
    return buf;
}

static int resolve_target_list(const char *spec, zc_target_t *out, int cap) {
    int n_all = (int)(sizeof(ALL_TARGETS) / sizeof(ALL_TARGETS[0]));
    if (!spec || strcmp(spec, "all") == 0) {
        int n = n_all < cap ? n_all : cap;
        for (int i = 0; i < n; ++i) out[i] = ALL_TARGETS[i];
        return n;
    }
    int cnt = 0;
    for (int i = 0; i < n_all && cnt < cap; ++i) {
        if (strcmp(spec, ALL_TARGETS[i].id) == 0 || strcmp(spec, ALL_TARGETS[i].backend) == 0) {
            out[cnt++] = ALL_TARGETS[i];
        }
    }
    return cnt;
}

static const char *detect_c_compiler(const char *override_cc) {
    if (override_cc && override_cc[0]) return override_cc;
    const char *env_cc = getenv("ZERO_CC");
    if (env_cc && env_cc[0]) return env_cc;
#if defined(_WIN32)
    return "gcc";
#else
    return "cc";
#endif
}

static void print_usage(void) {
    fprintf(stderr,
            "Tbench Zero Native Compiler v%s (zero Python runtime)\n"
            "Usage:\n"
            "  zeroc version\n"
            "  zeroc check   <file.zero> [--target all|<id>] [--z3 <libz3_path>]\n"
            "  zeroc compile <file.zero> -o <exe> [--emit-c <file.c>] [--cc <compiler>] [--runtime <dir>] [--z3 <libz3>]\n"
            "  zeroc run     <file.zero> [--cc <compiler>] [--runtime <dir>] [--z3 <libz3>]\n"
            "  zeroc replay  <file.smt2> [--z3 <libz3>]\n",
            ZEROC_VERSION);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const char *cmd = argv[1];
    const char *z3_hint = NULL;
    const char *target_spec = "all";
    const char *out_bin = NULL;
    const char *emit_c = NULL;
    const char *cc_override = NULL;
    const char *runtime_dir = "runtime";

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--z3") == 0 && i + 1 < argc) z3_hint = argv[++i];
        else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) target_spec = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_bin = argv[++i];
        else if (strcmp(argv[i], "--emit-c") == 0 && i + 1 < argc) emit_c = argv[++i];
        else if (strcmp(argv[i], "--cc") == 0 && i + 1 < argc) cc_override = argv[++i];
        else if (strcmp(argv[i], "--runtime") == 0 && i + 1 < argc) runtime_dir = argv[++i];
    }

    if (strcmp(cmd, "version") == 0) {
        zero_z3_api_t z3;
        if (zero_z3_load(&z3, z3_hint)) {
            char vbuf[64];
            zero_z3_version_str(&z3, vbuf, sizeof(vbuf));
            printf("zeroc %s (native C11, libz3 %s from %s)\n", ZEROC_VERSION, vbuf, z3.loaded_path);
            zero_z3_unload(&z3);
        } else {
            printf("zeroc %s (native C11, libz3 not loaded — set ZERO_Z3_LIB or --z3)\n", ZEROC_VERSION);
        }
        return 0;
    }

    if (argc < 3) {
        print_usage();
        return 2;
    }
    const char *input_path = argv[2];

    if (strcmp(cmd, "replay") == 0) {
        zero_z3_api_t z3;
        if (!zero_z3_load(&z3, z3_hint)) {
            fprintf(stderr, "error[Z2001]: could not load libz3 dynamically. Pass --z3 <path> or set ZERO_Z3_LIB.\n");
            return 2;
        }
        char *smt = read_entire_file(input_path);
        if (!smt) {
            fprintf(stderr, "error: cannot read '%s'\n", input_path);
            zero_z3_unload(&z3);
            return 2;
        }
        char model[1024];
        int st = zero_z3_check_smt2(&z3, smt, 3000, model, sizeof(model));
        free(smt);
        zero_z3_unload(&z3);
        printf("REPLAY %s -> %s\n", input_path,
               st == ZERO_Z3_UNSAT ? "unsat" : st == ZERO_Z3_SAT ? "sat" : st == ZERO_Z3_UNKNOWN ? "unknown" : "error");
        return (st == ZERO_Z3_UNSAT || st == ZERO_Z3_SAT) ? 0 : 1;
    }

    char *src = read_entire_file(input_path);
    if (!src) {
        fprintf(stderr, "error: cannot read '%s'\n", input_path);
        return 2;
    }

    zc_module_t mod;
    zc_module_init(&mod, input_path);
    char err[512] = "";
    if (!zc_parse_source(src, &mod, err, sizeof(err))) {
        fprintf(stderr, "error[Z0001]: %s\n", err);
        free(src);
        zc_module_free(&mod);
        return 1;
    }
    free(src);

    bool need_verify = (mod.n_kernels > 0);
    if (need_verify) {
        zero_z3_api_t z3;
        if (!zero_z3_load(&z3, z3_hint)) {
            fprintf(stderr, "error[Z2001]: could not load libz3 dynamically. Pass --z3 <path> or set ZERO_Z3_LIB.\n");
            zc_module_free(&mod);
            return 2;
        }
        zc_target_t tlist[8];
        int nt = resolve_target_list(target_spec, tlist, 8);
        if (nt <= 0) {
            fprintf(stderr, "error: unknown target '%s'\n", target_spec);
            zero_z3_unload(&z3);
            zc_module_free(&mod);
            return 2;
        }
        bool ok = zc_verify_module_native(&mod, tlist, nt, &z3, 3000, strcmp(cmd, "run") == 0);
        zero_z3_unload(&z3);
        if (!ok) {
            zc_module_free(&mod);
            return 1;
        }
    }

    if (strcmp(cmd, "check") == 0) {
        if (mod.n_kernels == 0) {
            printf("ZEROC %s -> OK (%d host fn, %d struct, 0 kernels)\n", input_path, mod.n_funcs, mod.n_structs);
        }
        zc_module_free(&mod);
        return 0;
    }

    if (strcmp(cmd, "compile") == 0 || strcmp(cmd, "run") == 0) {
        char c_tmp[512];
        char exe_tmp[512];
        if (emit_c) {
            snprintf(c_tmp, sizeof(c_tmp), "%s", emit_c);
        } else {
            snprintf(c_tmp, sizeof(c_tmp), "%s.zero_gen.c", input_path);
        }
        if (out_bin) {
            snprintf(exe_tmp, sizeof(exe_tmp), "%s", out_bin);
        } else {
#if defined(_WIN32)
            snprintf(exe_tmp, sizeof(exe_tmp), "%s.zero_bin.exe", input_path);
#else
            snprintf(exe_tmp, sizeof(exe_tmp), "%s.zero_bin", input_path);
#endif
        }

        FILE *cf = fopen(c_tmp, "wb");
        if (!cf) {
            fprintf(stderr, "error: cannot open '%s' for writing\n", c_tmp);
            zc_module_free(&mod);
            return 2;
        }
        zc_emit_standalone_c11(&mod, cf, 32);
        fclose(cf);

        const char *cc = detect_c_compiler(cc_override);
        char cmdline[2048];
#if defined(_WIN32)
        snprintf(cmdline, sizeof(cmdline),
                 "%s -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -I\"%s\" \"%s\" \"%s/zero_tensor.c\" -o \"%s\"",
                 cc, runtime_dir, c_tmp, runtime_dir, exe_tmp);
#else
        snprintf(cmdline, sizeof(cmdline),
                 "%s -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -I\"%s\" \"%s\" \"%s/zero_tensor.c\" -o \"%s\" -lm",
                 cc, runtime_dir, c_tmp, runtime_dir, exe_tmp);
#endif
        int rc = system(cmdline);
        if (!emit_c) remove(c_tmp);
        if (rc != 0) {
            fprintf(stderr, "error: native C11 link failed (cmd: %s)\n", cmdline);
            zc_module_free(&mod);
            return 1;
        }

        if (strcmp(cmd, "compile") == 0) {
            printf("COMPILED %s -> %s (%d fn, %d verified kernels, zero Python runtime)\n",
                   input_path, exe_tmp, mod.n_funcs, mod.n_kernels);
            zc_module_free(&mod);
            return 0;
        }

        /* Execute native compiled binary directly */
        char run_cmd[600];
#if defined(_WIN32)
        char win_exe[512];
        snprintf(win_exe, sizeof(win_exe), "%s", exe_tmp);
        for (char *wp = win_exe; *wp; ++wp) {
            if (*wp == '/') *wp = '\\';
        }
        snprintf(run_cmd, sizeof(run_cmd), "\"%s\"", win_exe);
#else
        if (exe_tmp[0] == '/' || (exe_tmp[0] == '.' && exe_tmp[1] == '/'))
            snprintf(run_cmd, sizeof(run_cmd), "\"%s\"", exe_tmp);
        else
            snprintf(run_cmd, sizeof(run_cmd), "./\"%s\"", exe_tmp);
#endif
        int run_rc = system(run_cmd);
        if (!out_bin) remove(exe_tmp);
        zc_module_free(&mod);
        return run_rc == 0 ? 0 : 1;
    }

    print_usage();
    zc_module_free(&mod);
    return 2;
}
