/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 *
 * Tbench Zero — Stage-2 Standalone Native Compiler CLI (`zeroc`)
 * Zero Python dependency. Links libz3 dynamically at runtime, proves all 5 verification passes
 * (bounds, alignment, integer safety, barrier uniformity, shared-memory race freedom, and
 * outward-rounded IEEE-754 f32 intervals), emits native NVIDIA CUDA / AMD ROCm HIP / Apple Metal /
 * Vulkan SPIR-V / C11 kernels, and compiles Tier-1 Zero Host Language programs into native binaries.
 *
 * Commands:
 *   zeroc version
 *   zeroc check   <file.zero> [--target all|cuda:sm90|cuda:sm100|hip:gfx942|metal:apple|vulkan:spirv|cpu:c11]
 *   zeroc build   <file.zero> [--target all|<id>] [--out <dir>] [--z3 <libz3>]
 *   zeroc compile <file.zero> -o <exe> [--emit-c <file.c>] [--cc <compiler>] [--runtime <dir>] [--z3 <libz3>]
 *   zeroc run     <file.zero> [--cc <compiler>] [--runtime <dir>] [--z3 <libz3>] [-- <prog_args...>]
 *   zeroc replay  <file.smt2> [--z3 <libz3>]
 *
 * Licensed under the Apache 2.0-NC License (LicenseRef-Apache-2.0-NC).
 */

#include "zero_ast.h"
#include "zero_z3_dyn.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <direct.h>
#define ZERO_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define ZERO_MKDIR(p) mkdir((p), 0755)
#endif

#define ZEROC_VERSION "0.6.1-native"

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

static void ensure_dir(const char *dir) {
    if (!dir || !dir[0]) return;
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    size_t len = strlen(tmp);
    for (size_t i = 1; i < len; ++i) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char c = tmp[i];
            tmp[i] = '\0';
            (void)ZERO_MKDIR(tmp);
            tmp[i] = c;
        }
    }
    (void)ZERO_MKDIR(tmp);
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
            "Tbench Zero Stage-2 Native Compiler v%s (zero Python runtime)\n"
            "Usage:\n"
            "  zeroc version\n"
            "  zeroc check   <file.zero> [--target all|<id>] [--z3 <libz3_path>]\n"
            "  zeroc build   <file.zero> [--target all|<id>] [--out <dir>] [--z3 <libz3_path>]\n"
            "  zeroc compile <file.zero> -o <exe> [--emit-c <file.c>] [--cc <compiler>] [--runtime <dir>] [--z3 <libz3>]\n"
            "  zeroc run     <file.zero> [--cc <compiler>] [--runtime <dir>] [--z3 <libz3>] [-- <args...>]\n"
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
    const char *out_dir = "native_dist";
    const char *emit_c = NULL;
    const char *cc_override = NULL;
    const char *runtime_dir = "runtime";
    bool json_mode = false;
    int passthrough_idx = -1;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--") == 0) { passthrough_idx = i + 1; break; }
        else if (strcmp(argv[i], "--z3") == 0 && i + 1 < argc) z3_hint = argv[++i];
        else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) target_spec = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_bin = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--emit-c") == 0 && i + 1 < argc) emit_c = argv[++i];
        else if (strcmp(argv[i], "--cc") == 0 && i + 1 < argc) cc_override = argv[++i];
        else if (strcmp(argv[i], "--runtime") == 0 && i + 1 < argc) runtime_dir = argv[++i];
        else if (strcmp(argv[i], "--json") == 0) json_mode = true;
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

    zc_module_t *mod_ptr = (zc_module_t *)calloc(1, sizeof(zc_module_t));
    if (!mod_ptr) {
        fprintf(stderr, "error: out of memory allocating module\n");
        free(src);
        return 2;
    }
    zc_module_init(mod_ptr, input_path);
    char err[512] = "";
    if (!zc_parse_source(src, mod_ptr, err, sizeof(err))) {
        fprintf(stderr, "error[Z0001]: %s\n", err);
        free(src);
        zc_module_free(mod_ptr);
        free(mod_ptr);
        return 1;
    }
    free(src);

    zc_target_t tlist[8];
    int nt = resolve_target_list(target_spec, tlist, 8);
    if (nt <= 0) {
        fprintf(stderr, "error: unknown target '%s'\n", target_spec);
        zc_module_free(mod_ptr);
        free(mod_ptr);
        return 2;
    }

    bool need_verify = (mod_ptr->n_kernels > 0);
    clock_t t_ver_start = clock();
    bool verify_ok = true;
    if (need_verify) {
        zero_z3_api_t z3;
        if (!zero_z3_load(&z3, z3_hint)) {
            fprintf(stderr, "error[Z2001]: could not load libz3 dynamically. Pass --z3 <path> or set ZERO_Z3_LIB.\n");
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return 2;
        }
        verify_ok = zc_verify_module_native(mod_ptr, tlist, nt, &z3, 3000, strcmp(cmd, "run") == 0 || json_mode);
        zero_z3_unload(&z3);
        if (!verify_ok && !(strcmp(cmd, "check") == 0 && json_mode)) {
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return 1;
        }
    }
    double verify_ms = (double)(clock() - t_ver_start) * 1000.0 / (double)CLOCKS_PER_SEC;

    if (strcmp(cmd, "check") == 0) {
        if (json_mode) {
            printf("{\"schema\":\"zero.verify/0.1\",\"compiler\":\"zeroc %s\",\"source\":\"%s\",\"passed\":%s,\"verify_ms\":%.2f,\"kernels\":%d,\"targets\":%d}\n",
                   ZEROC_VERSION, input_path, verify_ok ? "true" : "false", verify_ms, mod_ptr->n_kernels, nt);
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return verify_ok ? 0 : 1;
        }
        if (mod_ptr->n_kernels == 0) {
            printf("ZEROC %s -> OK (%d host fn, %d struct, 0 kernels)\n", input_path, mod_ptr->n_funcs, mod_ptr->n_structs);
        }
        zc_module_free(mod_ptr);
        free(mod_ptr);
        return 0;
    }

    if (strcmp(cmd, "build") == 0) {
        if (mod_ptr->n_kernels == 0) {
            fprintf(stderr, "error: no `@kernel` definitions found in '%s' to build.\n", input_path);
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return 1;
        }
        ensure_dir(out_dir);
        int emitted = 0;
        for (int ki = 0; ki < mod_ptr->n_kernels; ++ki) {
            const zc_kernel_t *k = &mod_ptr->kernels[ki];
            for (int ti = 0; ti < nt; ++ti) {
                const zc_target_t *t = &tlist[ti];
                char path[512];
                if (strcmp(t->backend, "cuda") == 0) {
                    const char *tag = (strcmp(t->arch, "sm_100") == 0) ? "sm100" : "sm90";
                    snprintf(path, sizeof(path), "%s/%s.%s.cu", out_dir, k->name, tag);
                    FILE *f = fopen(path, "wb");
                    if (!f) { fprintf(stderr, "error: cannot write '%s'\n", path); zc_module_free(mod_ptr); free(mod_ptr); return 2; }
                    zc_emit_kernel_gpu(mod_ptr, k, t, f);
                    fclose(f);
                    emitted++;
                } else if (strcmp(t->backend, "hip") == 0) {
                    snprintf(path, sizeof(path), "%s/%s.gfx942.hip", out_dir, k->name);
                    FILE *f = fopen(path, "wb");
                    if (!f) { fprintf(stderr, "error: cannot write '%s'\n", path); zc_module_free(mod_ptr); free(mod_ptr); return 2; }
                    zc_emit_kernel_gpu(mod_ptr, k, t, f);
                    fclose(f);
                    emitted++;
                } else if (strcmp(t->backend, "metal") == 0) {
                    snprintf(path, sizeof(path), "%s/%s.metal", out_dir, k->name);
                    FILE *f = fopen(path, "wb");
                    if (!f) { fprintf(stderr, "error: cannot write '%s'\n", path); zc_module_free(mod_ptr); free(mod_ptr); return 2; }
                    zc_emit_kernel_metal(mod_ptr, k, t, f);
                    fclose(f);
                    emitted++;
                } else if (strcmp(t->backend, "vulkan") == 0) {
                    snprintf(path, sizeof(path), "%s/%s.comp", out_dir, k->name);
                    FILE *f = fopen(path, "wb");
                    if (!f) { fprintf(stderr, "error: cannot write '%s'\n", path); zc_module_free(mod_ptr); free(mod_ptr); return 2; }
                    zc_emit_kernel_vulkan(mod_ptr, k, t, f);
                    fclose(f);
                    emitted++;
                } else if (strcmp(t->backend, "cpu") == 0) {
                    char hpath[512];
                    snprintf(hpath, sizeof(hpath), "%s/%s.h", out_dir, k->name);
                    snprintf(path, sizeof(path), "%s/%s.c", out_dir, k->name);
                    FILE *hf = fopen(hpath, "wb");
                    FILE *cf = fopen(path, "wb");
                    if (!hf || !cf) {
                        if (hf) fclose(hf);
                        if (cf) fclose(cf);
                        fprintf(stderr, "error: cannot write '%s' / '%s'\n", hpath, path);
                        zc_module_free(mod_ptr);
                        free(mod_ptr);
                        return 2;
                    }
                    zc_emit_kernel_c11_header(mod_ptr, k, hf);
                    zc_emit_kernel_c11_source(mod_ptr, k, cf, 32);
                    fclose(hf);
                    fclose(cf);
                    emitted += 2;
                }
            }
        }
        printf("BUILT %s -> %s (%d verified native files across %d targets, zero Python runtime)\n",
               input_path, out_dir, emitted, nt);
        zc_module_free(mod_ptr);
        free(mod_ptr);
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
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return 2;
        }
        zc_emit_standalone_c11(mod_ptr, cf, 32);
        fclose(cf);

        const char *cc = detect_c_compiler(cc_override);
        char cmdline[2048];
#if defined(_WIN32)
        snprintf(cmdline, sizeof(cmdline),
                 "%s -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -I\"%s\" \"%s\" \"%s/zero_tensor.c\" \"%s/zero_std.c\" \"%s/zero_dist.c\" -o \"%s\" -lws2_32",
                 cc, runtime_dir, c_tmp, runtime_dir, runtime_dir, runtime_dir, exe_tmp);
#else
        snprintf(cmdline, sizeof(cmdline),
                 "%s -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -I\"%s\" \"%s\" \"%s/zero_tensor.c\" \"%s/zero_std.c\" \"%s/zero_dist.c\" -o \"%s\" -ldl -lpthread -lm",
                 cc, runtime_dir, c_tmp, runtime_dir, runtime_dir, runtime_dir, exe_tmp);
#endif
        int rc = system(cmdline);
        if (!emit_c) remove(c_tmp);
        if (rc != 0) {
            fprintf(stderr, "error: native C11 link failed (cmd: %s)\n", cmdline);
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return 1;
        }

        if (strcmp(cmd, "compile") == 0) {
            printf("COMPILED %s -> %s (%d fn, %d verified kernels, zero Python runtime)\n",
                   input_path, exe_tmp, mod_ptr->n_funcs, mod_ptr->n_kernels);
            zc_module_free(mod_ptr);
            free(mod_ptr);
            return 0;
        }

        /* Execute native compiled binary directly */
        char run_cmd[2048];
        size_t pos = 0;
#if defined(_WIN32)
        char win_exe[512];
        snprintf(win_exe, sizeof(win_exe), "%s", exe_tmp);
        for (char *wp = win_exe; *wp; ++wp) {
            if (*wp == '/') *wp = '\\';
        }
        pos += (size_t)snprintf(run_cmd + pos, sizeof(run_cmd) - pos, "\"%s\"", win_exe);
#else
        if (exe_tmp[0] == '/' || (exe_tmp[0] == '.' && exe_tmp[1] == '/'))
            pos += (size_t)snprintf(run_cmd + pos, sizeof(run_cmd) - pos, "\"%s\"", exe_tmp);
        else
            pos += (size_t)snprintf(run_cmd + pos, sizeof(run_cmd) - pos, "./\"%s\"", exe_tmp);
#endif
        if (passthrough_idx > 0) {
            for (int pi = passthrough_idx; pi < argc && pos + 4 < sizeof(run_cmd); ++pi) {
                pos += (size_t)snprintf(run_cmd + pos, sizeof(run_cmd) - pos, " \"%s\"", argv[pi]);
            }
        }
        int run_rc = system(run_cmd);
        if (!out_bin) remove(exe_tmp);
        zc_module_free(mod_ptr);
        free(mod_ptr);
        return run_rc == 0 ? 0 : 1;
    }

    print_usage();
    zc_module_free(mod_ptr);
    free(mod_ptr);
    return 2;
}
