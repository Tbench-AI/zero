// Minimal Go cgo binding to Zero's generated `add_rms.h` / `add_rms.c`.
//
// Build `libzero_add_rms.a` from `build/add_rms/add_rms.c` first:
//   cc -std=c11 -O2 -c build/add_rms/add_rms.c -o build/add_rms/add_rms.o
//   ar rcs build/add_rms/libzero_add_rms.a build/add_rms/add_rms.o
package main

/*
#cgo CFLAGS: -I../../build/add_rms
#cgo LDFLAGS: -L../../build/add_rms -lzero_add_rms -lm
#include <stdlib.h>
#include "add_rms.h"

static float* zero_alloc16(size_t count) {
    void *p = NULL;
    if (posix_memalign(&p, 16, count * sizeof(float)) != 0) return NULL;
    return (float*)p;
}
*/
import "C"
import (
	"fmt"
	"os"
	"unsafe"
)

func main() {
	const (
		N   = 2
		D   = 1024
		eps = 1e-5
	)
	x := C.zero_alloc16(N * D)
	skip := C.zero_alloc16(N * D)
	w := C.zero_alloc16(D)
	y := C.zero_alloc16(N * D)
	defer C.free(unsafe.Pointer(x))
	defer C.free(unsafe.Pointer(skip))
	defer C.free(unsafe.Pointer(w))
	defer C.free(unsafe.Pointer(y))

	xs := unsafe.Slice((*float32)(unsafe.Pointer(x)), N*D)
	ss := unsafe.Slice((*float32)(unsafe.Pointer(skip)), N*D)
	ws := unsafe.Slice((*float32)(unsafe.Pointer(w)), D)
	ys := unsafe.Slice((*float32)(unsafe.Pointer(y)), N*D)
	for i := range xs {
		xs[i] = 1.5
		ss[i] = 0.5
	}
	for j := range ws {
		ws[j] = 1.0
	}

	rc := C.zero_add_rms_cpu(N, D, C.float(eps), x, skip, w, y)
	if rc != 0 {
		fmt.Fprintf(os.Stderr, "zero_add_rms_cpu failed with rc=%d\n", int(rc))
		os.Exit(1)
	}
	fmt.Printf("Go cgo -> zero_add_rms_cpu OK (y[0]=%.6f)\n", ys[0])
}
