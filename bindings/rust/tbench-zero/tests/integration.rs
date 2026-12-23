use tbench_zero::{
    add_rms, bf16_to_f32, f32_to_bf16, gemm_wmma_bf16, softmax, swiglu, AlignedBuffer, ZeroStatus,
};

#[test]
fn test_rust_swiglu_parity() {
    let n = 512usize;
    let gate = AlignedBuffer::from_slice(&(0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect::<Vec<_>>());
    let up = AlignedBuffer::from_slice(&(0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect::<Vec<_>>());
    let mut out = AlignedBuffer::zeroed(n);
    swiglu(&gate, &up, &mut out).expect("swiglu failed");
    for i in 0..n {
        let g = gate[i];
        let expected = (g / (1.0 + (-g).exp())) * up[i];
        assert!((out[i] - expected).abs() < 1e-5, "swiglu mismatch at {i}: {} vs {expected}", out[i]);
    }
}

#[test]
fn test_rust_add_rms_parity() {
    let rows = 2u64;
    let cols = 1024u64;
    let total = (rows * cols) as usize;
    let x = AlignedBuffer::from_slice(&vec![1.5f32; total]);
    let skip = AlignedBuffer::from_slice(&vec![0.5f32; total]);
    let w = AlignedBuffer::from_slice(&vec![1.0f32; cols as usize]);
    let mut y = AlignedBuffer::zeroed(total);
    add_rms(rows, cols, 1e-5, &x, &skip, &w, &mut y).expect("add_rms failed");
    let expected = 2.0f32 / (4.0f32 + 1e-5f32).sqrt();
    for &v in y.iter() {
        assert!((v - expected).abs() < 1e-4);
    }
}

#[test]
fn test_rust_softmax_parity() {
    let rows = 2u64;
    let cols = 512u64;
    let total = (rows * cols) as usize;
    let x = AlignedBuffer::from_slice(&vec![0.25f32; total]);
    let mut y = AlignedBuffer::zeroed(total);
    softmax(rows, cols, &x, &mut y).expect("softmax failed");
    let expected = 1.0f32 / (cols as f32);
    for &v in y.iter() {
        assert!((v - expected).abs() < 1e-5);
    }
}

#[test]
fn test_rust_gemm_wmma_bf16_parity_and_contract_guard() {
    let (m, n, k) = (32u64, 32u64, 32u64);
    let a_vals: Vec<u16> = (0..(m * k) as usize)
        .map(|idx| f32_to_bf16(((idx % 7) as f32 - 3.0) * 0.25))
        .collect();
    let b_vals: Vec<u16> = (0..(k * n) as usize)
        .map(|idx| f32_to_bf16(((idx % 5) as f32 - 2.0) * 0.5))
        .collect();
    let a = AlignedBuffer::from_slice(&a_vals);
    let b = AlignedBuffer::from_slice(&b_vals);
    let mut c = AlignedBuffer::zeroed((m * n) as usize);

    gemm_wmma_bf16(m, n, k, &a, &b, &mut c).expect("gemm_wmma_bf16 failed");
    for i in 0..m as usize {
        for j in 0..n as usize {
            let mut acc = 0.0f32;
            for kk in 0..k as usize {
                acc += bf16_to_f32(a[i * k as usize + kk]) * bf16_to_f32(b[kk * n as usize + j]);
            }
            let got = c[i * n as usize + j];
            assert!((got - acc).abs() < 1e-3, "gemm mismatch at ({i},{j}): {got} vs {acc}");
        }
    }

    // Contract violation guard: K not a multiple of 16 must be rejected cleanly with rc=4
    let bad_a = AlignedBuffer::zeroed(16 * 12);
    let bad_b = AlignedBuffer::zeroed(12 * 16);
    let mut bad_c = AlignedBuffer::zeroed(16 * 16);
    assert_eq!(
        gemm_wmma_bf16(16, 16, 12, &bad_a, &bad_b, &mut bad_c),
        Err(ZeroStatus::ContractViolation)
    );
}
