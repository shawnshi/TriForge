//! Memory-bandwidth roofline microbenchmarks (run explicitly):
//! `cargo test -p qwen4-kernels-zen5 --release --offline --test membw_bench -- --ignored --nocapture`

use std::time::Instant;

use qwen4_kernels_zen5::{
    ggml_q4_k_batched_gemm_st, ggml_q5_k_batched_gemm_st, ggml_q6_k_batched_gemm_st,
    ggml_q8_0_batched_gemm, ggml_q8_0_batched_gemm_st, quantize_activations_q8_32,
    quantize_activations_q8_k256, QuantActBlockK256, QuantActBlockQ8_32, Zen5SpinPool,
    GGML_Q4_K_BYTES, GGML_Q5_K_BYTES, GGML_Q6_K_BYTES, GGML_Q8_0_BYTES, GGML_QK8_0, GGML_QK_K,
};

fn rand_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as u8) & 0x3F
        })
        .collect()
}

/// Single-thread per-core throughput of the routed-expert K-quant kernels (as used per worker).
#[test]
#[ignore]
fn expert_kquant_per_core() {
    for &(name, rows, cols, blk_bytes) in &[
        ("q4_k_gate_512x2048", 512usize, 2048usize, GGML_Q4_K_BYTES),
        ("q5_k_down_2048x512", 2048, 512, GGML_Q5_K_BYTES),
        ("q6_k_down_2048x512", 2048, 512, GGML_Q6_K_BYTES),
    ] {
        let nblk = cols / GGML_QK_K;
        let count = 64usize;
        let mats: Vec<Vec<u8>> = (0..count).map(|i| rand_bytes(rows * nblk * blk_bytes, 77 + i as u64)).collect();
        for &b in &[1usize, 2, 4] {
            let x: Vec<f32> = (0..b * cols).map(|i| ((i * 13 % 89) as f32 - 44.0) * 0.01).collect();
            let mut act = vec![QuantActBlockK256::default(); b * nblk];
            quantize_activations_q8_k256(&x, b, cols, &mut act);
            let mut y = vec![0.0f32; b * rows];
            let run = |m: &[u8], y: &mut [f32]| match name.as_bytes()[1] {
                b'4' => ggml_q4_k_batched_gemm_st(m, rows, cols, &act, b, y),
                b'5' => ggml_q5_k_batched_gemm_st(m, rows, cols, &act, b, y),
                _ => ggml_q6_k_batched_gemm_st(m, rows, cols, &act, b, y),
            };
            for m in &mats {
                run(m, &mut y);
            }
            let t = Instant::now();
            for _ in 0..4 {
                for m in &mats {
                    run(m, &mut y);
                }
            }
            let secs = t.elapsed().as_secs_f64();
            println!(
                "[kquant-1core] {name} B={b} {:.2} GB/s ({:.1} us/call)",
                gbps(mats[0].len() * count * 4, secs),
                secs * 1e6 / (count * 4) as f64
            );
        }
    }
    // Q8_0 single-core reference (shared expert 1024x2048)
    let (rows, cols) = (1024usize, 2048usize);
    let mats: Vec<Vec<u8>> = (0..32).map(|i| make_q8_0(rows, cols, 5 + i as u64)).collect();
    let nblk = cols / GGML_QK8_0;
    for &b in &[1usize, 4] {
        let x: Vec<f32> = (0..b * cols).map(|i| ((i * 13 % 89) as f32 - 44.0) * 0.01).collect();
        let mut act = vec![QuantActBlockQ8_32::default(); b * nblk];
        quantize_activations_q8_32(&x, b, cols, &mut act);
        let mut y = vec![0.0f32; b * rows];
        let t = Instant::now();
        for _ in 0..4 {
            for m in &mats {
                ggml_q8_0_batched_gemm_st(m, rows, cols, &act, b, &mut y);
            }
        }
        let secs = t.elapsed().as_secs_f64();
        println!("[kquant-1core] q8_0_1024x2048 B={b} {:.2} GB/s", gbps(mats[0].len() * 32 * 4, secs));
    }
}

fn make_q8_0(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let nblk = cols / GGML_QK8_0;
    let mut v = vec![0u8; rows * nblk * GGML_Q8_0_BYTES];
    let mut s = seed | 1;
    for blk in v.chunks_exact_mut(GGML_Q8_0_BYTES) {
        blk[0] = 0x66;
        blk[1] = 0x2E; // f16 ~0.1
        for b in &mut blk[2..] {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s as u8) & 0x7F;
        }
    }
    v
}

fn gbps(bytes: usize, secs: f64) -> f64 {
    bytes as f64 / secs / 1e9
}

#[test]
#[ignore]
fn membw_roofline() {
    let threads = std::env::var("TRIFORGE_BENCH_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10usize);
    let pool = Zen5SpinPool::new(threads, true);

    // 1) Parallel streaming read (u64 XOR) over 1 GiB.
    let n = (1usize << 30) / 8;
    let buf: Vec<u64> = (0..n as u64).collect();
    let addr = buf.as_ptr() as usize;
    let mut best = 0.0f64;
    for _ in 0..5 {
        let sink = std::sync::atomic::AtomicU64::new(0);
        let t = Instant::now();
        pool.parallel_for(n / 4096, |s, e| {
            let p = addr as *const u64;
            let mut acc = 0u64;
            for i in s * 4096..e * 4096 {
                acc ^= unsafe { std::ptr::read_volatile(p.add(i)) };
            }
            sink.fetch_xor(acc, std::sync::atomic::Ordering::Relaxed);
        });
        best = best.max(gbps(n * 8, t.elapsed().as_secs_f64()));
    }
    println!("[membw] stream_read_1GiB threads={threads} best={best:.1} GB/s");
    drop(buf);

    // 2) Q8_0 GEMV/GEMM over a cycling set of matrices (exceeds LLC).
    for &(rows, cols, count, tag) in &[
        (12288usize, 2048usize, 24usize, "gdn_qkv_12288x2048"),
        (2048, 4096, 48, "out_2048x4096"),
        (8192, 256, 160, "hc_up_8192x256"),
        (256, 8192, 160, "hc_dn_256x8192"),
        (248320, 2048, 2, "lm_head_248320x2048"),
        (1024, 2048, 1, "cache_resident_1024x2048"),
    ] {
        let mats: Vec<Vec<u8>> = (0..count).map(|i| make_q8_0(rows, cols, 0x9E37 + i as u64)).collect();
        let bytes_per = mats[0].len();
        let batches: &[usize] = if tag.starts_with("hc_") {
            &[1, 2, 3, 4, 8]
        } else {
            &[1, 2, 3, 4]
        };
        for &b in batches {
            let x: Vec<f32> = (0..b * cols).map(|i| ((i * 31 % 97) as f32 - 48.0) * 0.01).collect();
            let nblk = cols / GGML_QK8_0;
            let mut act = vec![QuantActBlockQ8_32::default(); b * nblk];
            quantize_activations_q8_32(&x, b, cols, &mut act);
            let mut y = vec![0.0f32; b * rows];
            for m in &mats {
                ggml_q8_0_batched_gemm(m, rows, cols, &act, b, &mut y, &pool);
            }
            let iters = if rows > 100_000 { 4 } else { 3 };
            let t = Instant::now();
            let mut calls = 0usize;
            for _ in 0..iters {
                for m in &mats {
                    ggml_q8_0_batched_gemm(m, rows, cols, &act, b, &mut y, &pool);
                    calls += 1;
                }
            }
            let secs = t.elapsed().as_secs_f64();
            println!(
                "[membw] q8_0 {tag} B={b} {:.1} GB/s ({:.1} us/call)",
                gbps(bytes_per * calls, secs),
                secs * 1e6 / calls as f64
            );
        }
    }
}
