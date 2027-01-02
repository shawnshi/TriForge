//! Radeon 880M (gfx1150) ROCm/WMMA shape probing, view registration, and row-split dispatch.
use super::*;

#[derive(Debug, Clone, Copy)]
pub struct RocmShapePlan {
    pub rows: usize,
    pub cols: usize,
    pub min_batch: usize,
    pub gpu_rows: usize,
}

#[derive(Clone, Copy)]
pub(super) enum RocmDenseKind {
    CompactQ4 { panel_bytes: u32, scales_bytes: u32 },
    GgufQ8_0,
    GgufQ4K,
    GgufQ5K,
    GgufQ6K,
}

impl RocmDenseKind {
    #[inline]
    pub(super) fn uses_q8_32_act(self) -> bool {
        matches!(self, Self::GgufQ8_0)
    }
}

pub(super) struct RocmDenseView {
    pub(super) view: RocmZeroCopyView,
    pub(super) kind: RocmDenseKind,
    pub(super) gpu_rows: usize,
}

#[inline]
pub(super) unsafe fn launch_rocm_dense_wmma_async(
    ctx: &RocmDriverContext,
    rv: &RocmDenseView,
    p_arena: &RocmPrefillArena,
    y_slot_off: usize,
    rows: u32,
    cols: u32,
    batch: u32,
) -> Result<(), String> {
    match rv.kind {
        RocmDenseKind::CompactQ4 {
            panel_bytes,
            scales_bytes,
        } => ctx.launch_q4_dense_wmma_prefill_async(
            rv.view.dev_ptr,
            p_arena,
            y_slot_off,
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            batch,
        ),
        RocmDenseKind::GgufQ8_0 => ctx.launch_gguf_q8_0_wmma_prefill_async(
            rv.view.dev_ptr,
            p_arena,
            y_slot_off,
            rows,
            cols,
            batch,
        ),
        RocmDenseKind::GgufQ4K => ctx.launch_gguf_q4_k_wmma_prefill_async(
            rv.view.dev_ptr,
            p_arena,
            y_slot_off,
            rows,
            cols,
            batch,
        ),
        RocmDenseKind::GgufQ5K => ctx.launch_gguf_q5_k_wmma_prefill_async(
            rv.view.dev_ptr,
            p_arena,
            y_slot_off,
            rows,
            cols,
            batch,
        ),
        RocmDenseKind::GgufQ6K => ctx.launch_gguf_q6_k_wmma_prefill_async(
            rv.view.dev_ptr,
            p_arena,
            y_slot_off,
            rows,
            cols,
            batch,
        ),
    }
}

#[inline]
pub(super) fn dense_rocm_supported_dims(dw: Option<&DenseWeight>) -> Option<(usize, usize)> {
    match dw {
        Some(w) if w.is_q4() && w.cols() % 64 == 0 && w.rows() > 0 => Some((w.rows(), w.cols())),
        Some(DenseWeight::Gguf(m))
            if m.rows > 0
                && ((m.ggml_type == GgmlType::Q8_0 && m.cols % 64 == 0)
                    || (matches!(m.ggml_type, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
                        && m.cols % 256 == 0)) =>
        {
            Some((m.rows, m.cols))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
#[derive(Default)]
pub(super) struct LayerRocmQ4Views {
    pub(super) gdn_qkv: Option<RocmDenseView>,
    pub(super) gdn_out: Option<RocmDenseView>,
    pub(super) qsa_q: Option<RocmDenseView>,
    pub(super) qsa_k: Option<RocmDenseView>,
    pub(super) qsa_v: Option<RocmDenseView>,
    pub(super) qsa_o: Option<RocmDenseView>,
    pub(super) shared_gu: Option<RocmDenseView>,
    pub(super) shared_dn: Option<RocmDenseView>,
    pub(super) attn_hc_mix_up: Option<RocmDenseView>,
    pub(super) mlp_hc_mix_up: Option<RocmDenseView>,
}

pub(super) fn register_dense_view_if_probed(
    ctx: &RocmDriverContext,
    dw: Option<&DenseWeight>,
    probed_plans: &[RocmShapePlan],
) -> Option<RocmDenseView> {
    match dw {
        Some(w)
            if ctx.is_wmma_prefill_ready()
                && w.is_q4()
                && w.cols() % 64 == 0
                && w.rows() > 0 =>
        {
            let (panel_data, rows, cols, panel_bytes, scales_bytes) = w.q4_panel_info()?;
            let plan = probed_plans
                .iter()
                .find(|p| p.rows == rows && p.cols == cols)?;
            let gpu_rows = plan.gpu_rows.min(rows);
            let n_panels = (gpu_rows + 3) / 4;
            let upload_bytes = (n_panels * panel_bytes).min(panel_data.len());
            let view = ctx.upload_vram_view(&panel_data[..upload_bytes]).ok()?;
            Some(RocmDenseView {
                view,
                kind: RocmDenseKind::CompactQ4 {
                    panel_bytes: panel_bytes as u32,
                    scales_bytes: scales_bytes as u32,
                },
                gpu_rows,
            })
        }
        Some(DenseWeight::Gguf(m)) if m.rows > 0 => {
            let plan = probed_plans
                .iter()
                .find(|p| p.rows == m.rows && p.cols == m.cols)?;
            let kind = match m.ggml_type {
                GgmlType::Q8_0
                    if m.cols % 64 == 0 && ctx.fn_gguf_q8_0_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ8_0
                }
                GgmlType::Q4K
                    if m.cols % 256 == 0 && ctx.fn_gguf_q4_k_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ4K
                }
                GgmlType::Q5K
                    if m.cols % 256 == 0 && ctx.fn_gguf_q5_k_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ5K
                }
                GgmlType::Q6K
                    if m.cols % 256 == 0 && ctx.fn_gguf_q6_k_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ6K
                }
                _ => return None,
            };
            let gpu_rows = plan.gpu_rows.min(m.rows);
            let rb = m.row_bytes();
            let upload_bytes = (gpu_rows * rb).min(m.as_bytes().len());
            let view = ctx.upload_vram_view(&m.as_bytes()[..upload_bytes]).ok()?;
            Some(RocmDenseView {
                view,
                kind,
                gpu_rows,
            })
        }
        _ => None,
    }
}

/// Upload the first half of `lm_head` (up to 131,072 rows, ~130-260 MiB) into Radeon 880M
/// Carveout VRAM for concurrent CPU+GPU batch/verify `lm_head` computation.
pub(super) fn register_lm_head_rocm_view(
    ctx: &RocmDriverContext,
    bw: &BoundModelWeights,
) -> Option<RocmDenseView> {
    if let Ok(v) = std::env::var("TRIFORGE_ROCM_LM_HEAD") {
        let lv = v.trim().to_ascii_lowercase();
        if lv == "0" || lv == "off" || lv == "false" {
            return None;
        }
    }
    match bw.lm_head.as_ref()? {
        w if ctx.is_wmma_prefill_ready()
            && w.is_q4()
            && w.cols() % 64 == 0
            && w.rows() >= 65_536 =>
        {
            let (panel_data, rows, _, panel_bytes, scales_bytes) = w.q4_panel_info()?;
            let gpu_rows = (((rows / 2) / 64) * 64).min(131_072);
            let n_panels = (gpu_rows + 3) / 4;
            let upload_bytes = (n_panels * panel_bytes).min(panel_data.len());
            let view = ctx.upload_vram_view(&panel_data[..upload_bytes]).ok()?;
            Some(RocmDenseView {
                view,
                kind: RocmDenseKind::CompactQ4 {
                    panel_bytes: panel_bytes as u32,
                    scales_bytes: scales_bytes as u32,
                },
                gpu_rows,
            })
        }
        DenseWeight::Gguf(m) if m.rows >= 65_536 => {
            let kind = match m.ggml_type {
                GgmlType::Q8_0
                    if m.cols % 64 == 0 && ctx.fn_gguf_q8_0_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ8_0
                }
                GgmlType::Q4K
                    if m.cols % 256 == 0 && ctx.fn_gguf_q4_k_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ4K
                }
                GgmlType::Q5K
                    if m.cols % 256 == 0 && ctx.fn_gguf_q5_k_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ5K
                }
                GgmlType::Q6K
                    if m.cols % 256 == 0 && ctx.fn_gguf_q6_k_wmma_prefill.is_some() =>
                {
                    RocmDenseKind::GgufQ6K
                }
                _ => return None,
            };
            let gpu_rows = (((m.rows / 2) / 64) * 64).min(131_072);
            let upload_bytes = (gpu_rows * m.row_bytes()).min(m.as_bytes().len());
            let view = ctx.upload_vram_view(&m.as_bytes()[..upload_bytes]).ok()?;
            Some(RocmDenseView {
                view,
                kind,
                gpu_rows,
            })
        }
        _ => None,
    }
}


#[inline]
fn shape_plan_for(plans: &[RocmShapePlan], rows: usize, cols: usize) -> Option<&RocmShapePlan> {
    plans.iter().find(|p| p.rows == rows && p.cols == cols)
}

#[inline]
pub(super) fn shape_allows_rocm(plans: &[RocmShapePlan], batch: usize, rows: usize, cols: usize) -> bool {
    shape_plan_for(plans, rows, cols)
        .map(|p| batch >= p.min_batch)
        .unwrap_or(false)
}

#[inline]
pub(super) fn resolve_rocm_moe_min_hits() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("TRIFORGE_ROCM_MOE_MIN_HITS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

#[inline]
pub(super) fn ggml_type_supports_wmma(ctx: &RocmDriverContext, t: GgmlType, cols: usize) -> bool {
    match t {
        GgmlType::Q8_0 => cols % 64 == 0 && ctx.fn_gguf_q8_0_wmma_prefill.is_some(),
        GgmlType::Q4K => cols % 256 == 0 && ctx.fn_gguf_q4_k_wmma_prefill.is_some(),
        GgmlType::Q5K => cols % 256 == 0 && ctx.fn_gguf_q5_k_wmma_prefill.is_some(),
        GgmlType::Q6K => cols % 256 == 0 && ctx.fn_gguf_q6_k_wmma_prefill.is_some(),
        _ => false,
    }
}

#[inline]
unsafe fn launch_ggml_wmma_async(
    ctx: &RocmDriverContext,
    t: GgmlType,
    dev_w: *mut std::ffi::c_void,
    arena: &RocmPrefillArena,
    y_slot_off: usize,
    rows: u32,
    cols: u32,
    batch: u32,
) -> Result<(), String> {
    match t {
        GgmlType::Q8_0 => ctx.launch_gguf_q8_0_wmma_prefill_async(dev_w, arena, y_slot_off, rows, cols, batch),
        GgmlType::Q4K => ctx.launch_gguf_q4_k_wmma_prefill_async(dev_w, arena, y_slot_off, rows, cols, batch),
        GgmlType::Q5K => ctx.launch_gguf_q5_k_wmma_prefill_async(dev_w, arena, y_slot_off, rows, cols, batch),
        GgmlType::Q6K => ctx.launch_gguf_q6_k_wmma_prefill_async(dev_w, arena, y_slot_off, rows, cols, batch),
        other => Err(format!("unsupported WMMA ggml type: {}", other.as_str())),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_rocm_gguf_expert_chunk(
    ctx: &RocmDriverContext,
    p_arena: &mut RocmPrefillArena,
    g_raw: &[u8],
    u_raw: &[u8],
    d_raw: &[u8],
    g_type: GgmlType,
    u_type: GgmlType,
    d_type: GgmlType,
    x_gather: &[f32],
    hlen: usize,
    h_dim: usize,
    inter: usize,
    y_out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    act_buf: &mut [f32],
) -> bool {
    if hlen == 0 || h_dim % 64 != 0 || inter % 64 != 0 || g_type != u_type {
        return false;
    }
    if !ggml_type_supports_wmma(ctx, g_type, h_dim) || !ggml_type_supports_wmma(ctx, d_type, inter) {
        return false;
    }
    let u_off = (g_raw.len() + 255) & !255;
    let d_off = (u_off + u_raw.len() + 255) & !255;
    if d_off + d_raw.len() > p_arena.expert_w_cap {
        return false;
    }
    let max_chunk_y = (p_arena.y_cap / ((inter.max(h_dim) * 2) * 4)).max(1);
    let max_chunk = max_chunk_y.min(512).min(hlen);

    let (Ok(dev_g), Ok(dev_u), Ok(dev_d)) = (
        ctx.upload_expert_weights_async(p_arena, 0, g_raw),
        ctx.upload_expert_weights_async(p_arena, u_off, u_raw),
        ctx.upload_expert_weights_async(p_arena, d_off, d_raw),
    ) else {
        return false;
    };

    let mut off = 0usize;
    while off < hlen {
        let ch = (hlen - off).min(max_chunk);
        let x_sl = &x_gather[off * h_dim..(off + ch) * h_dim];
        let stage_ok = if g_type == GgmlType::Q8_0 {
            ctx.stage_wmma_activations_q8_32(p_arena, x_sl, ch, h_dim).is_ok()
        } else {
            ctx.stage_wmma_activations(p_arena, x_sl, ch, h_dim).is_ok()
        };
        let gu_bytes = ch * inter * 4;
        let up_y_off = (gu_bytes + 255) & !255;
        if !stage_ok
            || unsafe {
                launch_ggml_wmma_async(ctx, g_type, dev_g, p_arena, 0, inter as u32, h_dim as u32, ch as u32)
            }
            .is_err()
            || unsafe {
                launch_ggml_wmma_async(ctx, u_type, dev_u, p_arena, up_y_off, inter as u32, h_dim as u32, ch as u32)
            }
            .is_err()
            || ctx.synchronize().is_err()
            || p_arena.read_y_slot(0, &mut gate_buf[..ch * inter]).is_err()
            || p_arena.read_y_slot(up_y_off, &mut up_buf[..ch * inter]).is_err()
        {
            return false;
        }
        for hi in 0..ch {
            swiglu_zen5(
                &gate_buf[hi * inter..(hi + 1) * inter],
                &up_buf[hi * inter..(hi + 1) * inter],
                &mut act_buf[hi * inter..(hi + 1) * inter],
            );
        }
        let stage_dn_ok = if d_type == GgmlType::Q8_0 {
            ctx.stage_wmma_activations_q8_32(p_arena, &act_buf[..ch * inter], ch, inter).is_ok()
        } else {
            ctx.stage_wmma_activations(p_arena, &act_buf[..ch * inter], ch, inter).is_ok()
        };
        if !stage_dn_ok
            || unsafe {
                launch_ggml_wmma_async(ctx, d_type, dev_d, p_arena, 0, h_dim as u32, inter as u32, ch as u32)
            }
            .is_err()
            || ctx.synchronize().is_err()
            || p_arena.read_y_slot(0, &mut y_out[off * h_dim..(off + ch) * h_dim]).is_err()
        {
            return false;
        }
        off += ch;
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_dense_row_split_gpu_cpu_gemm(
    ctx: &RocmDriverContext,
    p_arena: &mut RocmPrefillArena,
    gpu_view: &RocmDenseView,
    dw: &DenseWeight,
    x_f32: &[f32],
    x_stride: usize,
    qx_in_opt: Option<&[QuantActBlock64]>,
    qx_scratch: &mut [QuantActBlock64],
    y_out: &mut [f32],
    batch: usize,
    pool: &Zen5SpinPool,
    shape_plans: &[RocmShapePlan],
    dispatches: &mut u64,
) -> bool {
    let rows = dw.rows();
    let cols = dw.cols();
    if cols % 64 != 0 || x_stride != cols || !shape_allows_rocm(shape_plans, batch, rows, cols) {
        return false;
    }
    run_dense_row_split_gpu_cpu_gemm_unchecked(
        ctx, p_arena, gpu_view, dw, x_f32, x_stride, qx_in_opt, qx_scratch, y_out, batch, pool,
        dispatches,
    )
}

/// Same-layer row-split concurrent CPU+GPU dense matrix multiply:
/// Launches rows `[0..gpu_rows)` on Radeon 880M WMMA asynchronously, computes rows `[gpu_rows..total_rows)`
/// in parallel on Zen 5 AVX-512, then synchronizes and merges per-token output rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dense_row_split_gpu_cpu_gemm_unchecked(
    ctx: &RocmDriverContext,
    p_arena: &mut RocmPrefillArena,
    gpu_view: &RocmDenseView,
    dw: &DenseWeight,
    x_f32: &[f32],
    x_stride: usize,
    qx_in_opt: Option<&[QuantActBlock64]>,
    qx_scratch: &mut [QuantActBlock64],
    y_out: &mut [f32],
    batch: usize,
    pool: &Zen5SpinPool,
    dispatches: &mut u64,
) -> bool {
    let total_rows = dw.rows();
    let cols = dw.cols();
    let gpu_rows = gpu_view.gpu_rows.min(total_rows);
    if batch == 0 || gpu_rows == 0 || cols % 64 != 0 || x_stride != cols {
        return false;
    }
    let cpu_rows = total_rows - gpu_rows;
    let col_blks = cols / 64;
    let need_qx = !dw.needs_f32_input();
    let max_chunk_y = (p_arena.y_cap / (gpu_rows * 4)).max(1);
    let max_chunk = max_chunk_y.min(512).min(batch);

    #[derive(Default)]
    struct RowSplitScratch {
        y_gpu_head: Vec<f32>,
        y_cpu_tail: Vec<f32>,
        local_qx: Vec<QuantActBlock64>,
    }
    thread_local! {
        static ROW_SPLIT_TLS: std::cell::RefCell<RowSplitScratch> =
            std::cell::RefCell::new(RowSplitScratch {
                y_gpu_head: Vec::new(),
                y_cpu_tail: Vec::new(),
                local_qx: Vec::new(),
            });
    }
    let mut scratch_guard = ROW_SPLIT_TLS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if cpu_rows > 0 {
        let need_g = max_chunk * gpu_rows;
        let need_c = max_chunk * cpu_rows;
        if scratch_guard.y_gpu_head.len() < need_g {
            scratch_guard.y_gpu_head.resize(need_g, 0.0);
        }
        if scratch_guard.y_cpu_tail.len() < need_c {
            scratch_guard.y_cpu_tail.resize(need_c, 0.0);
        }
    }
    let RowSplitScratch {
        y_gpu_head,
        y_cpu_tail,
        local_qx,
    } = &mut scratch_guard;

    let mut ok_all = true;
    let mut off = 0usize;
    while off < batch {
        let chunk = (batch - off).min(max_chunk);
        let x_chunk = &x_f32[off * cols..(off + chunk) * cols];

        let staged_ok = if gpu_view.kind.uses_q8_32_act() {
            ctx.stage_wmma_activations_q8_32_with(p_arena, x_chunk, chunk, cols, |n, f| {
                pool.parallel_for(n, |s, e| f(s, e));
            })
            .is_ok()
        } else {
            ctx.stage_wmma_activations_with(p_arena, x_chunk, chunk, cols, |n, f| {
                pool.parallel_for(n, |s, e| f(s, e));
            })
            .is_ok()
        };
        if !staged_ok
            || unsafe {
                launch_rocm_dense_wmma_async(
                    ctx,
                    gpu_view,
                    p_arena,
                    0,
                    gpu_rows as u32,
                    cols as u32,
                    chunk as u32,
                )
            }
            .is_err()
        {
            ok_all = false;
            break;
        }
        let async_d2h = p_arena
            .read_y_slot_async(ctx, 0, chunk * gpu_rows)
            .unwrap_or(false);
        ctx.flush_stream();

        if cpu_rows > 0 {
            let qx_chunk: &[QuantActBlock64] = if !need_qx {
                &[]
            } else if let Some(qx_all) = qx_in_opt {
                &qx_all[off * col_blks..(off + chunk) * col_blks]
            } else if qx_scratch.len() >= chunk * col_blks {
                for i in 0..chunk {
                    quantize_activations_even_odd_w4a8(
                        &x_chunk[i * cols..(i + 1) * cols],
                        &mut qx_scratch[i * col_blks..(i + 1) * col_blks],
                    );
                }
                &qx_scratch[..chunk * col_blks]
            } else {
                if local_qx.len() < chunk * col_blks {
                    local_qx.resize(chunk * col_blks, QuantActBlock64::default());
                }
                for i in 0..chunk {
                    quantize_activations_even_odd_w4a8(
                        &x_chunk[i * cols..(i + 1) * cols],
                        &mut local_qx[i * col_blks..(i + 1) * col_blks],
                    );
                }
                &local_qx[..chunk * col_blks]
            };
            if !dw.batched_gemm_row_range_f32_or_q(
                gpu_rows,
                total_rows,
                x_chunk,
                qx_chunk,
                chunk,
                &mut y_cpu_tail[..chunk * cpu_rows],
                pool,
            ) {
                let _ = ctx.synchronize();
                ok_all = false;
                break;
            }
            if ctx.synchronize().is_err() {
                ok_all = false;
                break;
            }
            let read_res = if async_d2h {
                p_arena.copy_y_slot_staged(0, &mut y_gpu_head[..chunk * gpu_rows])
            } else {
                p_arena.read_y_slot(0, &mut y_gpu_head[..chunk * gpu_rows])
            };
            if read_res.is_err() {
                ok_all = false;
                break;
            }
            for t in 0..chunk {
                let dst = &mut y_out[(off + t) * total_rows..(off + t + 1) * total_rows];
                dst[..gpu_rows].copy_from_slice(&y_gpu_head[t * gpu_rows..(t + 1) * gpu_rows]);
                dst[gpu_rows..].copy_from_slice(&y_cpu_tail[t * cpu_rows..(t + 1) * cpu_rows]);
            }
        } else {
            if ctx.synchronize().is_err() {
                ok_all = false;
                break;
            }
            let read_res = if async_d2h {
                p_arena.copy_y_slot_staged(0, &mut y_out[off * total_rows..(off + chunk) * total_rows])
            } else {
                p_arena.read_y_slot(0, &mut y_out[off * total_rows..(off + chunk) * total_rows])
            };
            if read_res.is_err() {
                ok_all = false;
                break;
            }
        }
        *dispatches += 1;
        off += chunk;
    }

    ROW_SPLIT_TLS.with(|c| *c.borrow_mut() = scratch_guard);
    ok_all
}

fn collect_distinct_rocm_shapes<'a>(bw: &'a BoundModelWeights) -> Vec<&'a DenseWeight> {
    let mut seen: Vec<(usize, usize)> = Vec::new();
    let mut reps: Vec<&'a DenseWeight> = Vec::new();
    fn maybe_push<'a>(
        seen: &mut Vec<(usize, usize)>,
        reps: &mut Vec<&'a DenseWeight>,
        w: Option<&'a DenseWeight>,
        valid_pred: impl FnOnce(usize, usize) -> bool,
    ) {
        let Some((rows, cols)) = dense_rocm_supported_dims(w) else {
            return;
        };
        if !valid_pred(rows, cols) {
            return;
        }
        if cols <= 4096 && !seen.contains(&(rows, cols)) {
            seen.push((rows, cols));
            reps.push(w.unwrap());
        }
    }
    for l in &bw.layers {
        match &l.mixer {
            LayerMixerWeights::Gdn {
                qkv_proj, out_proj, ..
            } => {
                maybe_push(&mut seen, &mut reps, qkv_proj.as_ref(), |r, _| r <= 12288);
                maybe_push(&mut seen, &mut reps, out_proj.as_ref(), |_, c| c == 4096);
            }
            LayerMixerWeights::Qsa {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ..
            } => {
                maybe_push(&mut seen, &mut reps, q_proj.as_ref(), |r, _| r == 8192 || r == 4096);
                maybe_push(&mut seen, &mut reps, k_proj.as_ref(), |r, _| r == 512);
                maybe_push(&mut seen, &mut reps, v_proj.as_ref(), |r, _| r == 512);
                maybe_push(&mut seen, &mut reps, o_proj.as_ref(), |_, c| c == 4096);
            }
        }
        maybe_push(&mut seen, &mut reps, l.shared_gate_up.as_ref(), |r, c| r <= 8192 && c <= 4096);
        maybe_push(&mut seen, &mut reps, l.shared_down.as_ref(), |r, c| r <= 4096 && c <= 4096);
        if let Some(ref hc) = l.attn_hc {
            maybe_push(&mut seen, &mut reps, Some(&hc.mix_up), |r, c| r <= 8192 && c <= 2048);
        }
        if let Some(ref hc) = l.mlp_hc {
            maybe_push(&mut seen, &mut reps, Some(&hc.mix_up), |r, c| r <= 8192 && c <= 2048);
        }
    }
    reps
}

fn compute_rocm_plan_cache_path(
    ctx: &RocmDriverContext,
    bw: &BoundModelWeights,
    hsaco_path: Option<&Path>,
    on_battery: bool,
) -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut h, b"rocm_plan_v2:");
    mix(&mut h, ctx.identity.name.as_bytes());
    mix(&mut h, ctx.identity.gcn_arch_name.as_bytes());
    mix(&mut h, bw.prefix.as_bytes());
    mix(&mut h, &(bw.layers.len() as u64).to_le_bytes());
    if let Some(kp) = hsaco_path {
        if let Ok(meta) = std::fs::metadata(kp) {
            mix(&mut h, &meta.len().to_le_bytes());
        }
    }
    for dw in collect_distinct_rocm_shapes(bw) {
        mix(&mut h, &(dw.rows() as u64).to_le_bytes());
        mix(&mut h, &(dw.cols() as u64).to_le_bytes());
    }
    mix(&mut h, &[u8::from(on_battery)]);
    Some(
        PathBuf::from(home)
            .join(".qwen4_foundry")
            .join("cache")
            .join("rocm_plans_v2")
            .join(format!("{h:016x}.txt")),
    )
}

fn load_cached_rocm_plans(path: &Path) -> Option<Vec<RocmShapePlan>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let header = lines.next()?.trim();
    if header != "V2" {
        return None;
    }
    let mut plans = Vec::new();
    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        if parts.len() != 4 {
            return None;
        }
        plans.push(RocmShapePlan {
            rows: parts[0].parse().ok()?,
            cols: parts[1].parse().ok()?,
            min_batch: parts[2].parse().ok()?,
            gpu_rows: parts[3].parse().ok()?,
        });
    }
    Some(plans)
}

fn save_cached_rocm_plans(path: &Path, plans: &[RocmShapePlan]) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut out = String::from("V2\n");
    for p in plans {
        out.push_str(&format!("{} {} {} {}\n", p.rows, p.cols, p.min_batch, p.gpu_rows));
    }
    let _ = std::fs::write(path, out);
}

pub(super) fn probe_rocm_shape_thresholds(
    ctx: &RocmDriverContext,
    bw: &BoundModelWeights,
    p_arena: &mut RocmPrefillArena,
    pool: &Zen5SpinPool,
    force_rocm_prefill: bool,
    hsaco_path: Option<&Path>,
    on_battery: bool,
) -> Vec<RocmShapePlan> {
    const N_ITERS: usize = 3;
    if !ctx.is_wmma_prefill_ready() && !ctx.is_gguf_wmma_prefill_ready() {
        return Vec::new();
    }
    let reprobe = std::env::var("TRIFORGE_ROCM_REPROBE").ok().as_deref() == Some("1");
    let cache_path = if !force_rocm_prefill {
        compute_rocm_plan_cache_path(ctx, bw, hsaco_path, on_battery)
    } else {
        None
    };
    if !reprobe {
        if let Some(ref cp) = cache_path {
            if let Some(cached) = load_cached_rocm_plans(cp) {
                eprintln!("[rocm-plan] loaded {} cached plans from {}", cached.len(), cp.display());
                return cached;
            }
        }
    }
    let shapes = collect_distinct_rocm_shapes(bw);
    let mut plans = Vec::new();
    for dw in shapes {
        let rows = dw.rows();
        let cols = dw.cols();
        if force_rocm_prefill {
            if rows >= 2048 {
                let gpu_rows = (((rows * 6 / 10) / 64) * 64).clamp(64, rows);
                plans.push(RocmShapePlan {
                    rows,
                    cols,
                    min_batch: 48,
                    gpu_rows,
                });
            } else if rows >= 512 {
                plans.push(RocmShapePlan {
                    rows,
                    cols,
                    min_batch: 64,
                    gpu_rows: rows,
                });
            }
            continue;
        }
        let (rv_opt, need_qx) = match dw {
            w if ctx.is_wmma_prefill_ready() && w.is_q4() => {
                if let Some((panel_data, _, _, panel_bytes, scales_bytes)) = w.q4_panel_info() {
                    (
                        ctx.upload_vram_view(panel_data).ok().map(|view| RocmDenseView {
                            view,
                            kind: RocmDenseKind::CompactQ4 {
                                panel_bytes: panel_bytes as u32,
                                scales_bytes: scales_bytes as u32,
                            },
                            gpu_rows: rows,
                        }),
                        true,
                    )
                } else {
                    (None, true)
                }
            }
            DenseWeight::Gguf(gm)
                if gm.ggml_type == GgmlType::Q8_0
                    && gm.cols % 64 == 0
                    && ctx.fn_gguf_q8_0_wmma_prefill.is_some() =>
            {
                (
                    ctx.upload_vram_view(gm.as_bytes()).ok().map(|view| RocmDenseView {
                        view,
                        kind: RocmDenseKind::GgufQ8_0,
                        gpu_rows: rows,
                    }),
                    false,
                )
            }
            DenseWeight::Gguf(gm)
                if gm.ggml_type == GgmlType::Q4K
                    && gm.cols % 256 == 0
                    && ctx.fn_gguf_q4_k_wmma_prefill.is_some() =>
            {
                (
                    ctx.upload_vram_view(gm.as_bytes()).ok().map(|view| RocmDenseView {
                        view,
                        kind: RocmDenseKind::GgufQ4K,
                        gpu_rows: rows,
                    }),
                    false,
                )
            }
            DenseWeight::Gguf(gm)
                if gm.ggml_type == GgmlType::Q5K
                    && gm.cols % 256 == 0
                    && ctx.fn_gguf_q5_k_wmma_prefill.is_some() =>
            {
                (
                    ctx.upload_vram_view(gm.as_bytes()).ok().map(|view| RocmDenseView {
                        view,
                        kind: RocmDenseKind::GgufQ5K,
                        gpu_rows: rows,
                    }),
                    false,
                )
            }
            DenseWeight::Gguf(gm)
                if gm.ggml_type == GgmlType::Q6K
                    && gm.cols % 256 == 0
                    && ctx.fn_gguf_q6_k_wmma_prefill.is_some() =>
            {
                (
                    ctx.upload_vram_view(gm.as_bytes()).ok().map(|view| RocmDenseView {
                        view,
                        kind: RocmDenseKind::GgufQ6K,
                        gpu_rows: rows,
                    }),
                    false,
                )
            }
            _ => (None, false),
        };
        let Some(mut rv) = rv_opt else {
            continue;
        };
        let probe_batches: &[usize] = if rows <= 8192 {
            &[128usize, 256usize]
        } else {
            &[128usize]
        };
        let mut chosen: Option<RocmShapePlan> = None;
        for &b in probe_batches {
            if b * rows * 4 > p_arena.y_cap {
                continue;
            }
            let x_p: Vec<f32> = (0..b * cols)
                .map(|i| (((i * 7 + 3) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let nblk = cols / 64;
            let mut qx_p = if need_qx {
                vec![QuantActBlock64::default(); b * nblk]
            } else {
                Vec::new()
            };
            if need_qx {
                for t in 0..b {
                    quantize_activations_even_odd_w4a8(
                        &x_p[t * cols..(t + 1) * cols],
                        &mut qx_p[t * nblk..(t + 1) * nblk],
                    );
                }
            }
            let mut qx_scratch = vec![QuantActBlock64::default(); b * nblk];
            let mut y_cpu = vec![0.0f32; b * rows];
            let mut y_gpu = vec![0.0f32; b * rows];

            // Warmup CPU (1x) and GPU (3x with flush_stream) so Radeon 880M boosts out of idle sleep
            dw.batched_gemm_f32_or_q(&x_p, &qx_p, b, &mut y_cpu, pool);
            rv.gpu_rows = rows;
            for _ in 0..3 {
                let _ = if rv.kind.uses_q8_32_act() {
                    ctx.stage_wmma_activations_q8_32(p_arena, &x_p, b, cols)
                } else {
                    ctx.stage_wmma_activations(p_arena, &x_p, b, cols)
                };
                let _ = unsafe {
                    launch_rocm_dense_wmma_async(
                        ctx,
                        &rv,
                        p_arena,
                        0,
                        rows as u32,
                        cols as u32,
                        b as u32,
                    )
                };
                ctx.flush_stream();
                let _ = ctx.synchronize();
            }

            let mut cpu_samples = [0.0f64; N_ITERS];
            for s in &mut cpu_samples {
                let tc = Instant::now();
                dw.batched_gemm_f32_or_q(&x_p, &qx_p, b, &mut y_cpu, pool);
                *s = tc.elapsed().as_secs_f64() * 1000.0;
            }
            cpu_samples.sort_by(|a, c| a.total_cmp(c));
            let cpu_med = cpu_samples[N_ITERS / 2];

            let mut gpu_samples = [0.0f64; N_ITERS];
            let mut gpu_ok = true;
            for s in &mut gpu_samples {
                let tg = Instant::now();
                let stage_res = if rv.kind.uses_q8_32_act() {
                    ctx.stage_wmma_activations_q8_32(p_arena, &x_p, b, cols)
                } else {
                    ctx.stage_wmma_activations(p_arena, &x_p, b, cols)
                };
                let ok = stage_res.is_ok()
                    && unsafe {
                        launch_rocm_dense_wmma_async(
                            ctx,
                            &rv,
                            p_arena,
                            0,
                            rows as u32,
                            cols as u32,
                            b as u32,
                        )
                    }
                    .is_ok()
                    && ctx.synchronize().is_ok()
                    && p_arena.read_y_slot(0, &mut y_gpu).is_ok();
                if !ok {
                    gpu_ok = false;
                    break;
                }
                *s = tg.elapsed().as_secs_f64() * 1000.0;
            }
            if !gpu_ok {
                continue;
            }
            gpu_samples.sort_by(|a, c| a.total_cmp(c));
            let gpu_med = gpu_samples[N_ITERS / 2];

            // Build up to 3 candidate splits and empirically time concurrent execution
            let mut cands: Vec<usize> = Vec::with_capacity(3);
            if rows >= 512 {
                let bal_frac = cpu_med / (cpu_med + gpu_med).max(1e-6);
                let bal_rows = (((rows as f64 * bal_frac) as usize) / 64) * 64;
                let bal_rows = bal_rows.clamp(64, rows.saturating_sub(64));
                if bal_rows >= 64 && bal_rows < rows {
                    cands.push(bal_rows);
                }
                let half_rows = (((rows / 2) / 64) * 64).clamp(64, rows.saturating_sub(64));
                if half_rows >= 64 && half_rows < rows && !cands.contains(&half_rows) {
                    cands.push(half_rows);
                }
            }
            if gpu_med < cpu_med * 0.95 && !cands.contains(&rows) {
                cands.push(rows);
            }

            let mut best_ms = f64::INFINITY;
            let mut best_rows = 0usize;
            for cand_rows in cands {
                rv.gpu_rows = cand_rows;
                let mut disp = 0u64;
                let mut par_samples = [0.0f64; N_ITERS];
                let mut ok = true;
                for s in &mut par_samples {
                    let tp = Instant::now();
                    if !run_dense_row_split_gpu_cpu_gemm_unchecked(
                        ctx,
                        p_arena,
                        &rv,
                        dw,
                        &x_p,
                        cols,
                        if need_qx { Some(&qx_p) } else { None },
                        &mut qx_scratch,
                        &mut y_gpu,
                        b,
                        pool,
                        &mut disp,
                    ) {
                        ok = false;
                        break;
                    }
                    *s = tp.elapsed().as_secs_f64() * 1000.0;
                }
                if ok {
                    par_samples.sort_by(|a, c| a.total_cmp(c));
                    let med = par_samples[N_ITERS / 2];
                    if med < best_ms {
                        best_ms = med;
                        best_rows = cand_rows;
                    }
                }
            }

            if best_rows > 0 && best_ms < cpu_med * 0.90 {
                let min_batch = if b <= 128 { 64 } else { 128 };
                eprintln!(
                    "[rocm-plan] {rows}x{cols} b={b}: cpu={cpu_med:.2}ms gpu={gpu_med:.2}ms best={best_ms:.2}ms gpu_rows={best_rows} min_b={min_batch}"
                );
                chosen = Some(RocmShapePlan {
                    rows,
                    cols,
                    min_batch,
                    gpu_rows: best_rows,
                });
                break;
            } else {
                eprintln!(
                    "[rocm-plan] {rows}x{cols} b={b}: skip (cpu={cpu_med:.2}ms gpu={gpu_med:.2}ms best={best_ms:.2}ms)"
                );
            }
        }
        if let Some(p) = chosen {
            plans.push(p);
        }
    }
    if let Some(ref cp) = cache_path {
        save_cached_rocm_plans(cp, &plans);
    }
    plans
}

pub(super) fn register_bound_rocm_views(
    ctx: &RocmDriverContext,
    bw: &BoundModelWeights,
    probed_plans: &[RocmShapePlan],
) -> (Vec<LayerRocmQ4Views>, usize) {
    let mut views = Vec::with_capacity(bw.layers.len());
    let mut reg_count = 0usize;
    for l in &bw.layers {
        let mut lv = LayerRocmQ4Views::default();
        match &l.mixer {
            LayerMixerWeights::Gdn {
                qkv_proj, out_proj, ..
            } => {
                lv.gdn_qkv = register_dense_view_if_probed(ctx, qkv_proj.as_ref(), probed_plans);
                lv.gdn_out = register_dense_view_if_probed(ctx, out_proj.as_ref(), probed_plans);
                reg_count +=
                    usize::from(lv.gdn_qkv.is_some()) + usize::from(lv.gdn_out.is_some());
            }
            LayerMixerWeights::Qsa {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ..
            } => {
                lv.qsa_q = register_dense_view_if_probed(ctx, q_proj.as_ref(), probed_plans);
                lv.qsa_k = register_dense_view_if_probed(ctx, k_proj.as_ref(), probed_plans);
                lv.qsa_v = register_dense_view_if_probed(ctx, v_proj.as_ref(), probed_plans);
                lv.qsa_o = register_dense_view_if_probed(ctx, o_proj.as_ref(), probed_plans);
                reg_count += usize::from(lv.qsa_q.is_some())
                    + usize::from(lv.qsa_k.is_some())
                    + usize::from(lv.qsa_v.is_some())
                    + usize::from(lv.qsa_o.is_some());
            }
        }
        lv.shared_gu =
            register_dense_view_if_probed(ctx, l.shared_gate_up.as_ref(), probed_plans);
        lv.shared_dn = register_dense_view_if_probed(ctx, l.shared_down.as_ref(), probed_plans);
        lv.attn_hc_mix_up = l
            .attn_hc
            .as_ref()
            .and_then(|hc| register_dense_view_if_probed(ctx, Some(&hc.mix_up), probed_plans));
        lv.mlp_hc_mix_up = l
            .mlp_hc
            .as_ref()
            .and_then(|hc| register_dense_view_if_probed(ctx, Some(&hc.mix_up), probed_plans));
        reg_count += usize::from(lv.shared_gu.is_some())
            + usize::from(lv.shared_dn.is_some())
            + usize::from(lv.attn_hc_mix_up.is_some())
            + usize::from(lv.mlp_hc_mix_up.is_some());
        views.push(lv);
    }
    (views, reg_count)
}
