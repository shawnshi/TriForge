//! Native zero-dependency `DFlash2DraftModel` block-parallel speculative drafter.
//!
//! Verified against `D:\projects\TriForge\models\Qwen4-35B-A3B-DFlash2`:
//! - 5 sliding-window GQA layers (`16Q / 2KV`, `head_dim = 128`, `sliding_window = 2048`, NeoX RoPE)
//! - Target hidden capture at `target_layer_ids = [19, 23, 27, 31, 35]` via the next layer's
//!   `attn_hc` collapsed output (`layers [20, 24, 28, 32, 36]`, zero extra FLOPs) -> `fc` `[2048, 10240]` -> `hidden_norm`
//! - `GroupedDynamicCausalConv` (`conv_kernel_size = 2`, `conv_group_size = 16`, layout `[side, tap, group]`)
//! - Causal intra-block attention over `[ctx_kv, blk_kv[0..=bi]]` (AVX-512 BF16 dot/axpy)
//! - `CandidateSelector` greedy sequential decoding (`pair_scale = 0.5`) over 7 masked positions x `top_k = 16`
//!   candidates using zero-copy mmapped BF16 `predecessor_codebook` / `successor_codebook`.

use std::path::Path;

use qwen4_hal_rocm::{RocmDriverContext, RocmPrefillArena, RocmZeroCopyView};
use qwen4_kernels_zen5::{
    bf16_to_f32, dot_bf16_f32_zen5, f32_to_bf16, fast_softmax_inplace_zen5,
    ggml_q8_0_lm_head_topk_par, q4_0_batched_gemm, q4_0_lm_head_topk_par,
    quantize_activations_even_odd_w4a8, quantize_activations_q8_32_par, rmsnorm_std_zen5,
    swiglu_zen5, weighted_accum_bf16_f32_zen5, CompactQ4Matrix, CompactQ4MatrixView,
    QuantActBlock64, QuantActBlockQ8_32, Zen5SpinPool, GGML_QK8_0,
};

use crate::safetensors::{MultiShardSafetensors, TensorDtype};

/// Calibrated pairwise transition weight for DFlash2's greedy sequential CandidateSelector.
const DFLASH2_PAIR_SCALE: f32 = 0.5;

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
}

impl DFlash2Config {
    pub fn from_config_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("读取 DFlash2 config.json 失败 ({}): {e}", path.display()))?;
        let val = qwen4_json::parse_str(&raw)
            .map_err(|e| format!("解析 DFlash2 config.json 失败: {e}"))?;
        let df = val
            .get("dflash_config")
            .ok_or("DFlash2 config.json 缺少 dflash_config 字段")?;
        let get_usize = |obj: &qwen4_json::Value, key: &str, def: usize| -> usize {
            obj.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(def)
        };
        let target_layer_ids: Vec<usize> = df
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        if target_layer_ids.is_empty() {
            return Err("DFlash2 target_layer_ids 为空".into());
        }
        let cfg = Self {
            hidden_size: get_usize(&val, "hidden_size", 2048),
            vocab_size: get_usize(&val, "vocab_size", 248320),
            num_hidden_layers: get_usize(&val, "num_hidden_layers", 5),
            intermediate_size: get_usize(&val, "intermediate_size", 6144),
            num_attention_heads: get_usize(&val, "num_attention_heads", 16),
            num_key_value_heads: get_usize(&val, "num_key_value_heads", 2),
            head_dim: get_usize(&val, "head_dim", 128),
            sliding_window: get_usize(&val, "sliding_window", 2048),
            rope_theta: val
                .get("rope_theta")
                .and_then(|v| v.as_f64())
                .unwrap_or(10_000_000.0),
            rms_norm_eps: val
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-6) as f32,
            block_size: get_usize(df, "block_size", 8),
            target_layer_ids,
            mask_token_id: get_usize(df, "mask_token_id", 248077) as u32,
            conv_kernel_size: get_usize(df, "conv_kernel_size", 2),
            conv_group_size: get_usize(df, "conv_group_size", 16),
            selector_rank: get_usize(df, "selector_rank", 256),
            selector_top_k: get_usize(df, "selector_top_k", 16),
            output_multiplier: df
                .get("output_multiplier")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
        };
        if cfg.block_size < 2 || cfg.block_size > 16 {
            return Err(format!("非法 DFlash2 block_size={}", cfg.block_size));
        }
        if cfg.head_dim != 128 {
            return Err(format!(
                "当前 DFlash2 内核要求 head_dim=128，实际={}",
                cfg.head_dim
            ));
        }
        if cfg.conv_kernel_size != 2 {
            return Err(format!(
                "当前 DFlash2 内核要求 conv_kernel_size=2，实际={}",
                cfg.conv_kernel_size
            ));
        }
        if cfg.conv_group_size == 0
            || cfg.num_key_value_heads == 0
            || cfg.num_attention_heads == 0
            || cfg.selector_top_k == 0
            || cfg.num_attention_heads % cfg.num_key_value_heads != 0
        {
            return Err("DFlash2 配置包含零值头数/分组/top_k 或 attention_heads 不能被 kv_heads 整除".into());
        }
        if cfg.hidden_size % 64 != 0 || cfg.hidden_size % cfg.conv_group_size != 0 {
            return Err("DFlash2 hidden_size 必须能被 64 与 conv_group_size 整除".into());
        }
        Ok(cfg)
    }
}

struct GroupedDynamicConvWeights {
    /// `[2 * 2 * hidden_size]` = `[side(0=pre, 1=post), tap(0=self, 1=prev), ch]`
    base_kernel: Vec<f32>,
    /// `[2 * 2 * num_groups, hidden_size]`
    kernel_projection: CompactQ4Matrix,
    group_size: usize,
    num_groups: usize,
}

impl GroupedDynamicConvWeights {
    #[inline]
    fn apply_side(
        &self,
        side: usize,
        x: &[f32],
        delta: &[f32],
        seq_len: usize,
        hidden: usize,
        out: &mut [f32],
    ) {
        let gsz = self.group_size;
        let ng = self.num_groups;
        let d_stride = 4 * ng;
        let b0 = &self.base_kernel[side * 2 * hidden..(side * 2 + 1) * hidden];
        let b1 = &self.base_kernel[(side * 2 + 1) * hidden..(side * 2 + 2) * hidden];
        let d_side_off = side * 2 * ng;
        for i in 0..seq_len {
            let x_cur = &x[i * hidden..(i + 1) * hidden];
            let d_row = &delta[i * d_stride + d_side_off..i * d_stride + d_side_off + 2 * ng];
            let d0 = &d_row[..ng];
            let d1 = &d_row[ng..2 * ng];
            let o_cur = &mut out[i * hidden..(i + 1) * hidden];
            if i == 0 {
                for c in 0..hidden {
                    let g = c / gsz;
                    o_cur[c] = (b0[c] + d0[g]) * x_cur[c];
                }
            } else {
                let x_prev = &x[(i - 1) * hidden..i * hidden];
                for c in 0..hidden {
                    let g = c / gsz;
                    let k0 = b0[c] + d0[g];
                    let k1 = b1[c] + d1[g];
                    o_cur[c] = k0.mul_add(x_cur[c], k1 * x_prev[c]);
                }
            }
        }
    }
}

struct DFlash2LayerWeights {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q_proj: CompactQ4Matrix,
    k_proj: CompactQ4Matrix,
    v_proj: CompactQ4Matrix,
    o_proj: CompactQ4Matrix,
    gate_up_proj: CompactQ4Matrix,
    down_proj: CompactQ4Matrix,
    attn_conv: GroupedDynamicConvWeights,
    mlp_conv: GroupedDynamicConvWeights,
}

#[derive(Clone)]
pub struct DFlash2KvSnapshot {
    k_bf16: Vec<Vec<u16>>,
    v_bf16: Vec<Vec<u16>>,
    pub seq_len: usize,
    window_start_pos: usize,
}

impl DFlash2KvSnapshot {
    pub fn resident_bytes(&self) -> usize {
        let mut total = 0usize;
        for v in &self.k_bf16 {
            total = total.saturating_add(v.len() * 2);
        }
        for v in &self.v_bf16 {
            total = total.saturating_add(v.len() * 2);
        }
        total
    }
}

struct DFlash2RollingKv {
    /// Per-layer BF16 KV buffers with amortized O(1) sliding window compaction.
    /// Live entries for layer `l` occupy `[head_tok[l] * kv_dim .. ]`.
    k_bf16: Vec<Vec<u16>>,
    v_bf16: Vec<Vec<u16>>,
    head_tok: Vec<usize>,
    kv_dim: usize,
    sliding_window: usize,
    /// Total committed context tokens processed so far
    seq_len: usize,
    /// Absolute position of entry 0 in the logical window
    window_start_pos: usize,
}

impl DFlash2RollingKv {
    fn new(num_layers: usize, kv_dim: usize, sliding_window: usize) -> Self {
        Self {
            k_bf16: (0..num_layers).map(|_| Vec::new()).collect(),
            v_bf16: (0..num_layers).map(|_| Vec::new()).collect(),
            head_tok: vec![0usize; num_layers],
            kv_dim,
            sliding_window,
            seq_len: 0,
            window_start_pos: 0,
        }
    }

    fn reset(&mut self) {
        for b in &mut self.k_bf16 {
            b.clear();
        }
        for b in &mut self.v_bf16 {
            b.clear();
        }
        self.head_tok.fill(0);
        self.seq_len = 0;
        self.window_start_pos = 0;
    }

    #[inline]
    fn k_slice(&self, layer: usize) -> &[u16] {
        let start = self.head_tok[layer] * self.kv_dim;
        &self.k_bf16[layer][start..]
    }

    #[inline]
    fn v_slice(&self, layer: usize) -> &[u16] {
        let start = self.head_tok[layer] * self.kv_dim;
        &self.v_bf16[layer][start..]
    }

    fn snapshot(&self) -> DFlash2KvSnapshot {
        let mut k_bf16 = Vec::with_capacity(self.k_bf16.len());
        let mut v_bf16 = Vec::with_capacity(self.v_bf16.len());
        for l in 0..self.k_bf16.len() {
            k_bf16.push(self.k_slice(l).to_vec());
            v_bf16.push(self.v_slice(l).to_vec());
        }
        DFlash2KvSnapshot {
            k_bf16,
            v_bf16,
            seq_len: self.seq_len,
            window_start_pos: self.window_start_pos,
        }
    }

    fn restore(&mut self, snap: &DFlash2KvSnapshot) {
        self.k_bf16 = snap.k_bf16.clone();
        self.v_bf16 = snap.v_bf16.clone();
        self.head_tok = vec![0usize; self.k_bf16.len()];
        self.seq_len = snap.seq_len;
        self.window_start_pos = snap.window_start_pos;
    }

    #[inline]
    fn cached_len(&self) -> usize {
        self.k_bf16
            .first()
            .map(|v| (v.len() / self.kv_dim).saturating_sub(self.head_tok[0]))
            .unwrap_or(0)
    }

    fn append_layer(&mut self, layer: usize, k_f32: &[f32], v_f32: &[f32], n_tok: usize) {
        let kv_dim = self.kv_dim;
        let kb = &mut self.k_bf16[layer];
        let vb = &mut self.v_bf16[layer];
        kb.reserve(n_tok * kv_dim);
        vb.reserve(n_tok * kv_dim);
        for i in 0..(n_tok * kv_dim) {
            kb.push(f32_to_bf16(k_f32[i]));
            vb.push(f32_to_bf16(v_f32[i]));
        }
        let total_tok = kb.len() / kv_dim;
        let live_tok = total_tok.saturating_sub(self.head_tok[layer]);
        if live_tok > self.sliding_window {
            self.head_tok[layer] = total_tok - self.sliding_window;
        }
        // Amortized O(1) compaction: shift left only once dead prefix reaches sliding_window
        if self.head_tok[layer] >= self.sliding_window && self.sliding_window > 0 {
            let start = self.head_tok[layer] * kv_dim;
            let live_elems = kb.len() - start;
            kb.copy_within(start.., 0);
            kb.truncate(live_elems);
            vb.copy_within(start.., 0);
            vb.truncate(live_elems);
            self.head_tok[layer] = 0;
        }
    }

    fn finish_append(&mut self, new_end_pos: usize) {
        self.seq_len = new_end_pos;
        self.window_start_pos = self.seq_len.saturating_sub(self.cached_len());
    }
}

struct DFlash2LayerRocmViews {
    q_proj: RocmZeroCopyView,
    k_proj: RocmZeroCopyView,
    v_proj: RocmZeroCopyView,
    o_proj: RocmZeroCopyView,
    gate_up_proj: RocmZeroCopyView,
    down_proj: RocmZeroCopyView,
}

struct DFlash2RocmCache {
    fc_view: RocmZeroCopyView,
    layer_views: Vec<DFlash2LayerRocmViews>,
    arena: RocmPrefillArena,
}

#[inline]
fn q4_gemm_rocm_or_cpu(
    rocm_opt: Option<(&RocmDriverContext, &mut RocmPrefillArena, &RocmZeroCopyView)>,
    mat: &CompactQ4Matrix,
    x_f32: &[f32],
    qx: &[QuantActBlock64],
    batch: usize,
    y_out: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if let Some((ctx, arena, view)) = rocm_opt {
        if mat.cols % 64 == 0
            && mat.rows > 0
            && batch > 0
            && ctx.stage_wmma_activations(arena, x_f32, batch, mat.cols).is_ok()
            && unsafe {
                ctx.launch_q4_dense_wmma_prefill_async(
                    view.dev_ptr,
                    arena,
                    0,
                    mat.rows as u32,
                    mat.cols as u32,
                    mat.panel_bytes as u32,
                    mat.scales_bytes as u32,
                    batch as u32,
                )
            }
            .is_ok()
            && ctx.synchronize().is_ok()
            && arena.read_y_slot(0, y_out).is_ok()
        {
            return;
        }
    }
    q4_0_batched_gemm(mat, qx, batch, y_out, pool);
}

/// Truncate scored draft tokens by cumulative marginal confidence (`cum_p >= cum_threshold`).
/// Always retains at least `min_k` tokens (capped by `max_k` and `scored.len()`).
pub fn truncate_by_cumulative_confidence(
    scored: &[(u32, f32)],
    min_k: usize,
    max_k: usize,
    cum_threshold: f32,
) -> Vec<u32> {
    let lim = scored.len().min(max_k);
    if lim == 0 {
        return Vec::new();
    }
    if cum_threshold <= 0.0 {
        return scored.iter().take(lim).map(|&(t, _)| t).collect();
    }
    let mut out = Vec::with_capacity(lim);
    let mut cum_p = 1.0f32;
    for (idx, &(tok, prob)) in scored.iter().take(lim).enumerate() {
        cum_p *= prob.clamp(0.0, 1.0);
        if idx >= min_k && cum_p < cum_threshold {
            break;
        }
        out.push(tok);
    }
    out
}

pub struct DFlash2Drafter {
    pub cfg: DFlash2Config,
    /// Keeps `model.safetensors` mmap alive for zero-copy codebook lookups (0 MB private RAM)
    st: MultiShardSafetensors,
    pred_cb_key: String,
    succ_cb_key: String,
    fc: CompactQ4Matrix,
    hidden_norm: Vec<f32>,
    final_norm: Vec<f32>,
    hidden_projection: CompactQ4Matrix,
    layers: Vec<DFlash2LayerWeights>,
    rocm_cache: Option<DFlash2RocmCache>,
    kv: DFlash2RollingKv,
    inv_freq: [f32; 64],
    // Reusable scratch buffers for zero-alloc block drafting
    scr_hidden: Vec<f32>,
    scr_normed: Vec<f32>,
    scr_pre: Vec<f32>,
    scr_sub: Vec<f32>,
    scr_conv_out: Vec<f32>,
    scr_delta: Vec<f32>,
    scr_q: Vec<f32>,
    scr_k: Vec<f32>,
    scr_v: Vec<f32>,
    scr_attn_out: Vec<f32>,
    scr_gu: Vec<f32>,
    scr_act: Vec<f32>,
    scr_qx_h: Vec<QuantActBlock64>,
    scr_qx_i: Vec<QuantActBlock64>,
    scr_lm_worker: Vec<(usize, f32)>,
    scr_lm_merged: Vec<(usize, f32)>,
    scr_lm_counts: Vec<usize>,
    scr_h_gate: Vec<f32>,
}

/// Target `lm_head` view supported by `DFlash2Drafter` (Safetensors `CompactQ4` or GGUF `Q8_0`).
#[derive(Clone, Copy)]
pub enum DraftLmHead<'a> {
    Q4(CompactQ4MatrixView<'a>),
    GgufQ8_0 {
        raw: &'a [u8],
        rows: usize,
        cols: usize,
    },
}

/// Zero-alloc KV-shared GQA attention over `[ctx_kv, blk_kv[0..bs_eff]]` (strictly causal intra-block).
/// Groups up to 2 block tokens x all `gqa` Q heads per KV head so every `ctx_k`/`ctx_v` row is read once.
#[allow(clippy::too_many_arguments)]
fn dflash2_gqa_kv_shared_causal(
    q_ref: &[f32],
    k_blk_ref: &[f32],
    v_blk_ref: &[f32],
    ctx_k: &[u16],
    ctx_v: &[u16],
    ctx_len: usize,
    bs_eff: usize,
    n_q: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
    out_buf: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let h = n_q * hd;
    let kv_dim = n_kv * hd;
    let gqa = n_q / n_kv;
    let total_kv = ctx_len + bs_eff;
    let out_addr = out_buf.as_mut_ptr() as usize;

    thread_local! {
        static DF2_GQA_SCORES_TLS: std::cell::RefCell<Vec<f32>> =
            std::cell::RefCell::new(Vec::new());
    }

    let pairs_per_kv = (bs_eff + 1) / 2;
    let n_tasks = n_kv * pairs_per_kv;
    pool.parallel_for_dynamic(n_tasks, 1, |t_start, t_end| {
        DF2_GQA_SCORES_TLS.with(|cell| {
            let mut scores = cell.borrow_mut();
            let max_rows = 2 * gqa;
            let need = max_rows * total_kv;
            if scores.len() < need {
                scores.resize(need, 0.0);
            }
            for task in t_start..t_end {
                let kvh = task / pairs_per_kv;
                let pair_idx = task % pairs_per_kv;
                let bi_start = pair_idx * 2;
                let bi_end = (bi_start + 2).min(bs_eff);
                let n_bi = bi_end - bi_start;
                let n_rows = n_bi * gqa;

                // Pass 1: read each ctx_k[c_i] ONCE across all n_rows = n_bi * gqa queries
                for c_i in 0..ctx_len {
                    let k_off = c_i * kv_dim + kvh * hd;
                    let kv_row = &ctx_k[k_off..k_off + hd];
                    for b_rel in 0..n_bi {
                        let bi = bi_start + b_rel;
                        for g_i in 0..gqa {
                            let qh = kvh * gqa + g_i;
                            let qv = &q_ref[bi * h + qh * hd..bi * h + (qh + 1) * hd];
                            let r_idx = b_rel * gqa + g_i;
                            scores[r_idx * total_kv + c_i] =
                                dot_bf16_f32_zen5(qv, kv_row) * scale;
                        }
                    }
                }
                // Causal intra-block Q*K^T
                for b_rel in 0..n_bi {
                    let bi = bi_start + b_rel;
                    let active_blk = bi + 1;
                    for b_j in 0..active_blk {
                        let k_off = b_j * kv_dim + kvh * hd;
                        let kv_blk = &k_blk_ref[k_off..k_off + hd];
                        for g_i in 0..gqa {
                            let qh = kvh * gqa + g_i;
                            let qv = &q_ref[bi * h + qh * hd..bi * h + (qh + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot = qv[d].mul_add(kv_blk[d], dot);
                            }
                            let r_idx = b_rel * gqa + g_i;
                            scores[r_idx * total_kv + ctx_len + b_j] = dot * scale;
                        }
                    }
                }
                // Softmax + clear output
                for b_rel in 0..n_bi {
                    let bi = bi_start + b_rel;
                    let active_kv = ctx_len + bi + 1;
                    for g_i in 0..gqa {
                        let r_idx = b_rel * gqa + g_i;
                        fast_softmax_inplace_zen5(
                            &mut scores[r_idx * total_kv..r_idx * total_kv + active_kv],
                        );
                        let qh = kvh * gqa + g_i;
                        let ov = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(bi * h + qh * hd),
                                hd,
                            )
                        };
                        ov.fill(0.0);
                    }
                }
                // Pass 2: read each ctx_v[c_i] ONCE across all n_rows = n_bi * gqa queries
                for c_i in 0..ctx_len {
                    let v_off = c_i * kv_dim + kvh * hd;
                    let vv_row = &ctx_v[v_off..v_off + hd];
                    for b_rel in 0..n_bi {
                        let bi = bi_start + b_rel;
                        for g_i in 0..gqa {
                            let r_idx = b_rel * gqa + g_i;
                            let w = scores[r_idx * total_kv + c_i];
                            let qh = kvh * gqa + g_i;
                            let ov = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(bi * h + qh * hd),
                                    hd,
                                )
                            };
                            weighted_accum_bf16_f32_zen5(ov, vv_row, w);
                        }
                    }
                }
                // Intra-block P*V
                for b_rel in 0..n_bi {
                    let bi = bi_start + b_rel;
                    let active_blk = bi + 1;
                    for b_j in 0..active_blk {
                        let v_off = b_j * kv_dim + kvh * hd;
                        let vv_blk = &v_blk_ref[v_off..v_off + hd];
                        for g_i in 0..gqa {
                            let r_idx = b_rel * gqa + g_i;
                            let w = scores[r_idx * total_kv + ctx_len + b_j];
                            let qh = kvh * gqa + g_i;
                            let ov = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(bi * h + qh * hd),
                                    hd,
                                )
                            };
                            for d in 0..hd {
                                ov[d] = w.mul_add(vv_blk[d], ov[d]);
                            }
                        }
                    }
                }
                let _ = n_rows;
            }
        });
    });
}

impl DFlash2Drafter {
    pub fn load_from_dir(dir: &Path, pool: &Zen5SpinPool) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let cfg = DFlash2Config::from_config_json(&cfg_path)?;
        let st = MultiShardSafetensors::open_dir(dir, true)?;

        let load_bf16_vec = |name: &str| -> Result<Vec<f32>, String> {
            let e = st
                .get_entry(name)
                .ok_or_else(|| format!("DFlash2 缺少张量: {name}"))?;
            if e.dtype != TensorDtype::BF16 {
                return Err(format!("DFlash2 {name} 期望 BF16，实际 {:?}", e.dtype));
            }
            let raw = st
                .tensor_bytes(name)
                .ok_or_else(|| format!("DFlash2 无法读取 {name}"))?;
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])));
            }
            Ok(out)
        };

        let load_q4 = |name: &str| -> Result<CompactQ4Matrix, String> {
            let e = st
                .get_entry(name)
                .ok_or_else(|| format!("DFlash2 缺少张量: {name}"))?;
            if e.dtype != TensorDtype::BF16 || e.shape.len() != 2 {
                return Err(format!(
                    "DFlash2 {name} 期望 2D BF16，实际 {:?} {:?}",
                    e.dtype, e.shape
                ));
            }
            let raw = st
                .tensor_bytes(name)
                .ok_or_else(|| format!("DFlash2 无法读取 {name}"))?;
            Ok(CompactQ4Matrix::from_bf16_le_bytes_par(
                raw, e.shape[0], e.shape[1], pool,
            ))
        };

        let fc = load_q4("fc.weight")?;
        let hidden_norm = load_bf16_vec("hidden_norm.weight")?;
        let final_norm = load_bf16_vec("norm.weight")?;
        let hidden_projection = load_q4("candidate_selector.hidden_projection.weight")?;

        let pred_cb_key = "candidate_selector.predecessor_codebook".to_string();
        let succ_cb_key = "candidate_selector.successor_codebook".to_string();
        if st.get_entry(&pred_cb_key).is_none() || st.get_entry(&succ_cb_key).is_none() {
            return Err("DFlash2 缺少 candidate_selector codebook 张量".into());
        }

        let ng = cfg.hidden_size / cfg.conv_group_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("layers.{l}");
            let g_name = format!("{pfx}.mlp.gate_proj.weight");
            let u_name = format!("{pfx}.mlp.up_proj.weight");
            let ge = st
                .get_entry(&g_name)
                .ok_or_else(|| format!("缺少 {g_name}"))?;
            let ue = st
                .get_entry(&u_name)
                .ok_or_else(|| format!("缺少 {u_name}"))?;
            if ge.dtype != crate::safetensors::TensorDtype::BF16
                || ue.dtype != crate::safetensors::TensorDtype::BF16
                || ge.shape.len() != 2
                || ue.shape.len() != 2
                || ge.shape[1] != ue.shape[1]
            {
                return Err(format!("DFlash2 {g_name}/{u_name} 须为同列宽 BF16 二维张量"));
            }
            let g_raw = st.tensor_bytes(&g_name).ok_or("无法读取 gate_proj")?;
            let u_raw = st.tensor_bytes(&u_name).ok_or("无法读取 up_proj")?;
            let gate_up_proj = CompactQ4Matrix::from_bf16_le_bytes_concat_par(
                &[(g_raw, ge.shape[0]), (u_raw, ue.shape[0])],
                ge.shape[1],
                pool,
            );

            let attn_conv = GroupedDynamicConvWeights {
                base_kernel: load_bf16_vec(&format!("{pfx}.attention_conv.base_kernel"))?,
                kernel_projection: load_q4(&format!(
                    "{pfx}.attention_conv.kernel_projection.weight"
                ))?,
                group_size: cfg.conv_group_size,
                num_groups: ng,
            };
            let mlp_conv = GroupedDynamicConvWeights {
                base_kernel: load_bf16_vec(&format!("{pfx}.mlp_conv.base_kernel"))?,
                kernel_projection: load_q4(&format!("{pfx}.mlp_conv.kernel_projection.weight"))?,
                group_size: cfg.conv_group_size,
                num_groups: ng,
            };

            layers.push(DFlash2LayerWeights {
                input_layernorm: load_bf16_vec(&format!("{pfx}.input_layernorm.weight"))?,
                post_attention_layernorm: load_bf16_vec(&format!(
                    "{pfx}.post_attention_layernorm.weight"
                ))?,
                q_norm: load_bf16_vec(&format!("{pfx}.self_attn.q_norm.weight"))?,
                k_norm: load_bf16_vec(&format!("{pfx}.self_attn.k_norm.weight"))?,
                q_proj: load_q4(&format!("{pfx}.self_attn.q_proj.weight"))?,
                k_proj: load_q4(&format!("{pfx}.self_attn.k_proj.weight"))?,
                v_proj: load_q4(&format!("{pfx}.self_attn.v_proj.weight"))?,
                o_proj: load_q4(&format!("{pfx}.self_attn.o_proj.weight"))?,
                gate_up_proj,
                down_proj: load_q4(&format!("{pfx}.mlp.down_proj.weight"))?,
                attn_conv,
                mlp_conv,
            });
        }

        let mut inv_freq = [0.0f32; 64];
        for i in 0..64 {
            inv_freq[i] = (1.0f64 / cfg.rope_theta.powf((2 * i) as f64 / 128.0)) as f32;
        }

        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let bs = cfg.block_size;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let h_blks = h / 64;
        let i_blks = inter / 64;
        let n_draft = bs - 1;
        let top_k = cfg.selector_top_k;
        let nt = pool.num_threads().max(1);

        Ok(Self {
            kv: DFlash2RollingKv::new(cfg.num_hidden_layers, kv_dim, cfg.sliding_window),
            inv_freq,
            scr_hidden: vec![0.0; bs * h],
            scr_normed: vec![0.0; bs * h],
            scr_pre: vec![0.0; bs * h],
            scr_sub: vec![0.0; bs * h],
            scr_conv_out: vec![0.0; bs * h],
            scr_delta: vec![0.0; bs * 4 * ng],
            scr_q: vec![0.0; bs * h],
            scr_k: vec![0.0; bs * kv_dim],
            scr_v: vec![0.0; bs * kv_dim],
            scr_attn_out: vec![0.0; bs * h],
            scr_gu: vec![0.0; bs * 2 * inter],
            scr_act: vec![0.0; bs * inter],
            scr_qx_h: vec![QuantActBlock64::default(); bs * h_blks],
            scr_qx_i: vec![QuantActBlock64::default(); bs * i_blks],
            scr_lm_worker: vec![(usize::MAX, f32::NEG_INFINITY); nt * n_draft * top_k],
            scr_lm_merged: vec![(usize::MAX, f32::NEG_INFINITY); n_draft * top_k],
            scr_lm_counts: vec![0usize; n_draft],
            scr_h_gate: vec![0.0; n_draft * cfg.selector_rank],
            cfg,
            st,
            pred_cb_key,
            succ_cb_key,
            fc,
            hidden_norm,
            final_norm,
            hidden_projection,
            layers,
            rocm_cache: None,
        })
    }

    /// Upload DFlash2's compact 5-layer Q4 weights into Radeon 880M Carveout VRAM (~120-260 MiB)
    /// to eliminate CPU L3 cache thrashing and draft latency during single-stream decode.
    pub fn attach_rocm(&mut self, ctx: &RocmDriverContext) -> Result<(), String> {
        if !ctx.is_wmma_prefill_ready() {
            return Err("ROCm WMMA prefill kernels not loaded".into());
        }
        let max_in = self.concat_dim().max(self.cfg.intermediate_size).max(self.cfg.hidden_size);
        let arena = ctx.alloc_prefill_arena(64, max_in, 4 * 1024 * 1024)?;
        let fc_view = ctx.upload_vram_view(&self.fc.panel_data)?;
        let mut layer_views = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layer_views.push(DFlash2LayerRocmViews {
                q_proj: ctx.upload_vram_view(&l.q_proj.panel_data)?,
                k_proj: ctx.upload_vram_view(&l.k_proj.panel_data)?,
                v_proj: ctx.upload_vram_view(&l.v_proj.panel_data)?,
                o_proj: ctx.upload_vram_view(&l.o_proj.panel_data)?,
                gate_up_proj: ctx.upload_vram_view(&l.gate_up_proj.panel_data)?,
                down_proj: ctx.upload_vram_view(&l.down_proj.panel_data)?,
            });
        }
        self.rocm_cache = Some(DFlash2RocmCache {
            fc_view,
            layer_views,
            arena,
        });
        Ok(())
    }

    /// Release all Radeon 880M VRAM views before dropping `RocmDriverContext`.
    pub fn detach_rocm(&mut self) {
        self.rocm_cache = None;
    }

    #[inline]
    pub fn is_rocm_attached(&self) -> bool {
        self.rocm_cache.is_some()
    }

    #[inline]
    pub fn reset(&mut self) {
        self.kv.reset();
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.kv.seq_len
    }

    #[inline]
    pub fn snapshot_kv(&self) -> DFlash2KvSnapshot {
        self.kv.snapshot()
    }

    #[inline]
    pub fn restore_kv(&mut self, snap: &DFlash2KvSnapshot) {
        self.kv.restore(snap);
    }

    /// Concatenated target-hidden input dim (`5 * 2048 = 10240`).
    #[inline]
    pub fn concat_dim(&self) -> usize {
        self.cfg.target_layer_ids.len() * self.cfg.hidden_size
    }

    /// Ingest captured target hidden states (`[n_tokens * concat_dim]`) into the rolling sliding-window KV cache.
    /// Automatically skips tokens older than `sliding_window`.
    pub fn ingest_target_hidden(
        &mut self,
        target_hidden_concat: &[f32],
        start_pos: usize,
        n_tokens: usize,
        pool: &Zen5SpinPool,
    ) {
        self.ingest_target_hidden_with_rocm(target_hidden_concat, start_pos, n_tokens, pool, None);
    }

    pub fn ingest_target_hidden_with_rocm(
        &mut self,
        target_hidden_concat: &[f32],
        start_pos: usize,
        n_tokens: usize,
        pool: &Zen5SpinPool,
        rocm_ctx: Option<&RocmDriverContext>,
    ) {
        if n_tokens == 0 {
            return;
        }
        let c_dim = self.concat_dim();
        debug_assert!(target_hidden_concat.len() >= n_tokens * c_dim);
        let skip = n_tokens.saturating_sub(self.cfg.sliding_window);
        let active_n = n_tokens - skip;
        let eff_start_pos = start_pos + skip;
        let h = self.cfg.hidden_size;
        let kv_dim = self.kv.kv_dim;
        let c_blks = c_dim / 64;
        let h_blks = h / 64;
        let eps = self.cfg.rms_norm_eps;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;

        // Chunk in slices of <= 64 tokens to bound temporary memory and stay L2-friendly
        let mut off = 0usize;
        let mut qx_c = vec![QuantActBlock64::default(); active_n.min(64) * c_blks];
        let mut ctx_h = vec![0.0f32; active_n.min(64) * h];
        let mut qx_h = vec![QuantActBlock64::default(); active_n.min(64) * h_blks];
        let mut k_buf = vec![0.0f32; active_n.min(64) * kv_dim];
        let mut v_buf = vec![0.0f32; active_n.min(64) * kv_dim];
        let mut norm_tmp = vec![0.0f32; hd.max(h)];

        while off < active_n {
            let chunk = (active_n - off).min(64);
            let src_base = (skip + off) * c_dim;
            for t in 0..chunk {
                quantize_activations_even_odd_w4a8(
                    &target_hidden_concat[src_base + t * c_dim..src_base + (t + 1) * c_dim],
                    &mut qx_c[t * c_blks..(t + 1) * c_blks],
                );
            }
            let fc_rocm = match (rocm_ctx, self.rocm_cache.as_mut()) {
                (Some(c), Some(rc)) => Some((c, &mut rc.arena, &rc.fc_view)),
                _ => None,
            };
            q4_gemm_rocm_or_cpu(
                fc_rocm,
                &self.fc,
                &target_hidden_concat[src_base..src_base + chunk * c_dim],
                &qx_c[..chunk * c_blks],
                chunk,
                &mut ctx_h[..chunk * h],
                pool,
            );
            for t in 0..chunk {
                let sl = &mut ctx_h[t * h..(t + 1) * h];
                rmsnorm_std_zen5(sl, &self.hidden_norm, eps, &mut norm_tmp[..h]);
                sl.copy_from_slice(&norm_tmp[..h]);
                quantize_activations_even_odd_w4a8(sl, &mut qx_h[t * h_blks..(t + 1) * h_blks]);
            }

            for (l_idx, layer) in self.layers.iter().enumerate() {
                let k_rocm = match (rocm_ctx, self.rocm_cache.as_mut()) {
                    (Some(c), Some(rc)) => Some((c, &mut rc.arena, &rc.layer_views[l_idx].k_proj)),
                    _ => None,
                };
                q4_gemm_rocm_or_cpu(
                    k_rocm,
                    &layer.k_proj,
                    &ctx_h[..chunk * h],
                    &qx_h[..chunk * h_blks],
                    chunk,
                    &mut k_buf[..chunk * kv_dim],
                    pool,
                );
                let v_rocm = match (rocm_ctx, self.rocm_cache.as_mut()) {
                    (Some(c), Some(rc)) => Some((c, &mut rc.arena, &rc.layer_views[l_idx].v_proj)),
                    _ => None,
                };
                q4_gemm_rocm_or_cpu(
                    v_rocm,
                    &layer.v_proj,
                    &ctx_h[..chunk * h],
                    &qx_h[..chunk * h_blks],
                    chunk,
                    &mut v_buf[..chunk * kv_dim],
                    pool,
                );
                for t in 0..chunk {
                    let pos = eff_start_pos + off + t;
                    let kt = &mut k_buf[t * kv_dim..(t + 1) * kv_dim];
                    for kh in 0..n_kv {
                        let hs = &mut kt[kh * hd..(kh + 1) * hd];
                        rmsnorm_std_zen5(hs, &layer.k_norm, eps, &mut norm_tmp[..hd]);
                        hs.copy_from_slice(&norm_tmp[..hd]);
                        apply_neox_rope_128(hs, pos, &self.inv_freq);
                    }
                }
                self.kv
                    .append_layer(l_idx, &k_buf[..chunk * kv_dim], &v_buf[..chunk * kv_dim], chunk);
            }
            off += chunk;
        }
        self.kv.finish_append(start_pos + n_tokens);
    }

    /// Run one parallel block draft forward pass anchored at `anchor_tok` (position `anchor_pos`).
    /// Returns `block_size - 1` (7) drafted tokens selected by greedy sequential CandidateSelector (`pair_scale = 0.5`).
    pub fn propose_block(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        embed_tokens_bf16: &[u8],
        lm_head_q4: CompactQ4MatrixView<'_>,
        pool: &Zen5SpinPool,
    ) -> Result<Vec<u32>, String> {
        let scored = self.propose_block_scored_with_rocm(
            anchor_tok,
            anchor_pos,
            embed_tokens_bf16,
            DraftLmHead::Q4(lm_head_q4),
            self.cfg.block_size.saturating_sub(1),
            pool,
            None,
        )?;
        Ok(scored.into_iter().map(|(t, _)| t).collect())
    }

    /// Adaptive block drafting with causal `bs_eff = (1 + max_k).clamp(2, block_size)`,
    /// optional Radeon 880M VRAM execution, and cumulative confidence truncation.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block_adaptive(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        embed_tokens_bf16: &[u8],
        lm_head_q4: CompactQ4MatrixView<'_>,
        pool: &Zen5SpinPool,
        min_k: usize,
        max_k: usize,
        cum_threshold: f32,
        rocm_ctx: Option<&RocmDriverContext>,
    ) -> Result<Vec<u32>, String> {
        let scored = self.propose_block_scored_with_rocm(
            anchor_tok,
            anchor_pos,
            embed_tokens_bf16,
            DraftLmHead::Q4(lm_head_q4),
            max_k,
            pool,
            rocm_ctx,
        )?;
        Ok(truncate_by_cumulative_confidence(&scored, min_k, max_k, cum_threshold))
    }

    /// Adaptive block drafting from pre-decoded FP32 `[bs_eff * hidden_size]` embeddings
    /// (enables GGUF target models with `Q8_0` or `CompactQ4` `lm_head`).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block_adaptive_from_embeds(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        block_embeds_f32: &[f32],
        lm_head: DraftLmHead<'_>,
        pool: &Zen5SpinPool,
        min_k: usize,
        max_k: usize,
        cum_threshold: f32,
        rocm_ctx: Option<&RocmDriverContext>,
    ) -> Result<Vec<u32>, String> {
        let bs_eff = (1 + max_k).clamp(2, self.cfg.block_size);
        let h = self.cfg.hidden_size;
        if block_embeds_f32.len() < bs_eff * h {
            return Err(format!(
                "DFlash2 block_embeds_f32 too short: got {}, need {}",
                block_embeds_f32.len(),
                bs_eff * h
            ));
        }
        self.scr_hidden[..bs_eff * h].copy_from_slice(&block_embeds_f32[..bs_eff * h]);
        let scored = self.propose_block_scored_inner(
            anchor_tok,
            anchor_pos,
            bs_eff,
            lm_head,
            pool,
            rocm_ctx,
        )?;
        Ok(truncate_by_cumulative_confidence(&scored, min_k, max_k, cum_threshold))
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_block_scored_with_rocm(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        embed_tokens_bf16: &[u8],
        lm_head: DraftLmHead<'_>,
        max_k: usize,
        pool: &Zen5SpinPool,
        rocm_ctx: Option<&RocmDriverContext>,
    ) -> Result<Vec<(u32, f32)>, String> {
        let bs_eff = (1 + max_k).clamp(2, self.cfg.block_size);
        let h = self.cfg.hidden_size;
        // 1. Embed [anchor_tok, MASK, MASK, ..., MASK] (length bs_eff)
        let mut block_ids = [self.cfg.mask_token_id; 16];
        block_ids[0] = anchor_tok;
        for i in 0..bs_eff {
            let tid = block_ids[i] as usize;
            let byte_off = tid * h * 2;
            if byte_off + h * 2 > embed_tokens_bf16.len() {
                return Err(format!("DFlash2 embed_tokens越界 tid={tid}"));
            }
            let src = &embed_tokens_bf16[byte_off..byte_off + h * 2];
            let dst = &mut self.scr_hidden[i * h..(i + 1) * h];
            for d in 0..h {
                dst[d] = bf16_to_f32(u16::from_le_bytes([src[2 * d], src[2 * d + 1]]));
            }
        }
        self.propose_block_scored_inner(anchor_tok, anchor_pos, bs_eff, lm_head, pool, rocm_ctx)
    }

    fn propose_block_scored_inner(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        bs: usize,
        lm_head: DraftLmHead<'_>,
        pool: &Zen5SpinPool,
        rocm_ctx: Option<&RocmDriverContext>,
    ) -> Result<Vec<(u32, f32)>, String> {
        let n_draft = bs - 1;
        let h = self.cfg.hidden_size;
        let h_blks = h / 64;
        let inter = self.cfg.intermediate_size;
        let i_blks = inter / 64;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let kv_dim = self.kv.kv_dim;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let top_k = self.cfg.selector_top_k;

        let ctx_len = self.kv.cached_len();
        let mut norm_tmp = [0.0f32; 128];

        // 2. Five decoder layers with GroupedDynamicCausalConv + causal intra-block GQA over [ctx_kv, blk_kv[0..=bi]]
        for (l_idx, layer) in self.layers.iter().enumerate() {
            for i in 0..bs {
                rmsnorm_std_zen5(
                    &self.scr_hidden[i * h..(i + 1) * h],
                    &layer.input_layernorm,
                    eps,
                    &mut self.scr_normed[i * h..(i + 1) * h],
                );
                quantize_activations_even_odd_w4a8(
                    &self.scr_normed[i * h..(i + 1) * h],
                    &mut self.scr_qx_h[i * h_blks..(i + 1) * h_blks],
                );
            }
            q4_0_batched_gemm(
                &layer.attn_conv.kernel_projection,
                &self.scr_qx_h[..bs * h_blks],
                bs,
                &mut self.scr_delta,
                pool,
            );
            layer.attn_conv.apply_side(
                0,
                &self.scr_normed,
                &self.scr_delta,
                bs,
                h,
                &mut self.scr_pre,
            );
            for i in 0..bs {
                quantize_activations_even_odd_w4a8(
                    &self.scr_pre[i * h..(i + 1) * h],
                    &mut self.scr_qx_h[i * h_blks..(i + 1) * h_blks],
                );
            }

            // Batched Q+K+V in 1 stage + 3 async launches + 1 sync when attached to Radeon 880M
            let mut qkv_gpu_done = false;
            if let (Some(ctx), Some(rc)) = (rocm_ctx, self.rocm_cache.as_mut()) {
                let lv = &rc.layer_views[l_idx];
                let q_off = 0usize;
                let k_off = align_up_256(bs * h * 4);
                let v_off = k_off + align_up_256(bs * kv_dim * 4);
                if ctx.stage_wmma_activations(&mut rc.arena, &self.scr_pre[..bs * h], bs, h).is_ok()
                    && unsafe {
                        ctx.launch_q4_dense_wmma_prefill_async(
                            lv.q_proj.dev_ptr, &rc.arena, q_off,
                            layer.q_proj.rows as u32, layer.q_proj.cols as u32,
                            layer.q_proj.panel_bytes as u32, layer.q_proj.scales_bytes as u32,
                            bs as u32,
                        )
                    }.is_ok()
                    && unsafe {
                        ctx.launch_q4_dense_wmma_prefill_async(
                            lv.k_proj.dev_ptr, &rc.arena, k_off,
                            layer.k_proj.rows as u32, layer.k_proj.cols as u32,
                            layer.k_proj.panel_bytes as u32, layer.k_proj.scales_bytes as u32,
                            bs as u32,
                        )
                    }.is_ok()
                    && unsafe {
                        ctx.launch_q4_dense_wmma_prefill_async(
                            lv.v_proj.dev_ptr, &rc.arena, v_off,
                            layer.v_proj.rows as u32, layer.v_proj.cols as u32,
                            layer.v_proj.panel_bytes as u32, layer.v_proj.scales_bytes as u32,
                            bs as u32,
                        )
                    }.is_ok()
                    && ctx.synchronize().is_ok()
                    && rc.arena.read_y_slot(q_off, &mut self.scr_q[..bs * h]).is_ok()
                    && rc.arena.read_y_slot(k_off, &mut self.scr_k[..bs * kv_dim]).is_ok()
                    && rc.arena.read_y_slot(v_off, &mut self.scr_v[..bs * kv_dim]).is_ok()
                {
                    qkv_gpu_done = true;
                }
            }
            if !qkv_gpu_done {
                q4_0_batched_gemm(
                    &layer.q_proj,
                    &self.scr_qx_h[..bs * h_blks],
                    bs,
                    &mut self.scr_q,
                    pool,
                );
                q4_0_batched_gemm(
                    &layer.k_proj,
                    &self.scr_qx_h[..bs * h_blks],
                    bs,
                    &mut self.scr_k,
                    pool,
                );
                q4_0_batched_gemm(
                    &layer.v_proj,
                    &self.scr_qx_h[..bs * h_blks],
                    bs,
                    &mut self.scr_v,
                    pool,
                );
            }

            for i in 0..bs {
                let pos = anchor_pos + i;
                let qt = &mut self.scr_q[i * h..(i + 1) * h];
                for qh in 0..n_q {
                    let hs = &mut qt[qh * hd..(qh + 1) * hd];
                    rmsnorm_std_zen5(hs, &layer.q_norm, eps, &mut norm_tmp);
                    hs.copy_from_slice(&norm_tmp);
                    apply_neox_rope_128(hs, pos, &self.inv_freq);
                }
                let kt = &mut self.scr_k[i * kv_dim..(i + 1) * kv_dim];
                for kh in 0..n_kv {
                    let hs = &mut kt[kh * hd..(kh + 1) * hd];
                    rmsnorm_std_zen5(hs, &layer.k_norm, eps, &mut norm_tmp);
                    hs.copy_from_slice(&norm_tmp);
                    apply_neox_rope_128(hs, pos, &self.inv_freq);
                }
            }

            // Causal intra-block GQA 8:1 attention: zero-alloc KV-shared (kvh, bi_pair) loop
            dflash2_gqa_kv_shared_causal(
                &self.scr_q[..bs * h],
                &self.scr_k[..bs * kv_dim],
                &self.scr_v[..bs * kv_dim],
                self.kv.k_slice(l_idx),
                self.kv.v_slice(l_idx),
                ctx_len,
                bs,
                n_q,
                n_kv,
                hd,
                scale,
                &mut self.scr_attn_out[..bs * h],
                pool,
            );

            for i in 0..bs {
                quantize_activations_even_odd_w4a8(
                    &self.scr_attn_out[i * h..(i + 1) * h],
                    &mut self.scr_qx_h[i * h_blks..(i + 1) * h_blks],
                );
            }
            let o_rocm = match (rocm_ctx, self.rocm_cache.as_mut()) {
                (Some(c), Some(rc)) => Some((c, &mut rc.arena, &rc.layer_views[l_idx].o_proj)),
                _ => None,
            };
            q4_gemm_rocm_or_cpu(
                o_rocm,
                &layer.o_proj,
                &self.scr_attn_out[..bs * h],
                &self.scr_qx_h[..bs * h_blks],
                bs,
                &mut self.scr_sub,
                pool,
            );
            layer.attn_conv.apply_side(
                1,
                &self.scr_sub,
                &self.scr_delta,
                bs,
                h,
                &mut self.scr_conv_out,
            );
            for i in 0..(bs * h) {
                self.scr_hidden[i] += self.scr_conv_out[i];
            }

            // MLP norm + pre-conv
            for i in 0..bs {
                rmsnorm_std_zen5(
                    &self.scr_hidden[i * h..(i + 1) * h],
                    &layer.post_attention_layernorm,
                    eps,
                    &mut self.scr_normed[i * h..(i + 1) * h],
                );
                quantize_activations_even_odd_w4a8(
                    &self.scr_normed[i * h..(i + 1) * h],
                    &mut self.scr_qx_h[i * h_blks..(i + 1) * h_blks],
                );
            }
            q4_0_batched_gemm(
                &layer.mlp_conv.kernel_projection,
                &self.scr_qx_h[..bs * h_blks],
                bs,
                &mut self.scr_delta,
                pool,
            );
            layer.mlp_conv.apply_side(
                0,
                &self.scr_normed,
                &self.scr_delta,
                bs,
                h,
                &mut self.scr_pre,
            );
            for i in 0..bs {
                quantize_activations_even_odd_w4a8(
                    &self.scr_pre[i * h..(i + 1) * h],
                    &mut self.scr_qx_h[i * h_blks..(i + 1) * h_blks],
                );
            }
            let gu_rocm = match (rocm_ctx, self.rocm_cache.as_mut()) {
                (Some(c), Some(rc)) => Some((c, &mut rc.arena, &rc.layer_views[l_idx].gate_up_proj)),
                _ => None,
            };
            q4_gemm_rocm_or_cpu(
                gu_rocm,
                &layer.gate_up_proj,
                &self.scr_pre[..bs * h],
                &self.scr_qx_h[..bs * h_blks],
                bs,
                &mut self.scr_gu,
                pool,
            );
            for i in 0..bs {
                let gu_sl = &self.scr_gu[i * 2 * inter..(i + 1) * 2 * inter];
                let act_sl = &mut self.scr_act[i * inter..(i + 1) * inter];
                swiglu_zen5(&gu_sl[..inter], &gu_sl[inter..2 * inter], act_sl);
                quantize_activations_even_odd_w4a8(
                    act_sl,
                    &mut self.scr_qx_i[i * i_blks..(i + 1) * i_blks],
                );
            }
            let dn_rocm = match (rocm_ctx, self.rocm_cache.as_mut()) {
                (Some(c), Some(rc)) => Some((c, &mut rc.arena, &rc.layer_views[l_idx].down_proj)),
                _ => None,
            };
            q4_gemm_rocm_or_cpu(
                dn_rocm,
                &layer.down_proj,
                &self.scr_act[..bs * inter],
                &self.scr_qx_i[..bs * i_blks],
                bs,
                &mut self.scr_sub,
                pool,
            );
            layer.mlp_conv.apply_side(
                1,
                &self.scr_sub,
                &self.scr_delta,
                bs,
                h,
                &mut self.scr_conv_out,
            );
            for i in 0..(bs * h) {
                self.scr_hidden[i] += self.scr_conv_out[i];
            }
        }

        // 3. Final RMSNorm on the 7 masked draft positions (indices 1..bs)
        let mult = self.cfg.output_multiplier;
        for p in 0..n_draft {
            let src = &self.scr_hidden[(p + 1) * h..(p + 2) * h];
            let dst = &mut self.scr_normed[p * h..(p + 1) * h];
            rmsnorm_std_zen5(src, &self.final_norm, eps, dst);
            if mult != 1.0 {
                for v in dst.iter_mut() {
                    *v *= mult;
                }
            }
            quantize_activations_even_odd_w4a8(dst, &mut self.scr_qx_h[p * h_blks..(p + 1) * h_blks]);
        }

        // 4. Fused target lm_head Top-K (`CompactQ4` or GGUF `Q8_0`, zero full-logit DRAM write)
        let nt = pool.num_threads().max(1);
        let worker_need = nt * n_draft * top_k;
        if self.scr_lm_worker.len() < worker_need {
            self.scr_lm_worker
                .resize(worker_need, (usize::MAX, f32::NEG_INFINITY));
        }
        match lm_head {
            DraftLmHead::Q4(lm_head_q4) => {
                q4_0_lm_head_topk_par(
                    lm_head_q4,
                    0,
                    &self.scr_qx_h[..n_draft * h_blks],
                    n_draft,
                    top_k,
                    None,
                    pool,
                    &mut self.scr_lm_worker[..worker_need],
                    &mut self.scr_lm_merged[..n_draft * top_k],
                    &mut self.scr_lm_counts[..n_draft],
                );
            }
            DraftLmHead::GgufQ8_0 { raw, rows, cols } => {
                let q8_nblk = h / GGML_QK8_0;
                let mut qx_q8 = vec![QuantActBlockQ8_32::default(); n_draft * q8_nblk];
                quantize_activations_q8_32_par(
                    &self.scr_normed[..n_draft * h],
                    n_draft,
                    h,
                    &mut qx_q8,
                    pool,
                );
                ggml_q8_0_lm_head_topk_par(
                    raw,
                    rows,
                    cols,
                    0,
                    &qx_q8,
                    n_draft,
                    top_k,
                    None,
                    pool,
                    &mut self.scr_lm_worker[..worker_need],
                    &mut self.scr_lm_merged[..n_draft * top_k],
                    &mut self.scr_lm_counts[..n_draft],
                );
            }
        }

        // 5. CandidateSelector hidden_projection + greedy sequential path selection (`pair_scale = 0.5`)
        q4_0_batched_gemm(
            &self.hidden_projection,
            &self.scr_qx_h[..n_draft * h_blks],
            n_draft,
            &mut self.scr_h_gate,
            pool,
        );
        let pred_cb = self
            .st
            .tensor_bytes(&self.pred_cb_key)
            .ok_or("缺少 predecessor_codebook")?;
        let succ_cb = self
            .st
            .tensor_bytes(&self.succ_cb_key)
            .ok_or("缺少 successor_codebook")?;

        Ok(greedy_select_path_with_confidence(
            anchor_tok,
            n_draft,
            top_k,
            self.cfg.selector_rank,
            &self.scr_lm_merged,
            &self.scr_lm_counts,
            &self.scr_h_gate,
            pred_cb,
            succ_cb,
            DFLASH2_PAIR_SCALE,
        ))
    }
}

#[inline]
fn align_up_256(v: usize) -> usize {
    (v + 255) & !255
}

#[inline]
fn apply_neox_rope_128(head: &mut [f32], pos: usize, inv_freq: &[f32; 64]) {
    let pf = pos as f32;
    for i in 0..64 {
        let ang = pf * inv_freq[i];
        let (s, c) = ang.sin_cos();
        let x0 = head[i];
        let x1 = head[i + 64];
        head[i] = x0.mul_add(c, -x1 * s);
        head[i + 64] = x0.mul_add(s, x1 * c);
    }
}

#[inline]
fn dot_bf16_gated(pred_row: &[u8], h_gate: &[f32], succ_row: &[u8], rank: usize) -> f32 {
    let mut sum = 0.0f32;
    for r in 0..rank {
        let a = bf16_to_f32(u16::from_le_bytes([pred_row[2 * r], pred_row[2 * r + 1]]));
        let b = bf16_to_f32(u16::from_le_bytes([succ_row[2 * r], succ_row[2 * r + 1]]));
        sum = (a * h_gate[r]).mul_add(b, sum);
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn greedy_select_path_with_confidence(
    anchor_tok: u32,
    n_draft: usize,
    top_k: usize,
    rank: usize,
    candidates: &[(usize, f32)],
    counts: &[usize],
    h_gate_all: &[f32],
    pred_cb: &[u8],
    succ_cb: &[u8],
    pair_scale: f32,
) -> Vec<(u32, f32)> {
    let row_bytes = rank * 2;
    let mut out = Vec::with_capacity(n_draft);
    let mut prev_tok = anchor_tok as usize;
    let mut scores = [0.0f32; 64];
    for p in 0..n_draft {
        let cnt = counts[p].min(top_k).min(scores.len());
        if cnt == 0 {
            return Vec::new();
        }
        let hg = &h_gate_all[p * rank..(p + 1) * rank];
        let p_off = prev_tok * row_bytes;
        let pred_ok = p_off + row_bytes <= pred_cb.len();
        let mut best_j = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for j in 0..cnt {
            let (cj, unary) = candidates[p * top_k + j];
            let s_off = cj * row_bytes;
            let pair = if pair_scale != 0.0 && pred_ok && s_off + row_bytes <= succ_cb.len() {
                dot_bf16_gated(
                    &pred_cb[p_off..p_off + row_bytes],
                    hg,
                    &succ_cb[s_off..s_off + row_bytes],
                    rank,
                ) * pair_scale
            } else {
                0.0
            };
            let sc = unary + pair;
            scores[j] = sc;
            if sc > best_s {
                best_s = sc;
                best_j = j;
            }
        }
        let mut denom = 0.0f32;
        for &sc in &scores[..cnt] {
            denom += (sc - best_s).exp();
        }
        let prob = (1.0f32 / denom.max(1e-12)).clamp(0.0, 1.0);
        let chosen = candidates[p * top_k + best_j].0;
        out.push((chosen as u32, prob));
        prev_tok = chosen;
    }
    out
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn greedy_select_path(
    anchor_tok: u32,
    n_draft: usize,
    top_k: usize,
    rank: usize,
    candidates: &[(usize, f32)],
    counts: &[usize],
    h_gate_all: &[f32],
    pred_cb: &[u8],
    succ_cb: &[u8],
    pair_scale: f32,
) -> Vec<u32> {
    greedy_select_path_with_confidence(
        anchor_tok, n_draft, top_k, rank, candidates, counts, h_gate_all, pred_cb, succ_cb,
        pair_scale,
    )
    .into_iter()
    .map(|(t, _)| t)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dflash2_grouped_dynamic_conv_identity_and_causal() {
        let hidden = 64usize;
        let gsz = 16usize;
        let ng = hidden / gsz;
        let pool = Zen5SpinPool::new(2, false);
        let kp_bf16 = vec![0u8; 4 * ng * hidden * 2];
        let mut base = vec![0.0f32; 4 * hidden];
        for c in 0..hidden {
            base[c] = 1.0;
            base[2 * hidden + c] = 1.0;
            base[hidden + c] = 0.5;
        }
        let conv = GroupedDynamicConvWeights {
            base_kernel: base,
            kernel_projection: CompactQ4Matrix::from_bf16_le_bytes_par(
                &kp_bf16,
                4 * ng,
                hidden,
                &pool,
            ),
            group_size: gsz,
            num_groups: ng,
        };
        let x: Vec<f32> = (0..4 * hidden).map(|i| (i as f32) * 0.1 + 1.0).collect();
        let delta = vec![0.0f32; 4 * 4 * ng];
        let mut out = vec![0.0f32; 4 * hidden];
        conv.apply_side(0, &x, &delta, 4, hidden, &mut out);
        for c in 0..hidden {
            assert!((out[c] - x[c]).abs() < 1e-6);
            assert!((out[hidden + c] - (x[hidden + c] + 0.5 * x[c])).abs() < 1e-5);
        }
        conv.apply_side(1, &x, &delta, 4, hidden, &mut out);
        for i in 0..4 * hidden {
            assert!((out[i] - x[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_dflash2_candidate_selector_greedy_preserves_prefix() {
        let rank = 2usize;
        let top_k = 2usize;
        let n_draft = 2usize;
        let vocab = 5usize;
        let mut pred_cb = vec![0u8; vocab * rank * 2];
        let mut succ_cb = vec![0u8; vocab * rank * 2];
        let set_vec = |buf: &mut [u8], tok: usize, v: [f32; 2]| {
            for r in 0..2 {
                let b = f32_to_bf16(v[r]).to_le_bytes();
                buf[tok * 4 + r * 2] = b[0];
                buf[tok * 4 + r * 2 + 1] = b[1];
            }
        };
        // Anchor=0 -> prefers tok 2 on pos 0 (unary 1.0 vs 0.5), even though (1->3) has huge future bonus
        set_vec(&mut pred_cb, 0, [0.0, 0.0]);
        set_vec(&mut pred_cb, 1, [4.0, 0.0]);
        set_vec(&mut pred_cb, 2, [0.0, 0.0]);
        set_vec(&mut succ_cb, 3, [4.0, 0.0]);
        set_vec(&mut succ_cb, 4, [0.0, 0.0]);

        let candidates = vec![(2, 1.0), (1, 0.5), (4, 1.0), (3, 0.5)];
        let counts = vec![2usize, 2usize];
        let h_gate = vec![1.0f32; n_draft * rank];
        let path = greedy_select_path(
            0, n_draft, top_k, rank, &candidates, &counts, &h_gate, &pred_cb, &succ_cb, 0.5,
        );
        // Greedy sequential locks pos 0 = 2 (no backward flip), then picks pos 1 = 4
        assert_eq!(path, vec![2, 4]);
    }

    #[test]
    fn test_dflash2_rolling_kv_sparse_start_pos_no_oob() {
        let mut kv = DFlash2RollingKv::new(2, 256, 2048);
        let n_tok = 512usize;
        let k_buf = vec![0.1f32; n_tok * 256];
        let v_buf = vec![0.2f32; n_tok * 256];
        for l in 0..2 {
            kv.append_layer(l, &k_buf, &v_buf, n_tok);
        }
        // Simulate skipped early prefill spans before sliding window
        kv.finish_append(4096 + n_tok);
        assert_eq!(kv.seq_len, 4608);
        assert_eq!(kv.cached_len(), 512);
        assert_eq!(kv.window_start_pos, 4096);
    }

    #[test]
    fn test_dflash2_rolling_kv_amortized_compaction_exact() {
        let win = 16usize;
        let kv_dim = 4usize;
        let mut kv = DFlash2RollingKv::new(1, kv_dim, win);
        for step in 0..45usize {
            let k = vec![step as f32; kv_dim];
            let v = vec![(step * 2) as f32; kv_dim];
            kv.append_layer(0, &k, &v, 1);
            kv.finish_append(step + 1);
        }
        assert_eq!(kv.cached_len(), win);
        assert_eq!(kv.window_start_pos, 45 - win);
        let snap = kv.snapshot();
        assert_eq!(snap.k_bf16[0].len(), win * kv_dim);
        for i in 0..win {
            let expected = (45 - win + i) as f32;
            assert_eq!(bf16_to_f32(kv.k_slice(0)[i * kv_dim]), expected);
            assert_eq!(bf16_to_f32(snap.k_bf16[0][i * kv_dim]), expected);
        }
        let mut kv2 = DFlash2RollingKv::new(1, kv_dim, win);
        kv2.restore(&snap);
        assert_eq!(kv2.k_slice(0), kv.k_slice(0));
    }

    #[test]
    fn test_dflash2_load_real_checkpoint_if_present() {
        let dir = Path::new(r"D:\projects\TriForge\models\Qwen4-35B-A3B-DFlash2");
        if !dir.join("model.safetensors").is_file() {
            return;
        }
        let pool = Zen5SpinPool::new(4, false);
        let mut df2 = DFlash2Drafter::load_from_dir(dir, &pool).expect("load real DFlash2");
        assert_eq!(df2.cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(df2.cfg.block_size, 8);
        assert_eq!(df2.cfg.mask_token_id, 248077);

        let c_dim = df2.concat_dim();
        let fake_th: Vec<f32> = (0..512 * c_dim)
            .map(|i| ((i as f32) * 0.001).sin() * 0.1)
            .collect();
        df2.ingest_target_hidden(&fake_th, 4096, 512, &pool);
        assert_eq!(df2.seq_len(), 4608);
        assert_eq!(df2.kv.cached_len(), 512);

        let h = df2.cfg.hidden_size;
        let fake_emb: Vec<u8> = (0..(df2.cfg.mask_token_id as usize + 2) * h)
            .flat_map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.005).to_le_bytes())
            .collect();
        let lm_bf16: Vec<u8> = (0..128 * h)
            .flat_map(|i| f32_to_bf16(((i as f32) * 0.013).cos() * 0.05).to_le_bytes())
            .collect();
        let lm_q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&lm_bf16, 128, h, &pool);
        let draft = df2
            .propose_block(10, 4608, &fake_emb, lm_q4.as_view(), &pool)
            .expect("propose_block");
        assert_eq!(draft.len(), 7);
        assert!(draft.iter().all(|&t| (t as usize) < 128));
    }

    #[test]
    fn test_dflash2_adaptive_confidence_truncation_prose_vs_code() {
        // High-confidence code sequence keeps all 7 draft tokens
        let code_scored: Vec<(u32, f32)> = (0..7).map(|i| (i + 1, 0.92)).collect();
        let code_out = truncate_by_cumulative_confidence(&code_scored, 1, 7, 0.28);
        assert_eq!(code_out.len(), 7);

        // High-entropy prose sequence truncates early (keeps 2 tokens; 3rd drops cum_p below 0.28)
        let prose_scored = vec![
            (10, 0.65),
            (11, 0.55), // cum = 0.3575 >= 0.28 -> keep
            (12, 0.50), // cum = 0.1788 < 0.28 -> stop
            (13, 0.50),
            (14, 0.50),
            (15, 0.50),
            (16, 0.50),
        ];
        let prose_out = truncate_by_cumulative_confidence(&prose_scored, 1, 7, 0.28);
        assert_eq!(prose_out, vec![10, 11]);

        // Disabled threshold (<=0.0) keeps full max_k
        assert_eq!(truncate_by_cumulative_confidence(&prose_scored, 1, 5, 0.0).len(), 5);
    }

    #[test]
    fn test_dflash2_rocm_vram_projection_parity() {
        let hsaco = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../kernels/gfx1150_qwen4.hsaco");
        if !hsaco.exists() {
            return;
        }
        let Ok(mut ctx) = RocmDriverContext::try_initialize(0) else {
            return;
        };
        if ctx.load_hsaco_kernels(&hsaco).is_err() || !ctx.is_wmma_prefill_ready() {
            return;
        }
        let pool = Zen5SpinPool::new(4, false);
        let rows = 256usize;
        let cols = 512usize;
        let batch = 8usize;
        let w_bf16: Vec<u8> = (0..rows * cols)
            .flat_map(|i| f32_to_bf16(((i * 17 + 3) % 97) as f32 * 0.004 - 0.19).to_le_bytes())
            .collect();
        let mat = CompactQ4Matrix::from_bf16_le_bytes_par(&w_bf16, rows, cols, &pool);
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 29 + 5) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let nblk = cols / 64;
        let mut qx = vec![QuantActBlock64::default(); batch * nblk];
        for t in 0..batch {
            quantize_activations_even_odd_w4a8(&x[t * cols..(t + 1) * cols], &mut qx[t * nblk..(t + 1) * nblk]);
        }
        let mut y_cpu = vec![0.0f32; batch * rows];
        let mut y_gpu = vec![0.0f32; batch * rows];
        q4_0_batched_gemm(&mat, &qx, batch, &mut y_cpu, &pool);

        let view = ctx.upload_vram_view(&mat.panel_data).expect("upload DFlash2 panel");
        let mut arena = ctx.alloc_prefill_arena(64, cols, 1024 * 1024).expect("alloc DFlash2 arena");
        q4_gemm_rocm_or_cpu(Some((&ctx, &mut arena, &view)), &mat, &x, &qx, batch, &mut y_gpu, &pool);

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in y_cpu.iter().zip(y_gpu.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        eprintln!("DFlash2 Q4 WMMA parity (rows={rows}, cols={cols}, B={batch}): cosine={cos:.6}");
        assert!(cos >= 0.9995, "DFlash2 GPU parity too low: {cos}");
    }

    #[test]
    fn test_dflash2_gqa_kv_shared_matches_scalar_ref() {
        let pool = Zen5SpinPool::new(4, false);
        let n_q = 16usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let gqa = n_q / n_kv;
        let h = n_q * hd;
        let kv_dim = n_kv * hd;
        let ctx_len = 96usize;
        let bs = 8usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let q: Vec<f32> = (0..bs * h).map(|i| (((i * 13 + 7) % 83) as f32 - 41.0) * 0.02).collect();
        let kb: Vec<f32> = (0..bs * kv_dim).map(|i| (((i * 11 + 3) % 79) as f32 - 39.0) * 0.02).collect();
        let vb: Vec<f32> = (0..bs * kv_dim).map(|i| (((i * 7 + 5) % 71) as f32 - 35.0) * 0.02).collect();
        let ck: Vec<u16> = (0..ctx_len * kv_dim).map(|i| f32_to_bf16((((i * 17 + 1) % 67) as f32 - 33.0) * 0.02)).collect();
        let cv: Vec<u16> = (0..ctx_len * kv_dim).map(|i| f32_to_bf16((((i * 19 + 2) % 61) as f32 - 30.0) * 0.02)).collect();

        let mut out_fast = vec![0.0f32; bs * h];
        dflash2_gqa_kv_shared_causal(&q, &kb, &vb, &ck, &cv, ctx_len, bs, n_q, n_kv, hd, scale, &mut out_fast, &pool);

        let mut max_err = 0.0f32;
        for bi in 0..bs {
            let active_kv = ctx_len + bi + 1;
            let mut sc = vec![0.0f32; active_kv];
            for qh in 0..n_q {
                let kvh = qh / gqa;
                let qv = &q[bi * h + qh * hd..bi * h + (qh + 1) * hd];
                for c in 0..ctx_len {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot = qv[d].mul_add(bf16_to_f32(ck[c * kv_dim + kvh * hd + d]), dot);
                    }
                    sc[c] = dot * scale;
                }
                for j in 0..=bi {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot = qv[d].mul_add(kb[j * kv_dim + kvh * hd + d], dot);
                    }
                    sc[ctx_len + j] = dot * scale;
                }
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in &mut sc {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                for v in &mut sc {
                    *v /= sum;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for c in 0..ctx_len {
                        acc = sc[c].mul_add(bf16_to_f32(cv[c * kv_dim + kvh * hd + d]), acc);
                    }
                    for j in 0..=bi {
                        acc = sc[ctx_len + j].mul_add(vb[j * kv_dim + kvh * hd + d], acc);
                    }
                    max_err = max_err.max((acc - out_fast[bi * h + qh * hd + d]).abs());
                }
            }
        }
        assert!(max_err < 1e-4, "DFlash2 KV-shared GQA err={max_err}");
    }

    #[test]
    fn test_dflash2_causal_prefix_bit_exact() {
        let dir = Path::new(r"D:\projects\TriForge\models\Qwen4-35B-A3B-DFlash2");
        if !dir.join("model.safetensors").is_file() {
            return;
        }
        let pool = Zen5SpinPool::new(4, false);
        let mut df2 = DFlash2Drafter::load_from_dir(dir, &pool).expect("load DFlash2");
        let h = df2.cfg.hidden_size;
        let fake_emb: Vec<u8> = (0..(df2.cfg.mask_token_id as usize + 2) * h)
            .flat_map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.005).to_le_bytes())
            .collect();
        let lm_bf16: Vec<u8> = (0..128 * h)
            .flat_map(|i| f32_to_bf16(((i as f32) * 0.013).cos() * 0.05).to_le_bytes())
            .collect();
        let lm_q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&lm_bf16, 128, h, &pool);
        let full = df2
            .propose_block_adaptive(10, 0, &fake_emb, lm_q4.as_view(), &pool, 1, 7, 0.0, None)
            .expect("full block");
        let short = df2
            .propose_block_adaptive(10, 0, &fake_emb, lm_q4.as_view(), &pool, 1, 4, 0.0, None)
            .expect("short block");
        assert_eq!(full.len(), 7);
        assert_eq!(short.len(), 4);
        assert_eq!(&full[..4], &short[..4]);
    }
}
