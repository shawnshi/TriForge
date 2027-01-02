pub mod gdn;
pub mod ggml_quants;
pub mod nf4;
pub mod q3_dense;
pub mod q8_dense;
pub mod simd_ops;
pub mod spinpool;

pub use gdn::{
    gdn_advance_state_only_f32_layout_zen5, gdn_advance_state_only_layout_zen5,
    gdn_chunkwise_prefill_f32_layout_zen5, gdn_chunkwise_prefill_f32_zen5,
    gdn_chunkwise_prefill_layout_zen5, gdn_chunkwise_prefill_zen5,
    gdn_recurrent_step_batch_f32_layout_with_base_and_alt_zen5,
    gdn_recurrent_step_batch_f32_layout_with_base_zen5, gdn_recurrent_step_batch_f32_layout_zen5,
    gdn_recurrent_step_batch_f32_zen5, gdn_recurrent_step_batch_layout_with_base_and_alt_zen5,
    gdn_recurrent_step_batch_layout_with_base_zen5,
    gdn_recurrent_step_batch_layout_zen5, gdn_recurrent_step_batch_zen5,
    gdn_recurrent_step_f32_layout_zen5, gdn_recurrent_step_f32_zen5,
    gdn_recurrent_step_layout_zen5, gdn_recurrent_step_multi_slot_f32_layout_zen5,
    gdn_recurrent_step_multi_slot_f32_zen5, gdn_recurrent_step_multi_slot_layout_zen5,
    gdn_recurrent_step_multi_slot_zen5, gdn_recurrent_step_zen5,
    gdn_restore_and_replay_layers_bf16_zen5, gdn_restore_and_replay_layers_f32_zen5,
    GdnReplayLayerBf16, GdnReplayLayerF32,
};
pub use ggml_quants::{
    dequant_row_f16_to_f32, dequant_row_iq4_nl_to_bf16, dequant_row_iq4_nl_to_f32,
    dequant_row_q4_k_to_f32, dequant_row_q5_1_to_bf16, dequant_row_q5_1_to_f32,
    dequant_row_q5_k_to_f32, dequant_row_q6_k_to_f32, dequant_row_q8_0_to_bf16,
    dequant_row_q8_0_to_f32, f16_to_f32, f32_to_f16, ggml_f32_batched_gemm,
    ggml_f32_batched_gemm_st, ggml_iq4_nl_batched_gemm, ggml_iq4_nl_batched_gemm_st,
    ggml_iq4_nl_rows_range_st, ggml_q4_k_batched_gemm, ggml_q4_k_batched_gemm_st,
    ggml_q4_k_rows_range_st, ggml_q5_k_batched_gemm, ggml_q5_k_batched_gemm_st,
    ggml_q5_k_rows_range_st, ggml_q6_k_batched_gemm, ggml_q6_k_batched_gemm_st,
    ggml_q6_k_rows_range_st, ggml_q8_0_batched_gemm, ggml_q8_0_batched_gemm_st,
    ggml_q8_0_lm_head_topk_par, ggml_q8_0_lm_head_topk_par_per_slot, ggml_q8_0_rows_range_st,
    quantize_activations_q8_32,
    quantize_activations_q8_32_par, quantize_activations_q8_k256,
    quantize_activations_q8_k256_par, quantize_row_q8_32, quantize_row_q8_k256, QuantActBlockK256,
    QuantActBlockQ8_32, GGML_IQ4_NL_BYTES, GGML_Q4_K_BYTES, GGML_Q5_1_BYTES, GGML_Q5_K_BYTES,
    GGML_Q6_K_BYTES, GGML_Q8_0_BYTES, GGML_QK4_NL, GGML_QK5_1, GGML_QK8_0, GGML_QK_K,
    KVALUES_IQ4NL,
};
pub use nf4::{
    nf4_double_dequant_gemv, nf4_w4a8_batched_gemm, nf4_w4a8_batched_gemm_rows_st,
    nf4_w4a8_batched_gemm_st, nf4_w4a8_gemv_rows_st, quantize_activations_even_odd_w4a8,
    Nf4QuantStateView, QuantActBlock64, K_NF4_CODEBOOK, K_NF4_I8_LUT64,
};
pub use q3_dense::{
    nf3_panel_batched_gemm_view_st, pack_nf4_view_into_q3_panels, CompactQ3MatrixView,
};
pub use q8_dense::{
    bf16_batched_gemm, bf16_batched_gemm_st, bf16_to_f32, f32_to_bf16, fill_q4_panel_pad_row,
    fp8_e4m3_to_f32, nf4_panel_batched_gemm_view_st, pack_f32_row_into_q4_panel,
    pack_nf4_view_into_panels, q4_0_batched_gemm,
    q4_0_batched_gemm_st, q4_0_batched_gemm_view, q4_0_batched_gemm_view_st,
    q4_0_lm_head_topk_par, q4_0_lm_head_topk_par_per_slot, q8_0_batched_gemm,
    q8_0_batched_gemm_st, q8_0_gemv, CompactBf16Matrix, CompactQ4Matrix, CompactQ4MatrixView,
    CompactQ8Matrix, LmHeadPenaltySpec,
};
pub use simd_ops::{
    apply_partial_rope_fast, causal_conv1d_silu_soa_batch_zen5, causal_conv1d_silu_soa_zen5,
    dot4_rows_bf16_zen5, dot4_rows_f32_zen5, dot_bf16_f32_zen5,
    fast_softmax_exp_stats_inplace_zen5, fast_softmax_inplace_zen5,
    grouped_rmsnorm_1p_zen5, hc_collapse_gated_mean_zen5, l2_norm_heads_zen5, rmsnorm_1p_zen5,
    rmsnorm_std_zen5, sigmoid_gate_mul_inplace_zen5, silu_scale_inplace_zen5, swiglu_zen5,
    weighted_accum_bf16_f32_zen5, weighted_accum_f32_zen5,
};
pub use spinpool::Zen5SpinPool;

#[derive(Debug, Clone, Copy)]
pub struct CpuIsaCapabilities {
    pub avx2_fma: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
    pub avx512vbmi: bool,
    pub avx512vnni: bool,
    pub avx512bf16: bool,
}

#[inline(always)]
pub(crate) fn has_avx512_dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx512_fma_dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx512_bw_fma_dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx512_vbmi_dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx512_vbmi_vnni_dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512_vbmi_dq()
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx512_vnni_dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl CpuIsaCapabilities {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2_fma: std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
                avx512f: std::is_x86_feature_detected!("avx512f"),
                avx512bw: std::is_x86_feature_detected!("avx512bw"),
                avx512dq: std::is_x86_feature_detected!("avx512dq"),
                avx512vbmi: std::is_x86_feature_detected!("avx512vbmi"),
                avx512vnni: std::is_x86_feature_detected!("avx512vnni"),
                avx512bf16: std::is_x86_feature_detected!("avx512bf16"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                avx2_fma: false,
                avx512f: false,
                avx512bw: false,
                avx512dq: false,
                avx512vbmi: false,
                avx512vnni: false,
                avx512bf16: false,
            }
        }
    }
}
