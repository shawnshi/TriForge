//! 精确对齐 Hugging Face `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` 的 `config.json` 结构（纯标准库 `qwen4-json` 解析）。

use std::path::Path;

use qwen4_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet 线性注意力层（共 30 层）
    GatedDeltaNet,
    /// Qwen Sparse Attention 稀疏全注意力层（每隔 4 层出现 1 次：第 3, 7, ..., 39 层，共 10 层）
    QwenSparseAttention,
}

#[derive(Debug, Clone)]
pub struct MtpConfig {
    pub num_hidden_layers: usize,
    pub rope_theta: f64,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            num_hidden_layers: 1,
            rope_theta: 10_000_000.0,
        }
    }
}

impl MtpConfig {
    pub fn from_json(v: &Value) -> Self {
        let d = Self::default();
        Self {
            num_hidden_layers: v.get_usize("num_hidden_layers", d.num_hidden_layers),
            rope_theta: v.get_f64("rope_theta", d.rope_theta),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub split_ngram_parts: usize,
    pub output_gate_type: String,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<String>,
    pub mtp: MtpConfig,
}

impl Default for Qwen4TextConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            num_hidden_layers: 40,
            hc_count: 4,
            hc_lowrank: 256,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            indexer_n_heads: 4,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_budget: 2048,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            ple_layer_ids: vec![2],
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            split_ngram_parts: 128,
            output_gate_type: "sigmoid".to_string(),
            rms_norm_eps: 1e-6,
            vocab_size: 248_320,
            max_position_embeddings: 1_048_576,
            layer_types: Vec::new(),
            mtp: MtpConfig::default(),
        }
    }
}

impl Qwen4TextConfig {
    pub fn from_json(v: &Value) -> Self {
        let d = Self::default();
        let ple_layer_ids = v
            .get("ple_layer_ids")
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or(d.ple_layer_ids);
        let layer_types = v.get_string_vec("layer_types").unwrap_or_default();
        let mtp = v
            .get("mtp")
            .map(MtpConfig::from_json)
            .unwrap_or_else(MtpConfig::default);

        Self {
            hidden_size: v.get_usize("hidden_size", d.hidden_size),
            num_hidden_layers: v.get_usize("num_hidden_layers", d.num_hidden_layers),
            hc_count: v.get_usize("hc_count", d.hc_count),
            hc_lowrank: v.get_usize("hc_lowrank", d.hc_lowrank),
            num_attention_heads: v.get_usize("num_attention_heads", d.num_attention_heads),
            num_key_value_heads: v.get_usize("num_key_value_heads", d.num_key_value_heads),
            head_dim: v.get_usize("head_dim", d.head_dim),
            partial_rotary_factor: v.get_f32("partial_rotary_factor", d.partial_rotary_factor),
            linear_num_key_heads: v.get_usize("linear_num_key_heads", d.linear_num_key_heads),
            linear_num_value_heads: v.get_usize("linear_num_value_heads", d.linear_num_value_heads),
            linear_key_head_dim: v.get_usize("linear_key_head_dim", d.linear_key_head_dim),
            linear_value_head_dim: v.get_usize("linear_value_head_dim", d.linear_value_head_dim),
            linear_conv_kernel_dim: v.get_usize("linear_conv_kernel_dim", d.linear_conv_kernel_dim),
            indexer_n_heads: v.get_usize("indexer_n_heads", d.indexer_n_heads),
            indexer_head_dim: v.get_usize("indexer_head_dim", d.indexer_head_dim),
            indexer_compress_ratio: v.get_usize("indexer_compress_ratio", d.indexer_compress_ratio),
            indexer_budget: v.get_usize("indexer_budget", d.indexer_budget),
            num_experts: v.get_usize("num_experts", d.num_experts),
            num_experts_per_tok: v.get_usize("num_experts_per_tok", d.num_experts_per_tok),
            moe_intermediate_size: v.get_usize("moe_intermediate_size", d.moe_intermediate_size),
            shared_expert_intermediate_size: v.get_usize(
                "shared_expert_intermediate_size",
                d.shared_expert_intermediate_size,
            ),
            ple_layer_ids,
            ple_embed_dim: v.get_usize("ple_embed_dim", d.ple_embed_dim),
            ple_conv_kernel_size: v.get_usize("ple_conv_kernel_size", d.ple_conv_kernel_size),
            ngram_size: v.get_usize("ngram_size", d.ngram_size),
            heads_per_ngram: v.get_usize("heads_per_ngram", d.heads_per_ngram),
            ngram_vocab_size_base: v.get_usize("ngram_vocab_size_base", d.ngram_vocab_size_base),
            split_ngram_parts: v.get_usize("split_ngram_parts", d.split_ngram_parts),
            output_gate_type: v.get_string("output_gate_type", &d.output_gate_type),
            rms_norm_eps: v.get_f32("rms_norm_eps", d.rms_norm_eps),
            vocab_size: v.get_usize("vocab_size", d.vocab_size),
            max_position_embeddings: v
                .get_usize("max_position_embeddings", d.max_position_embeddings),
            layer_types,
            mtp,
        }
    }

    pub fn layer_kind(&self, layer_idx: usize) -> LayerKind {
        if let Some(tag) = self.layer_types.get(layer_idx) {
            if tag == "full_attention" {
                return LayerKind::QwenSparseAttention;
            }
            return LayerKind::GatedDeltaNet;
        }
        // 默认 10 x (3 x GDN + 1 x QSA) 拓扑
        if (layer_idx + 1) % 4 == 0 {
            LayerKind::QwenSparseAttention
        } else {
            LayerKind::GatedDeltaNet
        }
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor).round() as usize
    }

    pub fn total_ple_heads(&self) -> usize {
        // bigram (order 2) + trigram (order 3) -> 2 * 8 = 16 heads of 128 dim = 2048
        self.heads_per_ngram * (self.ngram_size.saturating_sub(1).max(1))
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4MoeConfig {
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
}

impl Qwen4MoeConfig {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
        let val =
            qwen4_json::parse_str(&raw).map_err(|e| format!("解析 config.json 失败: {e}"))?;
        let model_type = val.get_string("model_type", "qwen4_moe");
        let text_config = if let Some(sub) = val.get("text_config") {
            Qwen4TextConfig::from_json(sub)
        } else {
            Qwen4TextConfig::from_json(&val)
        };
        Ok(Self {
            model_type,
            text_config,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "xhigh" | "max" => Ok(Self::XHigh),
            "high" | "medium" => Ok(Self::High),
            "low" | "minimal" => Ok(Self::Low),
            "off" | "none" | "false" => Ok(Self::Off),
            other => Err(format!(
                "不支持的 reasoning_effort: {other} (可选: xhigh|high|low|off)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub effort: ReasoningEffort,
    pub preserve_thinking: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
}

impl SamplingParams {
    /// Qwen4 官方推荐双模态采样参数矩阵
    pub fn for_effort(effort: ReasoningEffort) -> Self {
        if effort == ReasoningEffort::Off {
            Self {
                effort,
                preserve_thinking: true,
                temperature: 0.7,
                top_p: 0.80,
                top_k: 20,
                presence_penalty: 1.5,
            }
        } else {
            Self {
                effort,
                preserve_thinking: true,
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0,
            }
        }
    }
}
