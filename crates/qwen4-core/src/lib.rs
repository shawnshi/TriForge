pub mod arena;
pub mod config;
pub mod dflash2;
pub mod engram_nvme;
pub mod gguf;
pub mod model;
pub mod npu_router;
pub mod safetensors;
pub mod speculative;
pub mod tokenizer;

pub use arena::{
    AlignedExecutionWorkspace, ExpertWorkingSetTracker, Int4QsaKvCache, PrefixSnapshot,
    RadixPrefixCache, MAX_SPAN_BATCH,
};
pub use dflash2::{DFlash2Config, DFlash2Drafter, DFlash2KvSnapshot};
pub use config::{
    EnginePrecisionConfig, GdnStatePrecision, LayerKind, QsaKvPrecision, Qwen4MoeConfig,
    Qwen4TextConfig, ReasoningEffort, SamplingParams,
};
pub use engram_nvme::AsyncNvmeEngramEngine;
pub use gguf::{
    categorize_gguf_tensor, discover_gguf_shards, discover_mmproj_gguf, GgmlType,
    GgufInspectionReport, GgufMetadata, GgufTensorInfo, GgufValue, MultiShardGguf,
};
pub use model::{
    compute_thinking_budget_limit, summarize_logits_row, DecodeTelemetry, HyperBenchmarkReport,
    LogprobEvalReport, Qwen4BareMetalEngine, SequenceSlotState, ThinkingBudgetGuard,
    TokenLogprobStats,
};
pub use npu_router::{
    NpuRoutingPolicy, RouteDecision, SiliconTarget, TriSiliconRouterConfig, TriSiliconScheduler,
};
pub use safetensors::{
    BnbNf4Metadata, MultiShardSafetensors, ShardCompletenessReport, TensorDtype, TensorEntry,
    VisionMountReport,
};
pub use speculative::{
    is_same_tokenizer_family_for_qwen4, spawn_npu_draft_feeder, spawn_npu_draft_feeder_checked,
    verify_speculative_greedy_or_sampled, CrossSiliconDraftRingBuffer, DraftRingStats,
    NpuDraftStreamGuard, PromptLookupDrafter, CROSS_SILICON_RING_CAPACITY,
};
pub use tokenizer::{
    drain_valid_utf8_prefix, EncodeSegment, Qwen4ChatFormatter, Qwen4ThinkingParser,
    SimpleTiktokenBpe,
};
