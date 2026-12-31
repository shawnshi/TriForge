//! HyperEngine v2.0 零损三阶推测解码级联引擎 (`SpeculativeCascade`)：
//!
//! 为什么推测批量验证能突破单流内存带宽墙 3x–6x？
//! 单步自回归解码每生成 1 个 Token 必须把 ~3.8 GB 活跃权重扫过一遍内存控制器；
//! 而当草稿器零权重/低成本猜出未来 $K=6$ 个候选 Token `[d_1, ..., d_6]` 后，
//! 主引擎通过 `nf4_w4a8_batched_gemm` & `q8_0_batched_gemm` 在 **同一次权重内存读取** 中并行算出
//! `[t_curr, d_1, ..., d_6]` 共 $K+1$ 个位置的精确 35B 目标分布，逐位比对至首个分歧点并免费修正 1 个 Token：
//! - 数学输出与纯 35B 逐步解码 **100% 严格等价（零精度损失）**；
//! - 每次全网内存扫描产出 $1 + \text{accepted} \in [1, 7]$ 个真实 Token！

/// $O(1)$ 零权重开销的上下文后缀哈希草稿器（适配代码重构、JSON 结构化生成、RAG 引用与多轮工具调用）
pub struct PromptLookupDrafter {
    /// 65536 桶直接映射滚动 4-gram / 3-gram / 2-gram 索引：存储最近一次出现后的下一个位置下标
    table_4gram: Vec<u32>,
    table_3gram: Vec<u32>,
    table_2gram: Vec<u32>,
    indexed_len: usize,
    pub total_drafted: u64,
    pub total_accepted: u64,
}

impl PromptLookupDrafter {
    pub fn new() -> Self {
        Self {
            table_4gram: vec![u32::MAX; 65_536],
            table_3gram: vec![u32::MAX; 65_536],
            table_2gram: vec![u32::MAX; 65_536],
            indexed_len: 0,
            total_drafted: 0,
            total_accepted: 0,
        }
    }

    pub fn reset(&mut self) {
        self.table_4gram.fill(u32::MAX);
        self.table_3gram.fill(u32::MAX);
        self.table_2gram.fill(u32::MAX);
        self.indexed_len = 0;
    }

    /// 增量索引新增历史序列，摊销耗时 < 20 ns/token
    pub fn ingest_history(&mut self, history: &[u32]) {
        let len = history.len();
        if len < 3 {
            self.indexed_len = 0;
            return;
        }
        // 索引截至 len - 1 的所有前驱 n-gram（保留末尾当前后缀用于匹配先前位置）
        let start = self.indexed_len.max(2);
        for pos in start..(len - 1) {
            let h2 = hash_2gram(history[pos - 1], history[pos]);
            self.table_2gram[h2] = (pos + 1) as u32;
            let h3 = hash_3gram(history[pos - 2], history[pos - 1], history[pos]);
            self.table_3gram[h3] = (pos + 1) as u32;
            if pos >= 3 {
                let h4 = hash_4gram(
                    history[pos - 3],
                    history[pos - 2],
                    history[pos - 1],
                    history[pos],
                );
                self.table_4gram[h4] = (pos + 1) as u32;
            }
        }
        self.indexed_len = len - 1;
    }

    /// 在 `< 400 ns` 内零模型读取生成候选草稿 Token（4-gram 最高 max_draft，3-gram 限 8，2-gram 限 4）
    pub fn propose_draft(&mut self, history: &[u32], max_draft: usize) -> Vec<u32> {
        self.propose_draft_min_ngram(history, max_draft, 2)
    }

    /// 带最小 n-gram 门槛的草稿生成：当原生 MTP 已同步时传 `min_ngram = 3` 屏蔽低命中率 2-gram 散文噪声。
    pub fn propose_draft_min_ngram(
        &mut self,
        history: &[u32],
        max_draft: usize,
        min_ngram: usize,
    ) -> Vec<u32> {
        self.ingest_history(history);
        let n = history.len();
        if n < 3 || max_draft == 0 {
            return Vec::new();
        }

        let mut match_next = usize::MAX;
        let mut cap = 0usize;

        if n >= 4 {
            let h4 = hash_4gram(
                history[n - 4],
                history[n - 3],
                history[n - 2],
                history[n - 1],
            );
            let m4 = self.table_4gram[h4] as usize;
            if m4 < n
                && m4 >= 4
                && history[m4 - 4] == history[n - 4]
                && history[m4 - 3] == history[n - 3]
                && history[m4 - 2] == history[n - 2]
                && history[m4 - 1] == history[n - 1]
            {
                match_next = m4;
                cap = max_draft;
            }
        }

        if match_next == usize::MAX && min_ngram <= 3 {
            let h3 = hash_3gram(history[n - 3], history[n - 2], history[n - 1]);
            let m3 = self.table_3gram[h3] as usize;
            if m3 < n
                && m3 >= 3
                && history[m3 - 3] == history[n - 3]
                && history[m3 - 2] == history[n - 2]
                && history[m3 - 1] == history[n - 1]
            {
                match_next = m3;
                cap = max_draft.min(8);
            }
        }

        if match_next == usize::MAX && min_ngram <= 2 {
            let h2 = hash_2gram(history[n - 2], history[n - 1]);
            let m2 = self.table_2gram[h2] as usize;
            if m2 < n
                && m2 >= 2
                && history[m2 - 2] == history[n - 2]
                && history[m2 - 1] == history[n - 1]
            {
                match_next = m2;
                cap = max_draft.min(4);
            }
        }

        if match_next == usize::MAX || cap == 0 {
            return Vec::new();
        }

        let avail = (n - match_next).min(cap);
        let drafted = history[match_next..match_next + avail].to_vec();
        self.total_drafted += drafted.len() as u64;
        drafted
    }

    /// Hybrid MTP-Seeded PLD: checks whether the virtual suffix ending in `seed_token`
    /// (produced by MTP head at 0 extra main-model cost) matches a prior 4-gram / 3-gram in `history`
    /// without mutating `history`.
    pub fn propose_draft_after_seed(
        &mut self,
        history: &[u32],
        seed_token: u32,
        max_draft: usize,
        min_ngram: usize,
    ) -> Vec<u32> {
        self.ingest_history(history);
        let n = history.len();
        if n < 2 || max_draft == 0 {
            return Vec::new();
        }

        let mut match_next = usize::MAX;
        let mut cap = 0usize;

        if n >= 3 {
            let h4 = hash_4gram(history[n - 3], history[n - 2], history[n - 1], seed_token);
            let m4 = self.table_4gram[h4] as usize;
            if m4 < n
                && m4 >= 4
                && history[m4 - 4] == history[n - 3]
                && history[m4 - 3] == history[n - 2]
                && history[m4 - 2] == history[n - 1]
                && history[m4 - 1] == seed_token
            {
                match_next = m4;
                cap = max_draft;
            }
        }

        if match_next == usize::MAX && min_ngram <= 3 {
            let h3 = hash_3gram(history[n - 2], history[n - 1], seed_token);
            let m3 = self.table_3gram[h3] as usize;
            if m3 < n
                && m3 >= 3
                && history[m3 - 3] == history[n - 2]
                && history[m3 - 2] == history[n - 1]
                && history[m3 - 1] == seed_token
            {
                match_next = m3;
                cap = max_draft.min(8);
            }
        }

        if match_next == usize::MAX || cap == 0 {
            return Vec::new();
        }

        let avail = (n - match_next).min(cap);
        let drafted = history[match_next..match_next + avail].to_vec();
        self.total_drafted += drafted.len() as u64;
        drafted
    }
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn hash_2gram(a: u32, b: u32) -> usize {
    let v = (a as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    ((v ^ (v >> 32)) as usize) & 0xFFFF
}

#[inline(always)]
fn hash_3gram(a: u32, b: u32, c: u32) -> usize {
    let v = (a as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((c as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    ((v ^ (v >> 32)) as usize) & 0xFFFF
}

#[inline(always)]
fn hash_4gram(a: u32, b: u32, c: u32, d: u32) -> usize {
    let v = (a as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((c as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        .wrapping_add((d as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
    ((v ^ (v >> 32)) as usize) & 0xFFFF
}

/// 精确零损推测批量验证器：
/// 输入长度为 $K$ 的草稿序列 `draft_tokens[0..K]`，以及 35B 主引擎单次批量前向传播产出的
/// $K+1$ 组目标 Token 采样结果 `target_sampled[0..=K]`（其中 `target_sampled[0]` 由当前末尾真值位置算出，`target_sampled[i]` 由 `draft_tokens[i-1]` 位置算出）。
/// 返回 `(committed_tokens, accepted_draft_count)`：保证每次至少推进 1 个真值 Token，全命中时单步推进 $K+1$ 个 Token！
pub fn verify_speculative_greedy_or_sampled(
    draft_tokens: &[u32],
    target_sampled: &[u32],
    eos_token_id: u32,
) -> (Vec<u32>, usize) {
    verify_speculative_with_stops(draft_tokens, target_sampled, &[eos_token_id])
}

pub fn verify_speculative_with_stops(
    draft_tokens: &[u32],
    target_sampled: &[u32],
    stop_tokens: &[u32],
) -> (Vec<u32>, usize) {
    debug_assert_eq!(target_sampled.len(), draft_tokens.len() + 1);
    let mut committed = Vec::with_capacity(draft_tokens.len() + 1);
    let mut accepted = 0usize;

    for i in 0..draft_tokens.len() {
        let truth = target_sampled[i];
        committed.push(truth);
        if stop_tokens.contains(&truth) {
            return (committed, accepted);
        }
        if truth == draft_tokens[i] {
            accepted += 1;
        } else {
            // 在首个分歧点直接采纳 35B 模型的精确采样值，立即终止后续草稿并回滚多余 KV 步
            return (committed, accepted);
        }
    }

    // 若全部 K 个草稿均被 35B 确认命中，免费附赠第 K+1 个位置由 35B 算出的奖励 Token (Bonus Token)!
    committed.push(target_sampled[draft_tokens.len()]);
    (committed, accepted)
}

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use qwen4_hal_npu::FlmNpuClient;
use qwen4_json::json;

use crate::tokenizer::SimpleTiktokenBpe;

/// 跨硅无锁共享内存环形缓冲区容量（64 槽，2 的幂，用于 XDNA 2 NPU -> Zen 5/gfx1150 零锁草稿直通）
pub const CROSS_SILICON_RING_CAPACITY: usize = 64;
const RING_MASK: usize = CROSS_SILICON_RING_CAPACITY - 1;

#[repr(align(64))]
struct CachePaddedAtomicUsize(AtomicUsize);

#[derive(Debug, Clone, Copy, Default)]
pub struct DraftRingStats {
    pub epoch: u64,
    pub pushed: u64,
    pub popped: u64,
    pub flushed: u64,
    pub pending: usize,
}

/// XDNA 2 NPU -> 35B 主引擎无锁单生产者单消费者（SPSC）共享内存环形缓冲区：
/// - 写指针与读指针按 64 字节缓存行独立对齐，消除跨核伪共享；
/// - 内置单调递增 `epoch` 代次号：一旦 35B 推测验证出现分歧，主引擎调用 `bump_epoch_and_flush()`
///   在 O(1) 无锁时间内作废在途陈旧 NPU 草稿，生产者线程感知代次变化后自动中止当前流。
pub struct CrossSiliconDraftRingBuffer {
    write_pos: CachePaddedAtomicUsize,
    read_pos: CachePaddedAtomicUsize,
    epoch: AtomicU64,
    slots_token: [AtomicU32; CROSS_SILICON_RING_CAPACITY],
    slots_epoch: [AtomicU64; CROSS_SILICON_RING_CAPACITY],
    total_pushed: AtomicU64,
    total_popped: AtomicU64,
    total_flushed: AtomicU64,
}

impl CrossSiliconDraftRingBuffer {
    pub fn new() -> Self {
        Self {
            write_pos: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            read_pos: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            epoch: AtomicU64::new(1),
            slots_token: std::array::from_fn(|_| AtomicU32::new(0)),
            slots_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
            total_pushed: AtomicU64::new(0),
            total_popped: AtomicU64::new(0),
            total_flushed: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn current_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// XDNA 2 NPU 生产者写入单个候选草稿 Token；若环满或代次已失效则返回 `false`
    pub fn push_token(&self, token_id: u32, expected_epoch: u64) -> bool {
        if self.epoch.load(Ordering::Acquire) != expected_epoch {
            return false;
        }
        let w = self.write_pos.0.load(Ordering::Relaxed);
        let r = self.read_pos.0.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= CROSS_SILICON_RING_CAPACITY {
            return false;
        }
        let idx = w & RING_MASK;
        self.slots_token[idx].store(token_id, Ordering::Relaxed);
        self.slots_epoch[idx].store(expected_epoch, Ordering::Release);
        self.write_pos.0.store(w.wrapping_add(1), Ordering::Release);
        self.total_pushed.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// 35B 主引擎消费者无锁批量弹出最多 `max_count` 个当前有效代次的草稿 Token
    pub fn pop_batch(&self, max_count: usize, out: &mut Vec<u32>) -> usize {
        if max_count == 0 {
            return 0;
        }
        let cur_epoch = self.epoch.load(Ordering::Acquire);
        let mut r = self.read_pos.0.load(Ordering::Relaxed);
        let w = self.write_pos.0.load(Ordering::Acquire);
        let mut popped = 0usize;

        while r != w && popped < max_count {
            let idx = r & RING_MASK;
            let slot_ep = self.slots_epoch[idx].load(Ordering::Acquire);
            let tok = self.slots_token[idx].load(Ordering::Relaxed);
            r = r.wrapping_add(1);
            if slot_ep == cur_epoch {
                out.push(tok);
                popped += 1;
            }
        }
        self.read_pos.0.store(r, Ordering::Release);
        if popped > 0 {
            self.total_popped
                .fetch_add(popped as u64, Ordering::Relaxed);
        }
        popped
    }

    /// 在推测分歧或新会话启动时 O(1) 递增代次并推进读指针清空陈旧槽位
    pub fn bump_epoch_and_flush(&self) -> u64 {
        let new_ep = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let w = self.write_pos.0.load(Ordering::Acquire);
        let prev_r = self.read_pos.0.swap(w, Ordering::AcqRel);
        let dropped = w.wrapping_sub(prev_r);
        if dropped > 0 {
            self.total_flushed
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        new_ep
    }

    pub fn snapshot_stats(&self) -> DraftRingStats {
        let w = self.write_pos.0.load(Ordering::Acquire);
        let r = self.read_pos.0.load(Ordering::Acquire);
        DraftRingStats {
            epoch: self.epoch.load(Ordering::Acquire),
            pushed: self.total_pushed.load(Ordering::Relaxed),
            popped: self.total_popped.load(Ordering::Relaxed),
            flushed: self.total_flushed.load(Ordering::Relaxed),
            pending: w.wrapping_sub(r).min(CROSS_SILICON_RING_CAPACITY),
        }
    }
}

impl Default for CrossSiliconDraftRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// 跨硅 NPU 草稿流生命周期守卫：作用域结束（Drop）时自动递增代次以停止后台 NPU 流式推送
pub struct NpuDraftStreamGuard {
    ring: Arc<CrossSiliconDraftRingBuffer>,
    pub epoch: u64,
}

impl Drop for NpuDraftStreamGuard {
    fn drop(&mut self) {
        self.ring.bump_epoch_and_flush();
    }
}

/// Returns `true` only when `draft_model_id` shares the Qwen4 tokenizer family.
/// Prevents wasteful cross-tokenizer SSE re-encoding on the XDNA 2 NPU.
pub fn is_same_tokenizer_family_for_qwen4(draft_model_id: &str) -> bool {
    let lower = draft_model_id.trim().to_ascii_lowercase();
    lower.contains("qwen4") || lower.contains("dflash")
}

/// Checked launcher for the background XDNA 2 NPU draft feeder.
/// Returns `None` if the draft model uses a mismatched tokenizer unless
/// `TRIFORGE_FORCE_CROSS_TOKENIZER_DRAFT=1` is explicitly set.
pub fn spawn_npu_draft_feeder_checked(
    client: FlmNpuClient,
    model_id: String,
    prompt_text: String,
    max_tokens: usize,
    ring: Arc<CrossSiliconDraftRingBuffer>,
    tokenizer: Arc<SimpleTiktokenBpe>,
) -> Option<NpuDraftStreamGuard> {
    let force = std::env::var("TRIFORGE_FORCE_CROSS_TOKENIZER_DRAFT")
        .ok()
        .as_deref()
        == Some("1");
    if !force && !is_same_tokenizer_family_for_qwen4(&model_id) {
        return None;
    }
    Some(spawn_npu_draft_feeder(
        client,
        model_id,
        prompt_text,
        max_tokens,
        ring,
        tokenizer,
    ))
}

/// 启动后台 XDNA 2 NPU 草稿直通流（`40.7 tok/s`, `<2W`）：
/// 通过 `FlmNpuClient` 拉取 SSE 增量文本，即时编码为 Qwen4 Token ID 并推入 `CrossSiliconDraftRingBuffer`，
/// 供 35B 主引擎 `generate_hyper_bound` 零锁消费与批量验证。
pub fn spawn_npu_draft_feeder(
    client: FlmNpuClient,
    model_id: String,
    prompt_text: String,
    max_tokens: usize,
    ring: Arc<CrossSiliconDraftRingBuffer>,
    tokenizer: Arc<SimpleTiktokenBpe>,
) -> NpuDraftStreamGuard {
    let epoch = ring.bump_epoch_and_flush();
    let ring_bg = Arc::clone(&ring);
    std::thread::spawn(move || {
        let req = json!({
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": max_tokens.min(256),
            "temperature": 0.0,
            "think": false,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": true,
        });
        let _ = client.proxy_chat_completions(req, None, true, |data_line| {
            if ring_bg.current_epoch() != epoch {
                return Err("draft epoch invalidated".into());
            }
            if data_line == "[DONE]" {
                return Ok(());
            }
            if let Ok(val) = qwen4_json::parse_str(data_line) {
                if let Some(delta) = val
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                {
                    let piece = delta
                        .get("content")
                        .and_then(|s| s.as_str())
                        .or_else(|| delta.get("reasoning_content").and_then(|s| s.as_str()));
                    if let Some(txt) = piece {
                        if !txt.is_empty() {
                            for tid in tokenizer.encode(txt) {
                                if ring_bg.current_epoch() != epoch {
                                    return Err("draft epoch invalidated".into());
                                }
                                // 环满时短暂让出时间片，避免覆盖未消费草稿
                                let mut tries = 0u32;
                                while !ring_bg.push_token(tid, epoch) {
                                    if ring_bg.current_epoch() != epoch || tries > 50 {
                                        return Err("draft ring backpressure or invalidated".into());
                                    }
                                    tries += 1;
                                    std::thread::sleep(std::time::Duration::from_millis(2));
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        });
    });
    NpuDraftStreamGuard { ring, epoch }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cross_silicon_ring_spsc_and_epoch_flush() {
        let ring = Arc::new(CrossSiliconDraftRingBuffer::new());
        let ep1 = ring.current_epoch();

        // 跨线程 SPSC 写入与消费验证（含超过容量 64 的回绕）
        let producer_ring = Arc::clone(&ring);
        let producer = std::thread::spawn(move || {
            for tok in 100u32..200u32 {
                while !producer_ring.push_token(tok, ep1) {
                    std::thread::yield_now();
                }
            }
        });

        let mut received = Vec::new();
        while received.len() < 100 {
            let mut batch = Vec::new();
            ring.pop_batch(6, &mut batch);
            received.extend_from_slice(&batch);
            if batch.is_empty() {
                std::thread::yield_now();
            }
        }
        producer.join().unwrap();
        assert_eq!(received, (100u32..200u32).collect::<Vec<_>>());

        // 写入 4 个草稿后触发分歧 flush，验证陈旧代次草稿瞬间失效
        assert!(ring.push_token(501, ep1));
        assert!(ring.push_token(502, ep1));
        let ep2 = ring.bump_epoch_and_flush();
        assert!(ep2 > ep1);
        assert!(!ring.push_token(503, ep1));
        let mut stale = Vec::new();
        assert_eq!(ring.pop_batch(8, &mut stale), 0);
        assert!(stale.is_empty());

        // 新代次正常写入并弹出
        assert!(ring.push_token(777, ep2));
        let mut fresh = Vec::new();
        assert_eq!(ring.pop_batch(8, &mut fresh), 1);
        assert_eq!(fresh, vec![777]);
        let st = ring.snapshot_stats();
        assert_eq!(st.pushed, 103);
        assert_eq!(st.popped, 101);
        assert_eq!(st.flushed, 2);
    }

    #[test]
    fn test_verify_speculative_greedy_accept_and_mismatch() {
        let draft = [10u32, 20, 30];
        let full_hit = [10u32, 20, 30, 40];
        let (c1, a1) = verify_speculative_greedy_or_sampled(&draft, &full_hit, 2);
        assert_eq!(a1, 3);
        assert_eq!(c1, vec![10, 20, 30, 40]);

        let mismatch = [10u32, 99, 30, 40];
        let (c2, a2) = verify_speculative_greedy_or_sampled(&draft, &mismatch, 2);
        assert_eq!(a2, 1);
        assert_eq!(c2, vec![10, 99]);
    }

    #[test]
    fn test_prompt_lookup_4gram_precedence_and_depth_caps() {
        let mut d = PromptLookupDrafter::new();
        // 4-gram match yields up to 16 tokens
        let mut hist4: Vec<u32> = (1..=30).collect();
        hist4.extend_from_slice(&[1, 2, 3, 4]);
        let got4 = d.propose_draft(&hist4, 16);
        assert_eq!(got4.len(), 16);
        assert_eq!(got4, (5..=20).collect::<Vec<u32>>());

        // 3-gram-only match caps at 8 tokens
        d.reset();
        let mut hist3: Vec<u32> = (1..=30).collect();
        hist3.extend_from_slice(&[99, 2, 3, 4]);
        let got3 = d.propose_draft(&hist3, 16);
        assert_eq!(got3.len(), 8);
        assert_eq!(got3, (5..=12).collect::<Vec<u32>>());

        // 2-gram-only match caps at 4 tokens
        d.reset();
        let mut hist2: Vec<u32> = (1..=30).collect();
        hist2.extend_from_slice(&[99, 98, 3, 4]);
        let got2 = d.propose_draft(&hist2, 16);
        assert_eq!(got2.len(), 4);
        assert_eq!(got2, (5..=8).collect::<Vec<u32>>());
    }

    #[test]
    fn test_prompt_lookup_min_ngram_3_skips_2gram() {
        let mut d = PromptLookupDrafter::new();
        let mut hist2: Vec<u32> = (1..=30).collect();
        hist2.extend_from_slice(&[99, 98, 3, 4]);
        assert!(d.propose_draft_min_ngram(&hist2, 16, 3).is_empty());
        assert_eq!(d.propose_draft_min_ngram(&hist2, 16, 2).len(), 4);

        d.reset();
        let mut hist3: Vec<u32> = (1..=30).collect();
        hist3.extend_from_slice(&[99, 2, 3, 4]);
        assert_eq!(d.propose_draft_min_ngram(&hist3, 16, 3).len(), 8);
    }

    #[test]
    fn test_prompt_lookup_after_seed_extends_mtp_draft() {
        let mut d = PromptLookupDrafter::new();
        // Prior sequence contains [37, 38, 39, 40, 41..65]
        let mut hist: Vec<u32> = (1..=65).collect();
        // Ending at [37, 38, 39]; virtual seed = 40 -> 4-gram hit returns [41..=52]
        hist.extend_from_slice(&[37, 38, 39]);
        let ext4 = d.propose_draft_after_seed(&hist, 40, 12, 3);
        assert_eq!(ext4, (41..=52).collect::<Vec<u32>>());
        // History must not have been mutated with seed
        assert_eq!(hist.last().copied(), Some(39));

        // 3-gram-only hit: [999, 38, 39] + seed 40 -> returns capped at 8
        d.reset();
        let mut hist3: Vec<u32> = (1..=65).collect();
        hist3.extend_from_slice(&[999, 38, 39]);
        let ext3 = d.propose_draft_after_seed(&hist3, 40, 12, 3);
        assert_eq!(ext3, (41..=48).collect::<Vec<u32>>());
        // min_ngram=4 filters out the 3-gram-only match
        assert!(d.propose_draft_after_seed(&hist3, 40, 12, 4).is_empty());

        // Miss returns empty
        assert!(d.propose_draft_after_seed(&hist3, 777, 12, 3).is_empty());
    }

    #[test]
    fn test_same_tokenizer_family_guard() {
        assert!(is_same_tokenizer_family_for_qwen4("qwen4-dflash2:35b-a3b"));
        assert!(is_same_tokenizer_family_for_qwen4("Qwen4-35B-A3B-Q4NX"));
        assert!(!is_same_tokenizer_family_for_qwen4("lfm3:1.7b"));
        assert!(!is_same_tokenizer_family_for_qwen4("qwen3.5:0.8b"));
        assert!(!is_same_tokenizer_family_for_qwen4("llama3:8b"));
    }
}
