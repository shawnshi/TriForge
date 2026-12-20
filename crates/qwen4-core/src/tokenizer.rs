//! 零 Python 依赖的 Qwen4 原生对话模板渲染器 (`tokenizer-compat/chat_template.jinja` 等价实现)、
//! Tiktoken BPE 加载器与跨 Token 边界的 `<think>...</think>` 状态机。

use std::collections::HashMap;
use std::path::Path;

use crate::config::ReasoningEffort;

pub const QWEN4_BOS_TOKEN_ID: u32 = 248_044;
pub const QWEN4_EOS_TOKEN_ID: u32 = 248_044;
pub const QWEN4_IM_END_TOKEN_ID: u32 = 248_046;

#[inline]
pub fn is_qwen4_stop_token(tok: u32) -> bool {
    tok == QWEN4_EOS_TOKEN_ID || tok == QWEN4_IM_END_TOKEN_ID
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
}

pub struct Qwen4ChatFormatter;

impl Qwen4ChatFormatter {
    /// 严格复现 Qwen4-35B-A3B 官方紧凑模板协议：
    /// 首条 system 注入 `Reasoning effort is set to xhigh|high|low|off.`；
    /// 历史闭合轮渲染为 `<think>R</think>C`（当 `preserve_thinking=true`）；
    /// 生成提示末尾开启 `<think>`（或 `off` 模式下闭合 `<think></think>`）。
    pub fn format_prompt(
        turns: &[ChatTurn],
        effort: ReasoningEffort,
        preserve_thinking: bool,
    ) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("<|im_start|>system\nReasoning effort is set to ");
        out.push_str(effort.as_str());
        out.push_str(".<|im_end|>\n");

        for turn in turns {
            out.push_str("<|im_start|>");
            out.push_str(&turn.role);
            out.push('\n');
            if turn.role == "assistant" {
                if preserve_thinking {
                    if let Some(r) = &turn.reasoning_content {
                        if !r.is_empty() {
                            out.push_str("<think>");
                            out.push_str(r);
                            out.push_str("</think>");
                        }
                    }
                }
                out.push_str(&turn.content);
            } else {
                out.push_str(&turn.content);
            }
            out.push_str("<|im_end|>\n");
        }

        out.push_str("<|im_start|>assistant\n");
        if effort == ReasoningEffort::Off {
            out.push_str("<think></think>");
        } else {
            out.push_str("<think>");
        }
        out
    }
}

/// 跨 Token 流式拆分 `<think>...</think>` 的零拷贝状态机
pub struct Qwen4ThinkingParser {
    in_thinking: bool,
    buf: String,
}

impl Qwen4ThinkingParser {
    pub fn new(effort: ReasoningEffort) -> Self {
        Self {
            in_thinking: effort != ReasoningEffort::Off,
            buf: String::new(),
        }
    }

    /// 返回 `(reasoning_delta, content_delta)`
    pub fn feed(&mut self, piece: &str) -> (String, String) {
        if !self.in_thinking {
            return (String::new(), piece.to_string());
        }
        self.buf.push_str(piece);
        if let Some(stripped) = self.buf.strip_prefix("<think>") {
            self.buf = stripped.to_string();
        }
        const CLOSE_TAG: &str = "</think>";
        if let Some(close_pos) = self.buf.find(CLOSE_TAG) {
            let r = self.buf[..close_pos].to_string();
            let c = self.buf[close_pos + CLOSE_TAG.len()..]
                .trim_start_matches(['\r', '\n'])
                .to_string();
            self.buf.clear();
            self.in_thinking = false;
            (r, c)
        } else {
            let mut keep = 0usize;
            let max_k = self.buf.len().min(CLOSE_TAG.len() - 1);
            for k in (1..=max_k).rev() {
                if self.buf.ends_with(&CLOSE_TAG[..k]) {
                    keep = k;
                    break;
                }
            }
            let emit_end = self.buf.len() - keep;
            if emit_end == 0 {
                return (String::new(), String::new());
            }
            let r = self.buf[..emit_end].to_string();
            self.buf.drain(..emit_end);
            (r, String::new())
        }
    }

    pub fn flush(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.buf);
        if self.in_thinking {
            (rest, String::new())
        } else {
            (String::new(), rest)
        }
    }
}

/// 零外部依赖的完整 Tiktoken / Byte-Level BPE 词表与编解码器：
/// 1. 优先直读 `tiktoken.model`（Base64 原始字节 + BPE merge rank）与 `tokenizer_config.json`（special tokens）；
/// 2. 兼容回退 `tokenizer-compat/tokenizer.json` / `tokenizer.json`（完整 GPT-2 `unicode_to_bytes` 逆映射 + `added_tokens`）；
/// 3. 内置等价于 Qwen4 `pat_str` 的 Unicode 预分词器、Special Token 最长优先切分与标准 Tiktoken 最小 Rank BPE 合并算法。
pub struct SimpleTiktokenBpe {
    token_to_id: HashMap<Vec<u8>, u32>,
    id_to_token: HashMap<u32, Vec<u8>>,
    special_tokens: Vec<(String, u32)>,
    special_first_bytes: [bool; 256],
}

impl SimpleTiktokenBpe {
    /// 由基础 mergeable ranks 与 special tokens 构造（便于单测与自定义词表）
    pub fn from_parts(
        token_to_id: HashMap<Vec<u8>, u32>,
        special_pairs: Vec<(String, u32)>,
    ) -> Self {
        let mut id_to_token = HashMap::with_capacity(token_to_id.len() + special_pairs.len());
        for (bytes, &id) in &token_to_id {
            id_to_token.insert(id, bytes.clone());
        }
        let mut special_tokens = special_pairs;
        // 按字节长度降序排列，保证最长 special token 优先匹配
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        special_tokens.dedup_by(|a, b| a.0 == b.0);
        let mut special_first_bytes = [false; 256];
        for (s, id) in &special_tokens {
            if let Some(&b0) = s.as_bytes().first() {
                special_first_bytes[b0 as usize] = true;
            }
            id_to_token.insert(*id, s.as_bytes().to_vec());
        }
        Self {
            token_to_id,
            id_to_token,
            special_tokens,
            special_first_bytes,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .find(|(s, _)| s == token)
            .map(|(_, id)| *id)
    }

    pub fn load_from_model_dir(model_dir: &Path) -> Result<Self, String> {
        // 1. 优先加载原生 tiktoken.model（无 GPT-2 字符转义损耗，加载更快更准确）
        let tiktoken_path = model_dir.join("tiktoken.model");
        if tiktoken_path.exists() {
            return Self::load_from_tiktoken_model(&tiktoken_path, model_dir);
        }

        // 2. 兼容回退 HuggingFace tokenizer.json（完整 GPT-2 unicode_to_bytes 逆映射）
        let candidates = [
            model_dir.join("tokenizer-compat").join("tokenizer.json"),
            model_dir.join("tokenizer.json"),
        ];
        for p in &candidates {
            if p.exists() {
                return Self::load_from_hf_tokenizer_json(p);
            }
        }
        Err("未找到 tiktoken.model、tokenizer-compat/tokenizer.json 或 tokenizer.json".into())
    }

    fn load_from_tiktoken_model(tiktoken_path: &Path, model_dir: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(tiktoken_path)
            .map_err(|e| format!("读取 {} 失败: {e}", tiktoken_path.display()))?;
        let mut token_to_id = HashMap::with_capacity(250_000);
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut it = trimmed.split_ascii_whitespace();
            let (Some(b64), Some(rank_str)) = (it.next(), it.next()) else {
                continue;
            };
            if let (Ok(bytes), Ok(rank)) = (decode_base64(b64), rank_str.parse::<u32>()) {
                token_to_id.insert(bytes, rank);
            }
        }
        if token_to_id.is_empty() {
            return Err("tiktoken.model 为空或格式无效".into());
        }

        let mut specials = Vec::new();
        let cfg_candidates = [
            model_dir.join("tokenizer_config.json"),
            model_dir.join("tokenizer-compat").join("tokenizer_config.json"),
        ];
        for cfg_path in &cfg_candidates {
            if cfg_path.exists() {
                if let Ok(cfg_raw) = std::fs::read_to_string(cfg_path) {
                    if let Ok(val) = qwen4_json::parse_str(&cfg_raw) {
                        if let Some(decoder) =
                            val.pointer("/added_tokens_decoder").and_then(|v| v.as_object())
                        {
                            for (id_str, info) in decoder {
                                if let (Ok(id), Some(content)) = (
                                    id_str.parse::<u32>(),
                                    info.get("content").and_then(|v| v.as_str()),
                                ) {
                                    if !content.is_empty() {
                                        specials.push((content.to_string(), id));
                                    }
                                }
                            }
                        }
                    }
                }
                if !specials.is_empty() {
                    break;
                }
            }
        }

        Ok(Self::from_parts(token_to_id, specials))
    }

    fn load_from_hf_tokenizer_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let val = qwen4_json::parse_str(&raw)?;
        let u2b = build_gpt2_unicode_to_bytes();

        let vocab = val
            .pointer("/model/vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("{} 缺少 /model/vocab", path.display()))?;

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (tok_str, id_val) in vocab {
            if let Some(id) = id_val.as_u64() {
                let bytes = decode_gpt2_unicode_str(tok_str, &u2b);
                token_to_id.insert(bytes, id as u32);
            }
        }

        let mut specials = Vec::new();
        if let Some(added) = val.pointer("/added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_u64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) {
                    if !content.is_empty() {
                        specials.push((content.to_string(), id as u32));
                    }
                }
            }
        }

        Ok(Self::from_parts(token_to_id, specials))
    }

    /// 完整 Tiktoken BPE 编码（默认启用 special token 识别，等价于 `allowed_special="all"`）
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_special(text, true)
    }

    /// 兼容旧调用入口（现已升级为完整 Tiktoken BPE 编码）
    pub fn encode_greedy(&self, text: &str) -> Vec<u32> {
        self.encode_with_special(text, true)
    }

    /// 支持开关 special token 切分的完整 BPE 编码
    pub fn encode_with_special(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_ordinary_into(text, &mut out);
            return out;
        }

        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        let mut seg_start = 0usize;
        while cursor < bytes.len() {
            let b0 = bytes[cursor];
            if self.special_first_bytes[b0 as usize] {
                let rest = &text[cursor..];
                if let Some((sp_str, sp_id)) = self
                    .special_tokens
                    .iter()
                    .find(|(s, _)| rest.starts_with(s.as_str()))
                {
                    if cursor > seg_start {
                        self.encode_ordinary_into(&text[seg_start..cursor], &mut out);
                    }
                    out.push(*sp_id);
                    cursor += sp_str.len();
                    seg_start = cursor;
                    continue;
                }
            }
            // 按 UTF-8 字符步进，确保切片始终落在合法字符边界
            let ch_len = text[cursor..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
            cursor += ch_len;
        }
        if seg_start < bytes.len() {
            self.encode_ordinary_into(&text[seg_start..], &mut out);
        }
        out
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize_qwen4(text) {
            let pb = piece.as_bytes();
            if pb.is_empty() {
                continue;
            }
            if let Some(&id) = self.token_to_id.get(pb) {
                out.push(id);
            } else {
                self.byte_pair_encode(pb, out);
            }
        }
    }

    /// 标准 Tiktoken BPE 合并算法：反复合并相邻 pair 中 rank 最小者，直到收敛
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.len() == 1 {
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                out.push(piece[0] as u32);
            }
            return;
        }

        // parts 存储 (start_byte_idx, merge_rank_with_next_part)
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            parts.push((i, u32::MAX));
        }
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 < parts.len() {
                let start = parts[i].0;
                let end = parts[i + 2].0;
                self.token_to_id
                    .get(&piece[start..end])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts[..parts.len() - 2].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }

            // 合并 min_idx 与 min_idx + 1：移除中间边界 parts[min_idx + 1]
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&id) = self.token_to_id.get(slice) {
                out.push(id);
            } else {
                // 极端缺失单字节词表时的安全回退
                for &b in slice {
                    out.push(self.token_to_id.get(&[b][..]).copied().unwrap_or(b as u32));
                }
            }
        }
    }

    pub fn decode_bytes_into(&self, ids: &[u32], out: &mut Vec<u8>) {
        for &id in ids {
            if let Some(b) = self.id_to_token.get(&id) {
                out.extend_from_slice(b);
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        self.decode_bytes_into(ids, &mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }
}

/// Drains the longest valid UTF-8 prefix (plus any definitively invalid bytes as U+FFFD),
/// preserving incomplete trailing multi-byte UTF-8 sequences in `pending` for the next token.
pub fn drain_valid_utf8_prefix(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&pending[..valid]) });
                    pending.drain(..valid);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..err_len.min(pending.len()));
                } else {
                    break;
                }
            }
        }
    }
    out
}

/// 等价于 Qwen4 `pat_str` 的零依赖 Unicode 预分词器：
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_qwen4(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let rest = &text[i..];
        // 1. 英文缩写 (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(clen) = match_english_contraction(rest) {
            pieces.push(&text[i..i + clen]);
            i += clen;
            continue;
        }

        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(ch) {
            let mut end = i + ch_len;
            for c in text[end..].chars() {
                if is_letter_or_mark(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }
        if ch != '\r' && ch != '\n' && !ch.is_numeric() {
            if let Some(next_ch) = text[i + ch_len..].chars().next() {
                if is_letter_or_mark(next_ch) {
                    let mut end = i + ch_len + next_ch.len_utf8();
                    for c in text[end..].chars() {
                        if is_letter_or_mark(c) {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // 3. \p{N} (Qwen 家族单数字独立切分)
        if ch.is_numeric() {
            pieces.push(&text[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let punct_start = if ch == ' ' {
            if let Some(next_ch) = text[i + 1..].chars().next() {
                if is_punct_or_symbol(next_ch) {
                    Some(i + 1)
                } else {
                    None
                }
            } else {
                None
            }
        } else if is_punct_or_symbol(ch) {
            Some(i)
        } else {
            None
        };

        if let Some(p0) = punct_start {
            let mut end = p0;
            for c in text[end..].chars() {
                if is_punct_or_symbol(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            for c in text[end..].chars() {
                if c == '\r' || c == '\n' {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5/6/7. 空白类：\s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.is_whitespace() {
            let mut ws_end = i;
            let mut last_nl_end = None;
            let mut prev_ws_end = i;
            for c in text[i..].chars() {
                if !c.is_whitespace() {
                    break;
                }
                prev_ws_end = ws_end;
                ws_end += c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(ws_end);
                }
            }
            if let Some(nl_end) = last_nl_end {
                pieces.push(&text[i..nl_end]);
                i = nl_end;
            } else if ws_end < len && prev_ws_end > i {
                // \s+(?!\S)：保留最后一个空白字符给紧随其后的词/标点
                pieces.push(&text[i..prev_ws_end]);
                i = prev_ws_end;
            } else {
                pieces.push(&text[i..ws_end]);
                i = ws_end;
            }
            continue;
        }

        // 安全兜底
        pieces.push(&text[i..i + ch_len]);
        i += ch_len;
    }

    pieces
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

#[inline]
fn is_punct_or_symbol(c: char) -> bool {
    !c.is_whitespace() && !is_letter_or_mark(c) && !c.is_numeric()
}

fn match_english_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let b1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let b2 = b[2].to_ascii_lowercase();
        if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

/// 纯 std Base64 解码器（用于解析 `tiktoken.model`）
fn decode_base64(input: &str) -> Result<Vec<u8>, ()> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return Err(()),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

/// GPT-2 `bytes_to_unicode()` 的逆映射，用于从 HF `tokenizer.json` 还原原始字节序列
fn build_gpt2_unicode_to_bytes() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

fn decode_gpt2_unicode_str(s: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            let mut tmp = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_and_gpt2_byte_roundtrip() {
        assert_eq!(decode_base64("IQ==").unwrap(), b"!");
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        let u2b = build_gpt2_unicode_to_bytes();
        assert_eq!(u2b.len(), 256);
        // U+0120 ('Ġ') maps to ASCII space 0x20
        assert_eq!(decode_gpt2_unicode_str("\u{0120}world", &u2b), b" world");
    }

    #[test]
    fn test_bpe_rank_merge_and_special_tokens() {
        let mut vocab = HashMap::new();
        for b in 0u8..=255u8 {
            vocab.insert(vec![b], b as u32);
        }
        // "ab" has lower rank (300) than "bc" (301), so "abc" -> ["ab", "c"]
        vocab.insert(b"ab".to_vec(), 300);
        vocab.insert(b"bc".to_vec(), 301);
        vocab.insert(b"abc".to_vec(), 302);
        let tok = SimpleTiktokenBpe::from_parts(
            vocab,
            vec![
                ("<|im_start|>".into(), 248_045),
                ("<|im_end|>".into(), 248_046),
            ],
        );

        let ids = tok.encode("<|im_start|>abc<|im_end|>");
        assert_eq!(ids, vec![248_045, 302, 248_046]);
        assert_eq!(tok.decode(&ids), "<|im_start|>abc<|im_end|>");

        // When special tokens are disallowed, "<|im_start|>" is BPE-encoded instead of ID 248045
        let plain_ids = tok.encode_with_special("<|im_start|>", false);
        assert!(!plain_ids.contains(&248_045));
        assert_eq!(tok.decode(&plain_ids), "<|im_start|>");
    }

    #[test]
    fn test_pretokenize_qwen4_patterns() {
        let pieces = pretokenize_qwen4("Hello, world! I'm 2026年\n  test");
        assert_eq!(
            pieces,
            vec!["Hello", ",", " world", "!", " I", "'m", " ", "2", "0", "2", "6", "年", "\n", " ", " test"]
        );
    }

    #[test]
    fn test_thinking_parser_streaming_boundary() {
        let mut p = Qwen4ThinkingParser::new(ReasoningEffort::High);
        let (r1, c1) = p.feed("<think>推理");
        let (r2, c2) = p.feed("步骤</thi");
        let (r3, c3) = p.feed("nk>\n正文答案");
        let (r4, c4) = p.flush();
        assert_eq!(format!("{r1}{r2}{r3}{r4}"), "推理步骤");
        assert_eq!(format!("{c1}{c2}{c3}{c4}"), "正文答案");
    }

    #[test]
    fn test_real_qwen4_tiktoken_if_present() {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("models")
            .join("Qwen4-35B-A3B-unsloth-bnb-4bit");
        if !model_dir.join("tiktoken.model").exists() {
            return;
        }
        let tok = SimpleTiktokenBpe::load_from_model_dir(&model_dir).expect("load tiktoken.model");
        assert!(tok.vocab_size() >= 248_044);
        assert_eq!(tok.special_token_id("<|im_start|>"), Some(248_045));
        assert_eq!(tok.special_token_id("<|im_end|>"), Some(248_046));

        let sample = "<|im_start|>user\n你好，Qwen4 2026! Let's test BPE.<|im_end|>\n";
        let ids = tok.encode(sample);
        assert_eq!(ids.first().copied(), Some(248_045));
        assert_eq!(tok.decode(&ids), sample);
    }

    #[test]
    fn test_drain_valid_utf8_prefix_splits_cjk_safely() {
        let mut pending = Vec::new();
        pending.push(0xE4);
        assert_eq!(drain_valid_utf8_prefix(&mut pending), "");
        pending.push(0xB8);
        assert_eq!(drain_valid_utf8_prefix(&mut pending), "");
        pending.push(0xAD);
        assert_eq!(drain_valid_utf8_prefix(&mut pending), "中");
        assert!(pending.is_empty());

        // Valid prefix + trailing incomplete char
        pending.extend_from_slice("A中".as_bytes());
        let cut = pending.pop().unwrap();
        assert_eq!(drain_valid_utf8_prefix(&mut pending), "A");
        pending.push(cut);
        assert_eq!(drain_valid_utf8_prefix(&mut pending), "中");
    }
}
