//! 纯 Rust 标准库 (`std`) 零外部依赖 RFC-8259 JSON 解析器、序列化器、JSON Pointer (RFC-6901) 与 `json!` 声明宏。
//!
//! 彻底消除对 `crates.io` / `static.crates.io` (`serde` / `serde_derive` / `syn`) 的任何网络下载依赖，
//! 使整个 TriForge 工作区在离线或受限网络环境下均可通过 `cargo build --release --offline` 秒级编译。

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Index, IndexMut};

pub type Map = BTreeMap<String, Value>;

/// Maximum nesting depth for JSON parsing and serialization to prevent stack-overflow aborts.
pub const MAX_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Array(Vec<Value>),
    Object(Map),
}

impl Drop for Value {
    fn drop(&mut self) {
        let mut stack: Vec<Value> = Vec::new();
        match self {
            Value::Array(arr) if !arr.is_empty() => {
                stack.extend(std::mem::take(arr));
            }
            Value::Object(map) if !map.is_empty() => {
                for (_, v) in std::mem::take(map) {
                    if matches!(v, Value::Array(_) | Value::Object(_)) {
                        stack.push(v);
                    }
                }
            }
            _ => return,
        }
        while let Some(mut node) = stack.pop() {
            match &mut node {
                Value::Array(arr) if !arr.is_empty() => {
                    for child in std::mem::take(arr) {
                        if matches!(child, Value::Array(_) | Value::Object(_)) {
                            stack.push(child);
                        }
                    }
                }
                Value::Object(map) if !map.is_empty() => {
                    for (_, child) in std::mem::take(map) {
                        if matches!(child, Value::Array(_) | Value::Object(_)) {
                            stack.push(child);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

impl Value {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(u) => Some(*u),
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            Self::Float(f) if f.is_finite() && *f >= 0.0 && *f <= (u64::MAX as f64) && f.fract() == 0.0 => {
                Some(*f as u64)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::UInt(u) if *u <= i64::MAX as u64 => Some(*u as i64),
            Self::Float(f)
                if f.is_finite()
                    && *f >= (i64::MIN as f64)
                    && *f < (i64::MAX as f64)
                    && f.fract() == 0.0 =>
            {
                Some(*f as i64)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            Self::UInt(u) => Some(*u as f64),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&Map> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn get_usize(&self, key: &str, default: usize) -> usize {
        self.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(default)
    }

    pub fn get_u64(&self, key: &str, default: u64) -> u64 {
        self.get(key).and_then(|v| v.as_u64()).unwrap_or(default)
    }

    pub fn get_u32(&self, key: &str, default: u32) -> u32 {
        self.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(default)
    }

    pub fn get_u16(&self, key: &str, default: u16) -> u16 {
        self.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|n| u16::try_from(n).ok())
            .unwrap_or(default)
    }

    pub fn get_f64(&self, key: &str, default: f64) -> f64 {
        self.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
    }

    pub fn get_f32(&self, key: &str, default: f32) -> f32 {
        self.get(key)
            .and_then(|v| v.as_f64())
            .map(|n| n as f32)
            .unwrap_or(default)
    }

    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        self.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }

    pub fn get_string(&self, key: &str, default: &str) -> String {
        self.get(key)
            .and_then(|v| v.as_str())
            .unwrap_or(default)
            .to_string()
    }

    pub fn get_opt_string(&self, key: &str) -> Option<String> {
        self.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
    }

    pub fn get_string_vec(&self, key: &str) -> Option<Vec<String>> {
        self.get(key).and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
    }

    /// RFC-6901 JSON Pointer 寻址（例如 `"/choices/0/message/content"` 或 `"/model/vocab"`）
    pub fn pointer(&self, ptr: &str) -> Option<&Value> {
        if ptr.is_empty() {
            return Some(self);
        }
        if !ptr.starts_with('/') {
            return None;
        }
        let mut cur = self;
        for raw_seg in ptr[1..].split('/') {
            let seg = if raw_seg.contains('~') {
                raw_seg.replace("~1", "/").replace("~0", "~")
            } else {
                raw_seg.to_string()
            };
            match cur {
                Self::Object(map) => {
                    cur = map.get(&seg)?;
                }
                Self::Array(arr) => {
                    let idx: usize = seg.parse().ok()?;
                    cur = arr.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }

    pub fn to_string_pretty(&self) -> String {
        let mut out = String::with_capacity(256);
        self.fmt_pretty(&mut out, 0, 0);
        out
    }

    fn fmt_compact(&self, out: &mut String, depth: usize) {
        if depth > MAX_JSON_DEPTH {
            out.push_str("null");
            return;
        }
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => out.push_str(&i.to_string()),
            Self::UInt(u) => out.push_str(&u.to_string()),
            Self::Float(f) => {
                if f.is_finite() {
                    let s = f.to_string();
                    out.push_str(&s);
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.fmt_compact(out, depth + 1);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(out, k);
                    out.push(':');
                    v.fmt_compact(out, depth + 1);
                }
                out.push('}');
            }
        }
    }

    fn fmt_pretty(&self, out: &mut String, indent: usize, depth: usize) {
        if depth > MAX_JSON_DEPTH {
            out.push_str("null");
            return;
        }
        match self {
            Self::Array(arr) if !arr.is_empty() => {
                out.push_str("[\n");
                let child_indent = indent + 2;
                for (i, item) in arr.iter().enumerate() {
                    for _ in 0..child_indent {
                        out.push(' ');
                    }
                    item.fmt_pretty(out, child_indent, depth + 1);
                    if i + 1 < arr.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(map) if !map.is_empty() => {
                out.push_str("{\n");
                let child_indent = indent + 2;
                let total = map.len();
                for (i, (k, v)) in map.iter().enumerate() {
                    for _ in 0..child_indent {
                        out.push(' ');
                    }
                    write_escaped_str(out, k);
                    out.push_str(": ");
                    v.fmt_pretty(out, child_indent, depth + 1);
                    if i + 1 < total {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.fmt_compact(out, depth),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::with_capacity(128);
        self.fmt_compact(&mut s, 0);
        f.write_str(&s)
    }
}

impl Index<&str> for Value {
    type Output = Value;
    fn index(&self, key: &str) -> &Self::Output {
        static NULL_VAL: Value = Value::Null;
        self.get(key).unwrap_or(&NULL_VAL)
    }
}

impl IndexMut<&str> for Value {
    fn index_mut(&mut self, key: &str) -> &mut Self::Output {
        if !matches!(self, Value::Object(_)) {
            *self = Value::Object(BTreeMap::new());
        }
        match self {
            Value::Object(map) => map.entry(key.to_string()).or_insert(Value::Null),
            _ => unreachable!(),
        }
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                let hex = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(hex[((code >> 4) & 0xf) as usize] as char);
                out.push(hex[(code & 0xf) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ============================================================================
// ToJson 序列化 Trait（零派生宏开销，天然无 trait 重叠冲突）
// ============================================================================

pub trait ToJson {
    fn to_json(&self) -> Value;
}

impl ToJson for Value {
    #[inline]
    fn to_json(&self) -> Value {
        self.clone()
    }
}

impl ToJson for bool {
    #[inline]
    fn to_json(&self) -> Value {
        Value::Bool(*self)
    }
}

impl ToJson for str {
    #[inline]
    fn to_json(&self) -> Value {
        Value::String(self.to_string())
    }
}

impl ToJson for String {
    #[inline]
    fn to_json(&self) -> Value {
        Value::String(self.clone())
    }
}

macro_rules! impl_to_json_int {
    ($($t:ty),+) => {
        $(
            impl ToJson for $t {
                #[inline]
                fn to_json(&self) -> Value {
                    Value::Int(*self as i64)
                }
            }
        )+
    };
}

macro_rules! impl_to_json_uint {
    ($($t:ty),+) => {
        $(
            impl ToJson for $t {
                #[inline]
                fn to_json(&self) -> Value {
                    Value::UInt(*self as u64)
                }
            }
        )+
    };
}

impl_to_json_int!(i8, i16, i32, i64, isize);
impl_to_json_uint!(u8, u16, u32, u64, usize);

impl ToJson for f32 {
    #[inline]
    fn to_json(&self) -> Value {
        Value::Float(*self as f64)
    }
}

impl ToJson for f64 {
    #[inline]
    fn to_json(&self) -> Value {
        Value::Float(*self)
    }
}

impl<T: ToJson> ToJson for Option<T> {
    #[inline]
    fn to_json(&self) -> Value {
        match self {
            Some(v) => v.to_json(),
            None => Value::Null,
        }
    }
}

impl<T: ToJson> ToJson for Vec<T> {
    fn to_json(&self) -> Value {
        Value::Array(self.iter().map(ToJson::to_json).collect())
    }
}

impl<T: ToJson> ToJson for [T] {
    fn to_json(&self) -> Value {
        Value::Array(self.iter().map(ToJson::to_json).collect())
    }
}

impl<T: ToJson> ToJson for BTreeMap<String, T> {
    fn to_json(&self) -> Value {
        let mut map = BTreeMap::new();
        for (k, v) in self {
            map.insert(k.clone(), v.to_json());
        }
        Value::Object(map)
    }
}

impl<T: ToJson + ?Sized> ToJson for &T {
    #[inline]
    fn to_json(&self) -> Value {
        (**self).to_json()
    }
}

impl<'a, B> ToJson for std::borrow::Cow<'a, B>
where
    B: ToOwned + ToJson + ?Sized,
{
    #[inline]
    fn to_json(&self) -> Value {
        self.as_ref().to_json()
    }
}

pub fn to_string<T: ToJson + ?Sized>(val: &T) -> String {
    val.to_json().to_string()
}

pub fn to_string_pretty<T: ToJson + ?Sized>(val: &T) -> String {
    val.to_json().to_string_pretty()
}

pub fn to_vec<T: ToJson + ?Sized>(val: &T) -> Vec<u8> {
    val.to_json().to_string().into_bytes()
}

// ============================================================================
// RFC-8259 字节级递归下降 JSON 解析器（兼容 Windows UTF-8 BOM 与尾随逗号）
// ============================================================================

pub fn parse_str(input: &str) -> Result<Value, String> {
    parse_slice(input.as_bytes())
}

pub fn parse_slice(bytes: &[u8]) -> Result<Value, String> {
    // 自动跳过 Windows 记事本 / PowerShell 可能写入的 UTF-8 BOM (EF BB BF)
    let clean = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    };
    let mut parser = Parser {
        src: clean,
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos < parser.src.len() {
        // Safetensors header 末尾常见空格填充，已在 skip_ws 中消化；若仍有非空字符如 '\0' 亦宽容跳过
        while parser.pos < parser.src.len() && parser.src[parser.pos] == 0 {
            parser.pos += 1;
        }
        parser.skip_ws();
        if parser.pos < parser.src.len() {
            return Err(format!(
                "JSON 尾部存在多余字节 (offset={})",
                parser.pos
            ));
        }
    }
    Ok(val)
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| format!("JSON 意外结束 (offset={})", self.pos))?;
        match b {
            b'n' => self.parse_literal(b"null", Value::Null),
            b't' => self.parse_literal(b"true", Value::Bool(true)),
            b'f' => self.parse_literal(b"false", Value::Bool(false)),
            b'"' => self.parse_string().map(Value::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "非法 JSON 起始字符 '{}' (offset={})",
                other as char, self.pos
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: Value) -> Result<Value, String> {
        if self.src[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(format!("无效的 JSON 字面量 (offset={})", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("期望 '\"' (offset={})", self.pos));
        }
        self.pos += 1;
        let mut buf: Vec<u8> = Vec::with_capacity(32);

        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(buf)
                        .map_err(|e| format!("JSON 字符串非合法 UTF-8: {e}"));
                }
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err("JSON 转义序列未闭合".into());
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => buf.push(b'"'),
                        b'\\' => buf.push(b'\\'),
                        b'/' => buf.push(b'/'),
                        b'b' => buf.push(0x08),
                        b'f' => buf.push(0x0c),
                        b'n' => buf.push(b'\n'),
                        b'r' => buf.push(b'\r'),
                        b't' => buf.push(b'\t'),
                        b'u' => {
                            let hi = self.parse_hex4()?;
                            let codepoint = if (0xD800..=0xDBFF).contains(&hi) {
                                // UTF-16 Surrogate Pair: only advance self.pos if \uXXXX is a valid low surrogate
                                let mut matched_low: Option<u16> = None;
                                if self.pos + 6 <= self.src.len()
                                    && &self.src[self.pos..self.pos + 2] == b"\\u"
                                {
                                    let saved_pos = self.pos;
                                    self.pos += 2;
                                    if let Ok(lo) = self.parse_hex4() {
                                        if (0xDC00..=0xDFFF).contains(&lo) {
                                            matched_low = Some(lo);
                                        } else {
                                            self.pos = saved_pos;
                                        }
                                    } else {
                                        self.pos = saved_pos;
                                    }
                                }
                                if let Some(lo) = matched_low {
                                    0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00))
                                } else {
                                    0xFFFD
                                }
                            } else {
                                hi as u32
                            };
                            let ch = char::from_u32(codepoint).unwrap_or('\u{FFFD}');
                            let mut utf8 = [0u8; 4];
                            buf.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                        }
                        other => buf.push(other),
                    }
                }
                normal => buf.push(normal),
            }
        }
        Err("JSON 字符串缺少闭合引号".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("JSON \\uXXXX 长度不足 4 位".into());
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.src[self.pos];
            self.pos += 1;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(format!("非法十六进制转义字符 '{}'", b as char)),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        let is_neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|e| format!("数值编码错误: {e}"))?;
        if !is_float {
            if !is_neg {
                if let Ok(u) = s.parse::<u64>() {
                    return Ok(Value::UInt(u));
                }
            }
            if let Ok(i) = s.parse::<i64>() {
                return Ok(Value::Int(i));
            }
        }
        let f = s
            .parse::<f64>()
            .map_err(|e| format!("解析浮点数 `{s}` 失败: {e}"))?;
        if !f.is_finite() {
            return Err(format!("JSON 浮点数溢出或非有限值 `{s}`"));
        }
        Ok(Value::Float(f))
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!(
                "JSON 嵌套深度超过安全上限 ({MAX_JSON_DEPTH}, offset={})",
                self.pos
            ));
        }
        self.depth += 1;
        let res = (|| {
            self.pos += 1; // '['
            let mut arr = Vec::new();
            loop {
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(Value::Array(arr));
                }
                arr.push(self.parse_value()?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(Value::Array(arr));
                    }
                    _ => return Err(format!("JSON 数组期望 ',' 或 ']' (offset={})", self.pos)),
                }
            }
        })();
        self.depth -= 1;
        res
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!(
                "JSON 嵌套深度超过安全上限 ({MAX_JSON_DEPTH}, offset={})",
                self.pos
            ));
        }
        self.depth += 1;
        let res = (|| {
            self.pos += 1; // '{'
            let mut map = BTreeMap::new();
            loop {
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("JSON 对象期望 ':' (offset={})", self.pos));
                }
                self.pos += 1;
                let val = self.parse_value()?;
                map.insert(key, val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(Value::Object(map));
                    }
                    _ => return Err(format!("JSON 对象期望 ',' 或 '}}' (offset={})", self.pos)),
                }
            }
        })();
        self.depth -= 1;
        res
    }
}

// ============================================================================
// 零歧义 `json!` 声明式构造宏（完美兼容嵌套对象、数组、尾随逗号与任意 Rust 表达式）
// ============================================================================

#[macro_export]
macro_rules! json {
    (null) => {
        $crate::Value::Null
    };
    (true) => {
        $crate::Value::Bool(true)
    };
    (false) => {
        $crate::Value::Bool(false)
    };
    ([]) => {
        $crate::Value::Array(::std::vec::Vec::new())
    };
    ([ $($tt:tt)+ ]) => {{
        let mut vec = ::std::vec::Vec::new();
        $crate::__json_arr!(vec $($tt)+);
        $crate::Value::Array(vec)
    }};
    ({}) => {
        $crate::Value::Object(::std::collections::BTreeMap::new())
    };
    ({ $($tt:tt)+ }) => {{
        let mut map = ::std::collections::BTreeMap::new();
        $crate::__json_obj!(map $($tt)+);
        $crate::Value::Object(map)
    }};
    ($other:expr) => {
        $crate::ToJson::to_json(&($other))
    };
}

#[macro_export]
macro_rules! __json_obj {
    ($map:ident) => {};
    ($map:ident $key:literal : { $($sub:tt)* }) => {
        $map.insert(($key).to_string(), $crate::json!({ $($sub)* }));
    };
    ($map:ident $key:literal : { $($sub:tt)* } ,) => {
        $map.insert(($key).to_string(), $crate::json!({ $($sub)* }));
    };
    ($map:ident $key:literal : { $($sub:tt)* } , $($rest:tt)+) => {
        $map.insert(($key).to_string(), $crate::json!({ $($sub)* }));
        $crate::__json_obj!($map $($rest)+);
    };
    ($map:ident $key:literal : [ $($sub:tt)* ]) => {
        $map.insert(($key).to_string(), $crate::json!([ $($sub)* ]));
    };
    ($map:ident $key:literal : [ $($sub:tt)* ] ,) => {
        $map.insert(($key).to_string(), $crate::json!([ $($sub)* ]));
    };
    ($map:ident $key:literal : [ $($sub:tt)* ] , $($rest:tt)+) => {
        $map.insert(($key).to_string(), $crate::json!([ $($sub)* ]));
        $crate::__json_obj!($map $($rest)+);
    };
    ($map:ident $key:literal : null) => {
        $map.insert(($key).to_string(), $crate::Value::Null);
    };
    ($map:ident $key:literal : null ,) => {
        $map.insert(($key).to_string(), $crate::Value::Null);
    };
    ($map:ident $key:literal : null , $($rest:tt)+) => {
        $map.insert(($key).to_string(), $crate::Value::Null);
        $crate::__json_obj!($map $($rest)+);
    };
    ($map:ident $key:literal : true) => {
        $map.insert(($key).to_string(), $crate::Value::Bool(true));
    };
    ($map:ident $key:literal : true ,) => {
        $map.insert(($key).to_string(), $crate::Value::Bool(true));
    };
    ($map:ident $key:literal : true , $($rest:tt)+) => {
        $map.insert(($key).to_string(), $crate::Value::Bool(true));
        $crate::__json_obj!($map $($rest)+);
    };
    ($map:ident $key:literal : false) => {
        $map.insert(($key).to_string(), $crate::Value::Bool(false));
    };
    ($map:ident $key:literal : false ,) => {
        $map.insert(($key).to_string(), $crate::Value::Bool(false));
    };
    ($map:ident $key:literal : false , $($rest:tt)+) => {
        $map.insert(($key).to_string(), $crate::Value::Bool(false));
        $crate::__json_obj!($map $($rest)+);
    };
    ($map:ident $key:literal : $($rest:tt)+) => {
        $crate::__json_obj!(@expr $map $key () $($rest)+);
    };
    (@expr $map:ident $key:literal ($($acc:tt)+) ,) => {
        $map.insert(($key).to_string(), $crate::ToJson::to_json(&($($acc)+)));
    };
    (@expr $map:ident $key:literal ($($acc:tt)+) , $($rest:tt)+) => {
        $map.insert(($key).to_string(), $crate::ToJson::to_json(&($($acc)+)));
        $crate::__json_obj!($map $($rest)+);
    };
    (@expr $map:ident $key:literal ($($acc:tt)+)) => {
        $map.insert(($key).to_string(), $crate::ToJson::to_json(&($($acc)+)));
    };
    (@expr $map:ident $key:literal ($($acc:tt)*) $next:tt $($rest:tt)*) => {
        $crate::__json_obj!(@expr $map $key ($($acc)* $next) $($rest)*);
    };
}

#[macro_export]
macro_rules! __json_arr {
    ($vec:ident) => {};
    ($vec:ident { $($sub:tt)* }) => {
        $vec.push($crate::json!({ $($sub)* }));
    };
    ($vec:ident { $($sub:tt)* } ,) => {
        $vec.push($crate::json!({ $($sub)* }));
    };
    ($vec:ident { $($sub:tt)* } , $($rest:tt)+) => {
        $vec.push($crate::json!({ $($sub)* }));
        $crate::__json_arr!($vec $($rest)+);
    };
    ($vec:ident [ $($sub:tt)* ]) => {
        $vec.push($crate::json!([ $($sub)* ]));
    };
    ($vec:ident [ $($sub:tt)* ] ,) => {
        $vec.push($crate::json!([ $($sub)* ]));
    };
    ($vec:ident [ $($sub:tt)* ] , $($rest:tt)+) => {
        $vec.push($crate::json!([ $($sub)* ]));
        $crate::__json_arr!($vec $($rest)+);
    };
    ($vec:ident null) => {
        $vec.push($crate::Value::Null);
    };
    ($vec:ident null ,) => {
        $vec.push($crate::Value::Null);
    };
    ($vec:ident null , $($rest:tt)+) => {
        $vec.push($crate::Value::Null);
        $crate::__json_arr!($vec $($rest)+);
    };
    ($vec:ident true) => {
        $vec.push($crate::Value::Bool(true));
    };
    ($vec:ident true ,) => {
        $vec.push($crate::Value::Bool(true));
    };
    ($vec:ident true , $($rest:tt)+) => {
        $vec.push($crate::Value::Bool(true));
        $crate::__json_arr!($vec $($rest)+);
    };
    ($vec:ident false) => {
        $vec.push($crate::Value::Bool(false));
    };
    ($vec:ident false ,) => {
        $vec.push($crate::Value::Bool(false));
    };
    ($vec:ident false , $($rest:tt)+) => {
        $vec.push($crate::Value::Bool(false));
        $crate::__json_arr!($vec $($rest)+);
    };
    ($vec:ident $($rest:tt)+) => {
        $crate::__json_arr!(@expr $vec () $($rest)+);
    };
    (@expr $vec:ident ($($acc:tt)+) ,) => {
        $vec.push($crate::ToJson::to_json(&($($acc)+)));
    };
    (@expr $vec:ident ($($acc:tt)+) , $($rest:tt)+) => {
        $vec.push($crate::ToJson::to_json(&($($acc)+)));
        $crate::__json_arr!($vec $($rest)+);
    };
    (@expr $vec:ident ($($acc:tt)+)) => {
        $vec.push($crate::ToJson::to_json(&($($acc)+)));
    };
    (@expr $vec:ident ($($acc:tt)*) $next:tt $($rest:tt)*) => {
        $crate::__json_arr!(@expr $vec ($($acc)* $next) $($rest)*);
    };
}

#[cfg(test)]
mod phase0_safety_tests {
    use super::*;

    #[test]
    fn test_json_max_depth_rejects_deep_nesting_without_stack_overflow() {
        let deep_ok = format!("{}{}{}", "[".repeat(MAX_JSON_DEPTH), "1", "]".repeat(MAX_JSON_DEPTH));
        assert!(parse_slice(deep_ok.as_bytes()).is_ok());

        let deep_err = format!(
            "{}{}{}",
            "[".repeat(MAX_JSON_DEPTH + 1),
            "1",
            "]".repeat(MAX_JSON_DEPTH + 1)
        );
        assert!(parse_slice(deep_err.as_bytes()).is_err());

        let deep_obj_err = format!(
            "{}1{}",
            "{\"a\":".repeat(MAX_JSON_DEPTH + 1),
            "}".repeat(MAX_JSON_DEPTH + 1)
        );
        assert!(parse_slice(deep_obj_err.as_bytes()).is_err());
    }

    #[test]
    fn test_iterative_drop_5000_deep_value_does_not_overflow_stack() {
        let mut v = Value::Int(42);
        for _ in 0..5000 {
            v = Value::Array(vec![v]);
        }
        // Formatting beyond MAX_JSON_DEPTH returns safe placeholder rather than recursing infinitely
        let s = v.to_string();
        assert!(!s.is_empty());
        drop(v);
    }

    #[test]
    fn test_utf16_lone_high_surrogate_preserves_following_escape() {
        let parsed = parse_slice(b"\"\\uD83D\\u0041\\n\"").expect("valid json with lone high surrogate");
        let s = parsed.as_str().expect("string");
        assert_eq!(s, "\u{FFFD}A\n");
    }

    #[test]
    fn test_checked_integer_getters_reject_truncation_and_infinity() {
        let obj = parse_slice(b"{\"p1\": 65536, \"p2\": 8080, \"p3\": 5000000000}").unwrap();
        assert_eq!(obj.get_u16("p1", 80), 80);
        assert_eq!(obj.get_u16("p2", 80), 8080);
        assert_eq!(obj.get_u32("p3", 7), 7);
        assert!(parse_slice(b"1e500").is_err());
    }
}
