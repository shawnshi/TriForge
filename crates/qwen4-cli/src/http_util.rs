//! Shared HTTP/1.1 framing, loopback/path guards, and constant-time comparison helpers.

use std::io::{BufRead, Read};

#[inline]
pub fn is_loopback_host_str(h: &str) -> bool {
    let clean = h.trim();
    clean.eq_ignore_ascii_case("127.0.0.1")
        || clean.eq_ignore_ascii_case("localhost")
        || clean == "::1"
        || clean == "[::1]"
}

#[inline]
pub fn is_unc_or_forbidden_admin_path(p: &str) -> bool {
    let t = p.trim();
    t.starts_with(r"\\") || t.starts_with("//") || t.contains('\0')
}

#[inline]
pub fn constant_time_eq_str(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() || ab.is_empty() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..ab.len() {
        diff |= ab[i] ^ bb[i];
    }
    diff == 0
}

pub fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_len: usize,
) -> std::io::Result<Option<String>> {
    let mut buf = Vec::with_capacity(128);
    let mut limited = Read::take(&mut *reader, (max_len + 1) as u64);
    let n = limited.read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_len && !buf.ends_with(b"\n") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HTTP header line exceeds limit",
        ));
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

#[inline]
pub fn format_sse_data_frame(payload: &str) -> String {
    let mut frame = String::with_capacity(payload.len() + 8);
    frame.push_str("data: ");
    frame.push_str(payload);
    frame.push_str("\n\n");
    frame
}
