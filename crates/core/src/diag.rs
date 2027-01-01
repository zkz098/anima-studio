use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

const RING_SLOTS: usize = 16;
const SLOT_BYTES: usize = 160;

struct StageSlot {
    seq: AtomicU64,
    len: AtomicUsize,
    buf: [AtomicU8; SLOT_BYTES],
}

impl StageSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            buf: [const { AtomicU8::new(0) }; SLOT_BYTES],
        }
    }
}

static SLOTS: [StageSlot; RING_SLOTS] = [const { StageSlot::new() }; RING_SLOTS];
static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);
static LOG_SINK: OnceLock<fn(&str)> = OnceLock::new();

/// Register a process-global sink called synchronously on every [`stage`] call.
/// Only the first registration takes effect.
pub fn register_sink(sink: fn(&str)) {
    let _ = LOG_SINK.set(sink);
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &[u8] {
    let bytes = s.as_bytes();
    if bytes.len() <= max_bytes {
        return bytes;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &bytes[..end]
}

/// Record a stage breadcrumb into the lock-free, allocation-free ring buffer and forward it
/// to the registered sink (if any).
pub fn stage(msg: impl AsRef<str>) {
    let text = msg.as_ref();
    let bytes = truncate_utf8_bytes(text, SLOT_BYTES);
    let seq = NEXT_SEQ.fetch_add(1, Ordering::AcqRel);
    let slot = &SLOTS[(seq as usize) % RING_SLOTS];

    for (dst, &b) in slot.buf.iter().zip(bytes.iter()) {
        dst.store(b, Ordering::Relaxed);
    }
    slot.len.store(bytes.len(), Ordering::Release);
    slot.seq.store(seq + 1, Ordering::Release);

    if let Some(sink) = LOG_SINK.get() {
        sink(text);
    }
}

fn push_bytes(out: &mut [u8], pos: &mut usize, src: &[u8]) {
    let avail = out.len().saturating_sub(*pos);
    let n = avail.min(src.len());
    out[*pos..*pos + n].copy_from_slice(&src[..n]);
    *pos += n;
}

fn push_u64_dec(out: &mut [u8], pos: &mut usize, mut val: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    if val == 0 {
        i -= 1;
        tmp[i] = b'0';
    } else {
        while val > 0 {
            i -= 1;
            tmp[i] = b'0' + (val % 10) as u8;
            val /= 10;
        }
    }
    push_bytes(out, pos, &tmp[i..]);
}

/// Snapshot up to the last `RING_SLOTS` recorded stages into `out` in chronological order.
/// Completely lock-free and allocation-free so it is safe to call from a native crash handler.
pub fn snapshot_recent_stages(out: &mut [u8]) -> usize {
    let head = NEXT_SEQ.load(Ordering::Acquire);
    let start = head.saturating_sub(RING_SLOTS as u64);
    let mut pos = 0usize;
    let mut local = [0u8; SLOT_BYTES];

    for raw_seq in start..head {
        let expected_tag = raw_seq + 1;
        let slot = &SLOTS[(raw_seq as usize) % RING_SLOTS];
        let tag_before = slot.seq.load(Ordering::Acquire);
        if tag_before != expected_tag {
            continue;
        }
        let len = slot.len.load(Ordering::Acquire).min(SLOT_BYTES);
        for (dst, src) in local[..len].iter_mut().zip(slot.buf[..len].iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        let tag_after = slot.seq.load(Ordering::Acquire);
        if tag_after != expected_tag {
            continue;
        }
        push_bytes(out, &mut pos, b"  #");
        push_u64_dec(out, &mut pos, expected_tag);
        push_bytes(out, &mut pos, b" ");
        push_bytes(out, &mut pos, &local[..len]);
        push_bytes(out, &mut pos, b"\n");
        if pos >= out.len() {
            break;
        }
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_records_and_wraps_cleanly() {
        let base_marker = "diag_unit_test_entry_";
        for i in 0..(RING_SLOTS + 6) {
            stage(format!("{base_marker}{i}"));
        }
        let mut buf = [0u8; 4096];
        let n = snapshot_recent_stages(&mut buf);
        let text = std::str::from_utf8(&buf[..n]).expect("valid utf8 snapshot");
        let last = format!("{base_marker}{}", RING_SLOTS + 5);
        assert!(text.contains(&last), "missing last entry in:\n{text}");
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines.len() <= RING_SLOTS,
            "expected at most {RING_SLOTS} lines, got {}",
            lines.len()
        );
    }

    #[test]
    fn truncate_utf8_respects_char_boundaries() {
        let s = "abc你好world";
        let truncated = truncate_utf8_bytes(s, 5);
        assert_eq!(std::str::from_utf8(truncated).unwrap(), "abc");
    }
}
