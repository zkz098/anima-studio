use anyhow::{Result, bail};

pub const WORKFLOW_PNG_KEY: &str = "anima_workflow";

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

fn crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Insert a PNG `tEXt` chunk (`key\0value`) immediately before the `IEND` chunk.
pub fn embed_png_text_chunk(png_bytes: &[u8], key: &str, value: &str) -> Result<Vec<u8>> {
    if png_bytes.len() < PNG_SIGNATURE.len() || &png_bytes[..8] != PNG_SIGNATURE {
        bail!("invalid PNG signature");
    }
    if key.is_empty() || key.contains('\0') {
        bail!("PNG tEXt key must be non-empty and contain no NUL bytes");
    }

    let mut payload = Vec::with_capacity(key.len() + 1 + value.len());
    payload.extend_from_slice(key.as_bytes());
    payload.push(0);
    payload.extend_from_slice(value.as_bytes());

    let chunk_len = u32::try_from(payload.len())
        .map_err(|_| anyhow::anyhow!("PNG tEXt payload exceeds u32::MAX bytes"))?;
    let chunk_type = *b"tEXt";
    let chunk_crc = crc32(&chunk_type, &payload);

    let mut iend_offset: Option<usize> = None;
    let mut offset = PNG_SIGNATURE.len();
    while offset + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes([
            png_bytes[offset],
            png_bytes[offset + 1],
            png_bytes[offset + 2],
            png_bytes[offset + 3],
        ]) as usize;
        let kind = &png_bytes[offset + 4..offset + 8];
        let next_offset = offset
            .checked_add(12)
            .and_then(|v| v.checked_add(len))
            .ok_or_else(|| anyhow::anyhow!("PNG chunk length overflow"))?;
        if next_offset > png_bytes.len() {
            bail!("truncated PNG chunk");
        }
        if kind == b"IEND" {
            iend_offset = Some(offset);
            break;
        }
        offset = next_offset;
    }

    let insert_at = iend_offset.ok_or_else(|| anyhow::anyhow!("PNG missing IEND chunk"))?;
    let mut out = Vec::with_capacity(png_bytes.len() + 12 + payload.len());
    out.extend_from_slice(&png_bytes[..insert_at]);
    out.extend_from_slice(&chunk_len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(&payload);
    out.extend_from_slice(&chunk_crc.to_be_bytes());
    out.extend_from_slice(&png_bytes[insert_at..]);
    Ok(out)
}

/// Walk PNG chunks safely and return the UTF-8 payload for the first matching `tEXt` key.
pub fn extract_png_text_chunk(png_bytes: &[u8], key: &str) -> Option<String> {
    if png_bytes.len() < PNG_SIGNATURE.len() || &png_bytes[..8] != PNG_SIGNATURE {
        return None;
    }
    let target = key.as_bytes();
    let mut offset = PNG_SIGNATURE.len();
    while offset + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes([
            png_bytes[offset],
            png_bytes[offset + 1],
            png_bytes[offset + 2],
            png_bytes[offset + 3],
        ]) as usize;
        let kind = &png_bytes[offset + 4..offset + 8];
        let data_start = offset + 8;
        let data_end = data_start.checked_add(len)?;
        let next_offset = data_end.checked_add(4)?;
        if next_offset > png_bytes.len() {
            return None;
        }
        if kind == b"tEXt" {
            let data = &png_bytes[data_start..data_end];
            if let Some(sep) = data.iter().position(|&b| b == 0)
                && &data[..sep] == target
            {
                return std::str::from_utf8(&data[sep + 1..])
                    .ok()
                    .map(str::to_string);
            }
        }
        if kind == b"IEND" {
            break;
        }
        offset = next_offset;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_png() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(PNG_SIGNATURE);
        let ihdr_data: [u8; 13] = [0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0];
        let ihdr_crc = crc32(b"IHDR", &ihdr_data);
        buf.extend_from_slice(&(ihdr_data.len() as u32).to_be_bytes());
        buf.extend_from_slice(b"IHDR");
        buf.extend_from_slice(&ihdr_data);
        buf.extend_from_slice(&ihdr_crc.to_be_bytes());

        let iend_crc = crc32(b"IEND", &[]);
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(b"IEND");
        buf.extend_from_slice(&iend_crc.to_be_bytes());
        buf
    }

    #[test]
    fn png_text_chunk_roundtrip() {
        let base = minimal_png();
        let json = r#"{"nodes":[],"edges":[]}"#;
        let embedded = embed_png_text_chunk(&base, WORKFLOW_PNG_KEY, json).expect("embed");
        assert_eq!(
            extract_png_text_chunk(&embedded, WORKFLOW_PNG_KEY).as_deref(),
            Some(json)
        );
        assert_eq!(extract_png_text_chunk(&embedded, "missing"), None);
    }

    #[test]
    fn png_text_chunk_rejects_invalid_and_truncated_bytes() {
        assert!(embed_png_text_chunk(b"not a png", WORKFLOW_PNG_KEY, "{}").is_err());
        assert_eq!(extract_png_text_chunk(b"not a png", WORKFLOW_PNG_KEY), None);
        assert_eq!(
            extract_png_text_chunk(&minimal_png()[..16], WORKFLOW_PNG_KEY),
            None
        );
    }
}
