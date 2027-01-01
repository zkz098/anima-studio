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

const RIFF_MAGIC: &[u8; 4] = b"RIFF";
const WEBP_MAGIC: &[u8; 4] = b"WEBP";

fn append_riff_chunk(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) -> Result<()> {
    let chunk_len = u32::try_from(payload.len())
        .map_err(|_| anyhow::anyhow!("WebP chunk payload exceeds u32::MAX bytes"))?;
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&chunk_len.to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    Ok(())
}

fn parse_webp_dimensions(fourcc: &[u8], payload: &[u8]) -> Result<(u32, u32, bool)> {
    match fourcc {
        b"VP8L" if payload.len() >= 5 && payload[0] == 0x2f => {
            let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
            let width = (bits & 0x3FFF) + 1;
            let height = ((bits >> 14) & 0x3FFF) + 1;
            let has_alpha = ((bits >> 28) & 1) != 0;
            Ok((width, height, has_alpha))
        }
        b"VP8 " if payload.len() >= 10 => {
            let width = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
            let height = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
            Ok((width, height, false))
        }
        _ => bail!("unsupported WebP bitstream chunk for metadata embedding"),
    }
}

/// Insert an `XMP ` chunk (`key\0value`) into a WebP RIFF container, adding or updating `VP8X`.
pub fn embed_webp_text_chunk(webp_bytes: &[u8], key: &str, value: &str) -> Result<Vec<u8>> {
    if webp_bytes.len() < 12 || &webp_bytes[..4] != RIFF_MAGIC || &webp_bytes[8..12] != WEBP_MAGIC {
        bail!("invalid WebP RIFF header");
    }
    if key.is_empty() || key.contains('\0') {
        bail!("WebP metadata key must be non-empty and contain no NUL bytes");
    }

    let mut xmp_payload = Vec::with_capacity(key.len() + 1 + value.len());
    xmp_payload.extend_from_slice(key.as_bytes());
    xmp_payload.push(0);
    xmp_payload.extend_from_slice(value.as_bytes());

    let mut out = Vec::with_capacity(webp_bytes.len() + 32 + xmp_payload.len());
    out.extend_from_slice(RIFF_MAGIC);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(WEBP_MAGIC);

    if webp_bytes.len() >= 20 && &webp_bytes[12..16] == b"VP8X" {
        out.extend_from_slice(&webp_bytes[12..]);
        if out.len() > 20 {
            // Set bit 2 (0x04) indicating an XMP chunk is present.
            out[20] |= 0x04;
        }
        if (out.len() - 8) % 2 == 1 {
            out.push(0);
        }
    } else {
        if webp_bytes.len() < 20 {
            bail!("truncated WebP bitstream chunk");
        }
        let first_fourcc = &webp_bytes[12..16];
        let first_len = u32::from_le_bytes([
            webp_bytes[16],
            webp_bytes[17],
            webp_bytes[18],
            webp_bytes[19],
        ]) as usize;
        let data_end = 20usize
            .checked_add(first_len)
            .ok_or_else(|| anyhow::anyhow!("WebP chunk length overflow"))?;
        if data_end > webp_bytes.len() {
            bail!("truncated WebP chunk payload");
        }
        let (width, height, has_alpha) =
            parse_webp_dimensions(first_fourcc, &webp_bytes[20..data_end])?;
        let w_m1 = width.saturating_sub(1);
        let h_m1 = height.saturating_sub(1);
        let flags: u8 = 0x04 | if has_alpha { 0x10 } else { 0 };
        let vp8x: [u8; 10] = [
            flags,
            0,
            0,
            0,
            (w_m1 & 0xFF) as u8,
            ((w_m1 >> 8) & 0xFF) as u8,
            ((w_m1 >> 16) & 0xFF) as u8,
            (h_m1 & 0xFF) as u8,
            ((h_m1 >> 8) & 0xFF) as u8,
            ((h_m1 >> 16) & 0xFF) as u8,
        ];
        append_riff_chunk(&mut out, b"VP8X", &vp8x)?;
        out.extend_from_slice(&webp_bytes[12..]);
        if (out.len() - 8) % 2 == 1 {
            out.push(0);
        }
    }

    append_riff_chunk(&mut out, b"XMP ", &xmp_payload)?;
    let riff_size = u32::try_from(out.len() - 8)
        .map_err(|_| anyhow::anyhow!("WebP total size exceeds u32::MAX bytes"))?;
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    Ok(out)
}

/// Walk WebP RIFF chunks safely and return the UTF-8 value for the first matching `XMP ` key.
pub fn extract_webp_text_chunk(webp_bytes: &[u8], key: &str) -> Option<String> {
    if webp_bytes.len() < 12 || &webp_bytes[..4] != RIFF_MAGIC || &webp_bytes[8..12] != WEBP_MAGIC {
        return None;
    }
    let target = key.as_bytes();
    let mut offset = 12usize;
    while offset + 8 <= webp_bytes.len() {
        let fourcc = &webp_bytes[offset..offset + 4];
        let len = u32::from_le_bytes([
            webp_bytes[offset + 4],
            webp_bytes[offset + 5],
            webp_bytes[offset + 6],
            webp_bytes[offset + 7],
        ]) as usize;
        let data_start = offset + 8;
        let data_end = data_start.checked_add(len)?;
        let padded_len = len.checked_add(len & 1)?;
        let next_offset = data_start.checked_add(padded_len)?;
        if data_end > webp_bytes.len() {
            return None;
        }
        if fourcc == b"XMP " {
            let data = &webp_bytes[data_start..data_end];
            if let Some(sep) = data.iter().position(|&b| b == 0)
                && &data[..sep] == target
            {
                return std::str::from_utf8(&data[sep + 1..])
                    .ok()
                    .map(str::to_string);
            }
        }
        offset = next_offset;
    }
    None
}

/// Extract embedded Anima workflow JSON from either a PNG (`tEXt`) or WebP (`XMP `) image buffer.
pub fn extract_workflow_from_image_bytes(bytes: &[u8]) -> Option<String> {
    if bytes.len() >= PNG_SIGNATURE.len() && &bytes[..8] == PNG_SIGNATURE {
        return extract_png_text_chunk(bytes, WORKFLOW_PNG_KEY);
    }
    if bytes.len() >= 12 && &bytes[..4] == RIFF_MAGIC && &bytes[8..12] == WEBP_MAGIC {
        return extract_webp_text_chunk(bytes, WORKFLOW_PNG_KEY);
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

    fn minimal_vp8l_webp() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(RIFF_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(WEBP_MAGIC);
        let bits: u32 = 3 | (5 << 14); // 4x6, no alpha
        let mut vp8l = vec![0x2f];
        vp8l.extend_from_slice(&bits.to_le_bytes());
        append_riff_chunk(&mut out, b"VP8L", &vp8l).expect("append vp8l");
        let sz = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&sz.to_le_bytes());
        out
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
        assert_eq!(
            extract_workflow_from_image_bytes(&embedded).as_deref(),
            Some(json)
        );
        assert_eq!(extract_png_text_chunk(&embedded, "missing"), None);
    }

    #[test]
    fn webp_text_chunk_roundtrip_vp8l_and_existing_vp8x() {
        let json = r#"{"nodes":[],"edges":[]}"#;
        let simple = minimal_vp8l_webp();
        let embedded = embed_webp_text_chunk(&simple, WORKFLOW_PNG_KEY, json).expect("embed vp8l");
        assert_eq!(&embedded[12..16], b"VP8X");
        assert_eq!(embedded[20] & 0x04, 0x04);
        assert_eq!(
            extract_webp_text_chunk(&embedded, WORKFLOW_PNG_KEY).as_deref(),
            Some(json)
        );
        assert_eq!(
            extract_workflow_from_image_bytes(&embedded).as_deref(),
            Some(json)
        );
        assert_eq!(extract_webp_text_chunk(&embedded, "missing"), None);

        // Embedding into an already-VP8X buffer preserves the header and appends metadata.
        let again = embed_webp_text_chunk(&embedded, "other_key", "hello").expect("embed vp8x");
        assert_eq!(
            extract_webp_text_chunk(&again, WORKFLOW_PNG_KEY).as_deref(),
            Some(json)
        );
        assert_eq!(
            extract_webp_text_chunk(&again, "other_key").as_deref(),
            Some("hello")
        );
    }

    #[test]
    fn png_and_webp_reject_invalid_and_truncated_bytes() {
        assert!(embed_png_text_chunk(b"not a png", WORKFLOW_PNG_KEY, "{}").is_err());
        assert_eq!(extract_png_text_chunk(b"not a png", WORKFLOW_PNG_KEY), None);
        assert_eq!(
            extract_png_text_chunk(&minimal_png()[..16], WORKFLOW_PNG_KEY),
            None
        );
        assert!(embed_webp_text_chunk(b"not webp", WORKFLOW_PNG_KEY, "{}").is_err());
        assert_eq!(extract_webp_text_chunk(b"not webp", WORKFLOW_PNG_KEY), None);
        assert_eq!(
            extract_webp_text_chunk(&minimal_vp8l_webp()[..16], WORKFLOW_PNG_KEY),
            None
        );
    }
}
