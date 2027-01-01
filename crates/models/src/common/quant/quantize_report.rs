use std::fmt::Write as _;

use super::quantize::{LayerQuantStatus, QuantizeReport};

impl QuantizeReport {
    /// Format the report as a standalone JSON string without extra dependencies.
    pub fn to_json_string(&self) -> String {
        let mut s = String::with_capacity(256 + self.layers.len() * 140);
        let worst = match &self.worst_layer {
            Some(n) => format!("\"{}\"", json_escape(n)),
            None => "null".to_string(),
        };
        let _ = write!(
            s,
            "{{\n  \"format\": \"{}\",\n  \"quantized_layers\": {},\n  \"mxfp8_layers\": {},\n  \
             \"nvfp4_layers\": {},\n  \"kept_dense_layers\": {},\n  \"total_orig_bytes\": {},\n  \
             \"total_out_bytes\": {},\n  \"mean_sqnr_db\": {},\n  \"min_sqnr_db\": {},\n  \
             \"worst_layer\": {worst},\n  \"elapsed_secs\": {:.4},\n  \"layers\": [\n",
            self.format.as_str(),
            self.quantized_layers,
            self.mxfp8_layers,
            self.nvfp4_layers,
            self.kept_dense_layers,
            self.total_orig_bytes,
            self.total_out_bytes,
            json_opt_f32(Some(self.mean_sqnr_db)),
            json_opt_f32(Some(self.min_sqnr_db)),
            self.elapsed_secs
        );
        for (i, l) in self.layers.iter().enumerate() {
            let (status, reason) = match l.status {
                LayerQuantStatus::Quantized(f) => (f.as_str(), "null".to_string()),
                LayerQuantStatus::KeptDense(r) => ("kept_dense", format!("\"{}\"", r.as_str())),
            };
            let comma = if i + 1 < self.layers.len() { "," } else { "" };
            let _ = writeln!(
                s,
                "    {{\"name\": \"{}\", \"shape\": [{}, {}], \"status\": \"{status}\", \"reason\": {reason}, \
                 \"sqnr_db\": {}, \"rmse\": {}, \"max_abs_err\": {}, \"orig_bytes\": {}, \"out_bytes\": {}}}{comma}",
                json_escape(&l.name),
                l.shape[0],
                l.shape[1],
                json_opt_f32(l.sqnr_db),
                json_opt_f32(l.rmse),
                json_opt_f32(l.max_abs_err),
                l.orig_bytes,
                l.out_bytes
            );
        }
        s.push_str("  ]\n}\n");
        s
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn json_opt_f32(v: Option<f32>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.6}"),
        _ => "null".to_string(),
    }
}
