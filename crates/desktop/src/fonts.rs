use egui::epaint::text::{FontInsert, FontPriority, InsertFontFamily};
use egui::{FontData, FontFamily};

fn register_remixicon(ctx: &egui::Context) {
    ctx.add_font(FontInsert::new(
        "remixicon",
        FontData::from_static(egui_remixicon::FONT),
        vec![InsertFontFamily {
            family: FontFamily::Proportional,
            priority: FontPriority::Lowest,
        }],
    ));
}

#[cfg(any(misans_font_woff2, misans_font_ttf))]
fn register_misans(ctx: &egui::Context, data: FontData) {
    ctx.add_font(FontInsert::new(
        "MiSansVF",
        data,
        vec![
            InsertFontFamily {
                family: FontFamily::Proportional,
                priority: FontPriority::Highest,
            },
            InsertFontFamily {
                family: FontFamily::Monospace,
                priority: FontPriority::Lowest,
            },
        ],
    ));
}

#[cfg_attr(not(misans_font_woff2), allow(dead_code))]
fn decode_woff2_bytes(bytes: &[u8]) -> Result<Vec<u8>, wuff::WuffErr> {
    wuff::decompress_woff2(bytes)
}

pub fn install_fonts(ctx: &egui::Context) {
    #[cfg(misans_font_woff2)]
    {
        let woff2_bytes: &[u8] = include_bytes!(env!("ANIMA_MISANS_EMBED_PATH"));
        match decode_woff2_bytes(woff2_bytes) {
            Ok(ttf_bytes) => {
                register_misans(ctx, FontData::from_owned(ttf_bytes));
                tracing::info!(
                    woff2_bytes = woff2_bytes.len(),
                    "embedded MiSans VF (woff2) font installed"
                );
            }
            Err(err) => {
                tracing::warn!(
                    error = ?err,
                    "failed to decompress embedded MiSans VF woff2; falling back to system fonts"
                );
            }
        }
    }

    #[cfg(misans_font_ttf)]
    {
        let ttf_bytes: &'static [u8] = include_bytes!(env!("ANIMA_MISANS_EMBED_PATH"));
        register_misans(ctx, FontData::from_static(ttf_bytes));
        tracing::info!(
            ttf_bytes = ttf_bytes.len(),
            "embedded MiSans VF (ttf) font installed"
        );
    }

    #[cfg(not(any(misans_font_woff2, misans_font_ttf)))]
    {
        tracing::info!("MiSans VF font not embedded; using system fonts");
    }

    register_remixicon(ctx);
}
