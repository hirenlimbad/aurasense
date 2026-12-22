use std::io::BufWriter;

use chrono::Utc;
use printpdf::{
    BuiltinFont, Color, IndirectFontRef, Mm, PdfDocument, PdfLayerReference, Point, Polygon, Rect,
    Rgb,
};
use serde_json::Value;

use crate::models::ExportPdfPayload;

const PAGE_W: f32 = 210.0;
const PAGE_H: f32 = 297.0;
const MARGIN_L: f32 = 16.0;
const MARGIN_R: f32 = 16.0;
const MARGIN_B: f32 = 16.0;
const CONTENT_W: f32 = PAGE_W - MARGIN_L - MARGIN_R;

struct PdfCursor {
    doc: printpdf::PdfDocumentReference,
    layer: PdfLayerReference,
    y: f32,
    page_num: usize,
    font_reg: IndirectFontRef,
    font_bold: IndirectFontRef,
    font_mono: IndirectFontRef,
    title: String,
}

impl PdfCursor {
    fn new(title: &str) -> Result<Self, String> {
        let (doc, page1, layer1) = PdfDocument::new(
            sanitize(title),
            Mm(PAGE_W),
            Mm(PAGE_H),
            "Layer 1",
        );
        let font_reg = doc
            .add_builtin_font(BuiltinFont::Helvetica)
            .map_err(|e| e.to_string())?;
        let font_bold = doc
            .add_builtin_font(BuiltinFont::HelveticaBold)
            .map_err(|e| e.to_string())?;
        let font_mono = doc
            .add_builtin_font(BuiltinFont::Courier)
            .map_err(|e| e.to_string())?;
        let layer = doc.get_page(page1).get_layer(layer1);
        Ok(Self {
            doc,
            layer,
            y: PAGE_H - 18.0,
            page_num: 1,
            font_reg,
            font_bold,
            font_mono,
            title: sanitize(title),
        })
    }

    fn ensure_space(&mut self, needed_mm: f32) {
        if self.y - needed_mm < MARGIN_B + 8.0 {
            self.draw_footer();
            let (p, l) = self.doc.add_page(Mm(PAGE_W), Mm(PAGE_H), "Layer 1");
            self.layer = self.doc.get_page(p).get_layer(l);
            self.page_num += 1;
            self.y = PAGE_H - 18.0;
            // Continuation header
            self.layer.set_fill_color(Color::Rgb(Rgb::new(0.45, 0.48, 0.55, None)));
            self.layer.use_text(
                format!("{} - Formulation Technical Dossier (cont.)", self.title),
                8.0,
                Mm(MARGIN_L),
                Mm(self.y),
                &self.font_reg,
            );
            self.y -= 6.0;
            self.h_rule(0.2, (0.82, 0.85, 0.89));
            self.y -= 6.0;
        }
    }

    fn draw_footer(&self) {
        self.layer.set_fill_color(Color::Rgb(Rgb::new(0.45, 0.48, 0.55, None)));
        self.layer.use_text(
            format!(
                "AuraSense Olfactory Studio  |  Generated {} UTC  |  Page {}",
                Utc::now().format("%Y-%m-%d %H:%M"),
                self.page_num
            ),
            7.5,
            Mm(MARGIN_L),
            Mm(9.5),
            &self.font_reg,
        );
    }

    fn fill_rect(&self, x: f32, y_bottom: f32, w: f32, h: f32, rgb: (f32, f32, f32)) {
        self.layer
            .set_fill_color(Color::Rgb(Rgb::new(rgb.0, rgb.1, rgb.2, None)));
        self.layer.set_outline_thickness(0.0);
        let rect = Rect::new(Mm(x), Mm(y_bottom), Mm(x + w), Mm(y_bottom + h));
        self.layer.add_rect(rect);
    }

    fn h_rule(&self, thickness_pt: f32, rgb: (f32, f32, f32)) {
        self.layer
            .set_outline_color(Color::Rgb(Rgb::new(rgb.0, rgb.1, rgb.2, None)));
        self.layer.set_outline_thickness(thickness_pt);
        let line = printpdf::Line {
            points: vec![
                (printpdf::Point::new(Mm(MARGIN_L), Mm(self.y)), false),
                (
                    printpdf::Point::new(Mm(MARGIN_L + CONTENT_W), Mm(self.y)),
                    false,
                ),
            ],
            is_closed: false,
        };
        self.layer.add_line(line);
    }

    fn section_heading(&mut self, text: &str) {
        self.ensure_space(14.0);
        self.y -= 2.0;
        self.layer
            .set_fill_color(Color::Rgb(Rgb::new(0.11, 0.14, 0.23, None)));
        self.layer.use_text(
            sanitize(text),
            10.5,
            Mm(MARGIN_L),
            Mm(self.y),
            &self.font_bold,
        );
        self.y -= 2.2;
        self.h_rule(0.5, (0.31, 0.27, 0.90));
        self.y -= 5.0;
    }

    fn text_wrapped(&mut self, text: &str, size_pt: f32, max_chars: usize, rgb: (f32, f32, f32), bold: bool) {
        let font = if bold { self.font_bold.clone() } else { self.font_reg.clone() };
        let line_h = size_pt * 0.44 + 1.0;
        for line in wrap_text(&sanitize(text), max_chars) {
            self.ensure_space(line_h + 2.0);
            self.layer
                .set_fill_color(Color::Rgb(Rgb::new(rgb.0, rgb.1, rgb.2, None)));
            self.layer
                .use_text(line, size_pt, Mm(MARGIN_L), Mm(self.y), &font);
            self.y -= line_h;
        }
    }
}

pub fn generate_scent_pdf(payload: &ExportPdfPayload) -> Result<Vec<u8>, String> {
    let mut pdf = PdfCursor::new(&payload.name)?;

    // Top Enterprise Banner
    let banner_h = 24.0;
    pdf.fill_rect(
        MARGIN_L,
        pdf.y - banner_h + 4.0,
        CONTENT_W,
        banner_h,
        (0.08, 0.11, 0.20),
    );
    pdf.layer
        .set_fill_color(Color::Rgb(Rgb::new(0.68, 0.73, 0.95, None)));
    pdf.layer.use_text(
        "AURASENSE OLFACTORY STUDIO  |  FORMULATION TECHNICAL DOSSIER",
        8.0,
        Mm(MARGIN_L + 5.0),
        Mm(pdf.y - 2.0),
        &pdf.font_bold,
    );
    pdf.layer
        .set_fill_color(Color::Rgb(Rgb::new(1.0, 1.0, 1.0, None)));
    pdf.layer.use_text(
        truncate(&sanitize(&payload.name), 56),
        15.5,
        Mm(MARGIN_L + 5.0),
        Mm(pdf.y - 10.5),
        &pdf.font_bold,
    );
    pdf.layer
        .set_fill_color(Color::Rgb(Rgb::new(0.80, 0.84, 0.92, None)));
    pdf.layer.use_text(
        format!(
            "Generated: {} UTC   |   Ingredients: {}   |   Substrate: {}",
            Utc::now().format("%Y-%m-%d %H:%M"),
            payload.ingredients.len(),
            human_substrate(&payload.substrate)
        ),
        8.2,
        Mm(MARGIN_L + 5.0),
        Mm(pdf.y - 16.5),
        &pdf.font_reg,
    );
    pdf.y -= banner_h + 4.0;

    if !payload.description.trim().is_empty() {
        pdf.text_wrapped(&payload.description, 9.0, 102, (0.28, 0.32, 0.40), false);
        pdf.y -= 2.0;
    }

    // Section 1: Formulation Configuration
    pdf.section_heading("1. Formulation Configuration & Profile");
    let kv_rows = [
        ("Application Category", human_application(&payload.application_type)),
        ("Target Gender", human_gender(&payload.gender)),
        ("Target Age Group", human_age(&payload.age_group)),
        ("Evaluation Substrate", human_substrate(&payload.substrate)),
        ("Calibration Lexicon", human_observer(&payload.observer_id)),
        (
            "Estimated Longevity",
            if payload.longevity_hours > 0.0 {
                format!("{:.1} h", payload.longevity_hours)
            } else {
                "Derived from trajectory".to_string()
            },
        ),
    ];

    for pair in kv_rows.chunks(2) {
        pdf.ensure_space(10.0);
        for (idx, (k, v)) in pair.iter().enumerate() {
            let x = MARGIN_L + (idx as f32) * (CONTENT_W * 0.5);
            pdf.fill_rect(x, pdf.y - 4.0, CONTENT_W * 0.48, 8.5, (0.96, 0.97, 0.99));
            pdf.layer
                .set_fill_color(Color::Rgb(Rgb::new(0.40, 0.45, 0.54, None)));
            pdf.layer
                .use_text(sanitize(k), 7.5, Mm(x + 2.5), Mm(pdf.y + 1.5), &pdf.font_bold);
            pdf.layer
                .set_fill_color(Color::Rgb(Rgb::new(0.09, 0.12, 0.20, None)));
            pdf.layer.use_text(
                truncate(&sanitize(v), 42),
                8.8,
                Mm(x + 2.5),
                Mm(pdf.y - 2.4),
                &pdf.font_reg,
            );
        }
        pdf.y -= 10.5;
    }

    // Section 2: Note Architecture
    pdf.section_heading("2. Olfactory Note Architecture");
    let phases = [
        ("Top Notes (Opening)", &payload.summary_top, (0.95, 0.96, 1.0)),
        ("Heart Notes (Core)", &payload.summary_heart, (0.95, 0.97, 0.99)),
        ("Base Notes (Drydown)", &payload.summary_base, (0.97, 0.96, 0.99)),
    ];
    pdf.ensure_space(16.0);
    let col_w = (CONTENT_W - 6.0) / 3.0;
    for (idx, (label, val, bg)) in phases.iter().enumerate() {
        let x = MARGIN_L + (idx as f32) * (col_w + 3.0);
        pdf.fill_rect(x, pdf.y - 8.5, col_w, 13.5, *bg);
        pdf.layer
            .set_fill_color(Color::Rgb(Rgb::new(0.31, 0.27, 0.90, None)));
        pdf.layer
            .use_text(*label, 7.5, Mm(x + 2.5), Mm(pdf.y + 1.8), &pdf.font_bold);
        pdf.layer
            .set_fill_color(Color::Rgb(Rgb::new(0.10, 0.12, 0.20, None)));
        let display_val = if val.trim().is_empty() { "Pending simulation" } else { val.as_str() };
        pdf.layer.use_text(
            truncate(&sanitize(display_val), 28),
            9.2,
            Mm(x + 2.5),
            Mm(pdf.y - 4.2),
            &pdf.font_bold,
        );
    }
    pdf.y -= 13.5;

    if !payload.summary_text.trim().is_empty() {
        pdf.text_wrapped(
            &format!("Trajectory Summary: {}", payload.summary_text),
            8.8,
            102,
            (0.20, 0.24, 0.32),
            false,
        );
        pdf.y -= 2.0;
    }

    // Section 3: Scent Evolution Curve (Vector Chart)
    let mut next_sec = 3usize;
    if let Some(pred) = &payload.prediction {
        if draw_evolution_curve_section(&mut pdf, pred, next_sec) {
            next_sec += 1;
        }
    }

    // Formula Composition
    pdf.section_heading(&format!("{next_sec}. Formula Composition"));
    next_sec += 1;
    pdf.ensure_space(10.0);
    pdf.fill_rect(MARGIN_L, pdf.y - 2.0, CONTENT_W, 6.2, (0.91, 0.93, 0.96));
    pdf.layer
        .set_fill_color(Color::Rgb(Rgb::new(0.15, 0.18, 0.27, None)));
    pdf.layer.use_text("#", 8.0, Mm(MARGIN_L + 2.0), Mm(pdf.y), &pdf.font_bold);
    pdf.layer.use_text("Ingredient Name", 8.0, Mm(MARGIN_L + 10.0), Mm(pdf.y), &pdf.font_bold);
    pdf.layer.use_text("SMILES Structure", 8.0, Mm(MARGIN_L + 66.0), Mm(pdf.y), &pdf.font_bold);
    pdf.layer.use_text("Tier", 8.0, Mm(MARGIN_L + 136.0), Mm(pdf.y), &pdf.font_bold);
    pdf.layer.use_text("Ratio %", 8.0, Mm(MARGIN_L + 158.0), Mm(pdf.y), &pdf.font_bold);
    pdf.y -= 6.5;

    let total_ratio: f64 = payload.ingredients.iter().map(|i| i.ratio.max(0.0)).sum();
    let norm_div = if total_ratio > 0.0 { total_ratio } else { 1.0 };

    for (idx, ing) in payload.ingredients.iter().enumerate() {
        pdf.ensure_space(6.5);
        if idx % 2 == 1 {
            pdf.fill_rect(MARGIN_L, pdf.y - 1.6, CONTENT_W, 5.2, (0.98, 0.985, 0.995));
        }
        let pct = (ing.ratio.max(0.0) / norm_div) * 100.0;
        pdf.layer
            .set_fill_color(Color::Rgb(Rgb::new(0.15, 0.18, 0.25, None)));
        pdf.layer.use_text(format!("{}", idx + 1), 8.2, Mm(MARGIN_L + 2.0), Mm(pdf.y), &pdf.font_reg);
        pdf.layer.use_text(
            truncate(&sanitize(&ing.name), 30),
            8.2,
            Mm(MARGIN_L + 10.0),
            Mm(pdf.y),
            &pdf.font_bold,
        );
        pdf.layer.use_text(
            truncate(&sanitize(&ing.smiles), 38),
            7.4,
            Mm(MARGIN_L + 66.0),
            Mm(pdf.y),
            &pdf.font_mono,
        );
        pdf.layer.use_text(
            sanitize(&ing.tier.to_uppercase()),
            7.8,
            Mm(MARGIN_L + 136.0),
            Mm(pdf.y),
            &pdf.font_reg,
        );
        pdf.layer.use_text(
            format!("{pct:.2}%"),
            8.2,
            Mm(MARGIN_L + 158.0),
            Mm(pdf.y),
            &pdf.font_bold,
        );
        pdf.y -= 5.4;
    }

    // Time-Resolved Scent Evolution & Telemetry
    if let Some(pred) = &payload.prediction {
        if let Some(snaps) = pred.get("snapshots").and_then(|v| v.as_array()) {
            if !snaps.is_empty() {
                pdf.section_heading(&format!("{next_sec}. Time-Resolved Scent Evolution & Drydown Telemetry"));
                pdf.ensure_space(10.0);
                pdf.fill_rect(MARGIN_L, pdf.y - 2.0, CONTENT_W, 6.2, (0.91, 0.93, 0.96));
                pdf.layer
                    .set_fill_color(Color::Rgb(Rgb::new(0.15, 0.18, 0.27, None)));
                pdf.layer.use_text("Time", 7.8, Mm(MARGIN_L + 2.0), Mm(pdf.y), &pdf.font_bold);
                pdf.layer.use_text("Dominant Scent", 7.8, Mm(MARGIN_L + 18.0), Mm(pdf.y), &pdf.font_bold);
                pdf.layer.use_text("Active Notes", 7.8, Mm(MARGIN_L + 64.0), Mm(pdf.y), &pdf.font_bold);
                pdf.layer.use_text("Dominant Vapor", 7.8, Mm(MARGIN_L + 114.0), Mm(pdf.y), &pdf.font_bold);
                pdf.layer.use_text("Int%", 7.8, Mm(MARGIN_L + 148.0), Mm(pdf.y), &pdf.font_bold);
                pdf.layer.use_text("Ox%", 7.8, Mm(MARGIN_L + 163.0), Mm(pdf.y), &pdf.font_bold);
                pdf.y -= 6.5;

                for (idx, snap) in snaps.iter().enumerate() {
                    pdf.ensure_space(6.0);
                    if idx % 2 == 1 {
                        pdf.fill_rect(MARGIN_L, pdf.y - 1.5, CONTENT_W, 5.2, (0.98, 0.985, 0.995));
                    }
                    let t_hr = snap.get("time_hours").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let dom_scent = snap
                        .pointer("/dominant_single_scent/smell_name")
                        .or_else(|| snap.pointer("/dominant_single_scent/label"))
                        .or_else(|| snap.pointer("/dominant_single_scent/tag_name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("-");
                    let intensity = snap
                        .pointer("/dominant_single_scent/intensity_pct")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    let dom_vapor = snap
                        .get("dominant_component")
                        .and_then(|v| v.as_str())
                        .unwrap_or("-");
                    let autox = snap
                        .get("autoxidation_level")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0)
                        * 100.0;
                    let active_notes = extract_active_tags(snap);

                    pdf.layer
                        .set_fill_color(Color::Rgb(Rgb::new(0.14, 0.16, 0.24, None)));
                    pdf.layer.use_text(format!("{t_hr:.2}h"), 7.8, Mm(MARGIN_L + 2.0), Mm(pdf.y), &pdf.font_reg);
                    pdf.layer.use_text(
                        truncate(&sanitize(dom_scent), 24),
                        7.8,
                        Mm(MARGIN_L + 18.0),
                        Mm(pdf.y),
                        &pdf.font_bold,
                    );
                    pdf.layer.use_text(
                        truncate(&sanitize(&active_notes), 28),
                        7.4,
                        Mm(MARGIN_L + 64.0),
                        Mm(pdf.y),
                        &pdf.font_reg,
                    );
                    pdf.layer.use_text(
                        truncate(&sanitize(dom_vapor), 18),
                        7.6,
                        Mm(MARGIN_L + 114.0),
                        Mm(pdf.y),
                        &pdf.font_reg,
                    );
                    pdf.layer.use_text(
                        format!("{intensity:.0}%"),
                        7.8,
                        Mm(MARGIN_L + 148.0),
                        Mm(pdf.y),
                        &pdf.font_reg,
                    );
                    pdf.layer.use_text(
                        format!("{autox:.1}%"),
                        7.8,
                        Mm(MARGIN_L + 163.0),
                        Mm(pdf.y),
                        &pdf.font_reg,
                    );
                    pdf.y -= 5.2;
                }
            }
        }
    }

    pdf.draw_footer();
    let mut buf = Vec::new();
    {
        let mut writer = BufWriter::new(&mut buf);
        pdf.doc.save(&mut writer).map_err(|e| e.to_string())?;
    }
    Ok(buf)
}

fn extract_active_tags(snap: &Value) -> String {
    if let Some(arr) = snap.get("active_tags").and_then(|v| v.as_array()) {
        let names: Vec<String> = arr
            .iter()
            .take(3)
            .filter_map(|t| t.get("tag_name").and_then(|n| n.as_str()))
            .map(|s| s.replace(" Note", ""))
            .collect();
        if names.is_empty() {
            "Sub-threshold".to_string()
        } else {
            names.join(", ")
        }
    } else {
        "-".to_string()
    }
}

fn sanitize(s: &str) -> String {
    s.replace('µ', "u")
        .replace('μ', "u")
        .replace('°', " deg ")
        .replace('—', "-")
        .replace('–', "-")
        .replace('→', "->")
        .replace('≥', ">=")
        .replace('≤', "<=")
        .replace('₁', "1")
        .replace('₀', "0")
        .replace('α', "alpha")
        .replace('✓', "*")
        .chars()
        .map(|c| if c.is_ascii() && !c.is_control() { c } else if c == '\n' || c == '\t' { ' ' } else { '?' })
        .collect()
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{cut}...")
    }
}

fn wrap_text(text: &str, max_chars: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.len() + 1 + word.len() <= max_chars {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn human_application(s: &str) -> String {
    match s {
        "fine_fragrance" => "Fine Fragrance (Perfume)".to_string(),
        "personal_care" => "Personal Care & Cosmetics".to_string(),
        "home_care" => "Home & Air Care".to_string(),
        "industrial_odorant" => "Industrial / Safety Odorant (e.g. LPG)".to_string(),
        "aroma_chemical" => "Aroma Chemical / Raw Material".to_string(),
        other => other.to_string(),
    }
}

fn human_gender(s: &str) -> String {
    match s {
        "unspecified" | "" => "Not Specified".to_string(),
        "unisex" => "Unisex".to_string(),
        "feminine" => "Feminine".to_string(),
        "masculine" => "Masculine".to_string(),
        other => other.to_string(),
    }
}

fn human_age(s: &str) -> String {
    match s {
        "unspecified" | "" => "Not Specified".to_string(),
        "youth" => "Youth (13-24)".to_string(),
        "adult" => "Adult (25-44)".to_string(),
        "mature" => "Mature (45+)".to_string(),
        "all" => "All Age Groups".to_string(),
        other => other.to_string(),
    }
}

fn human_substrate(s: &str) -> String {
    match s {
        "blotter" => "Paper Blotter (25 deg C)".to_string(),
        "skin" => "Human Skin (32 deg C)".to_string(),
        "glass" => "Inert Glass Slide (25 deg C)".to_string(),
        other => other.to_string(),
    }
}

fn human_observer(s: &str) -> String {
    match s {
        "multi_source" => "Universal Multi-Source Ensemble".to_string(),
        "tgsc_substantivity" => "Perfumer Substantivity Lexicon".to_string(),
        "dream_consensus" => "Human Consensus Panel".to_string(),
        "attar_natural" => "Traditional Natural Distillation".to_string(),
        other => other.to_string(),
    }
}

fn draw_evolution_curve_section(pdf: &mut PdfCursor, pred: &Value, sec_num: usize) -> bool {
    let snaps = match pred.get("snapshots").and_then(|v| v.as_array()) {
        Some(a) if a.len() >= 2 => a,
        _ => return false,
    };

    struct Pt {
        t: f32,
        inten: f32,
        smell: String,
        rgb: (f32, f32, f32),
        x: f32,
        y: f32,
    }

    let mut raw_pts: Vec<Pt> = Vec::with_capacity(snaps.len());
    let mut max_t = 0.0_f32;
    for s in snaps {
        let t = s.get("time_hours").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        if t > max_t {
            max_t = t;
        }
        let inten = s
            .pointer("/dominant_single_scent/intensity_pct")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let smell = s
            .pointer("/dominant_single_scent/smell_name")
            .or_else(|| s.pointer("/dominant_single_scent/label"))
            .or_else(|| s.pointer("/dominant_single_scent/tag_name"))
            .and_then(|v| v.as_str())
            .unwrap_or("Faded")
            .to_string();
        let rgb = if inten <= 0.0 {
            (0.58, 0.64, 0.72)
        } else {
            family_rgb(&smell)
        };
        raw_pts.push(Pt {
            t,
            inten: inten.clamp(0.0, 100.0),
            smell,
            rgb,
            x: 0.0,
            y: 0.0,
        });
    }
    raw_pts.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
    let distinct_palette: [(f32, f32, f32); 7] = [
        (0.98, 0.45, 0.09), // Orange
        (0.91, 0.28, 0.56), // Rose
        (0.31, 0.27, 0.90), // Indigo
        (0.05, 0.59, 0.41), // Emerald
        (0.85, 0.47, 0.02), // Amber
        (0.02, 0.65, 0.78), // Cyan
        (0.49, 0.23, 0.93), // Violet
    ];
    let mut prev_smell = String::new();
    let mut prev_rgb: Option<(f32, f32, f32)> = None;
    let mut pal_idx = 0usize;
    for p in &mut raw_pts {
        if p.smell != prev_smell {
            if p.inten > 0.0 {
                let mut c = blended_family_rgb(&p.smell);
                if let Some(pr) = prev_rgb {
                    let dist = (c.0 - pr.0).abs() + (c.1 - pr.1).abs() + (c.2 - pr.2).abs();
                    if dist < 0.28 {
                        for _ in 0..distinct_palette.len() {
                            let cand = distinct_palette[pal_idx % distinct_palette.len()];
                            pal_idx += 1;
                            let d2 = (cand.0 - pr.0).abs() + (cand.1 - pr.1).abs() + (cand.2 - pr.2).abs();
                            if d2 >= 0.35 {
                                c = cand;
                                break;
                            }
                        }
                    }
                }
                p.rgb = c;
            }
            prev_smell = p.smell.clone();
            prev_rgb = Some(p.rgb);
        } else if let Some(pr) = prev_rgb {
            p.rgb = pr;
        }
    }
    let axis_max = max_t.max(0.5);

    pdf.section_heading(&format!("{sec_num}. Scent Evolution Curve"));
    let total_block_h = 68.0_f32;
    pdf.ensure_space(total_block_h);

    let box_x = MARGIN_L;
    let box_w = CONTENT_W;
    let box_h = 54.0_f32;
    let box_y = pdf.y - box_h;

    // Subtle chart frame
    pdf.fill_rect(box_x, box_y, box_w, box_h, (0.985, 0.99, 0.998));

    let pad_l = 24.0_f32;
    let pad_r = 7.0_f32;
    let pad_b = 8.0_f32;
    let pad_t = 6.0_f32;
    let plot_x = box_x + pad_l;
    let plot_w = box_w - pad_l - pad_r;
    let plot_y0 = box_y + pad_b;
    let plot_h = box_h - pad_b - pad_t;

    let y_levels = [
        (85.0_f32, "Very Strong"),
        (65.0_f32, "Strong"),
        (45.0_f32, "Moderate"),
        (20.0_f32, "Light"),
        (5.0_f32, "Barely There"),
    ];
    for (val, label) in y_levels {
        let yy = plot_y0 + (val / 100.0) * plot_h;
        pdf.layer
            .set_outline_color(Color::Rgb(Rgb::new(0.86, 0.88, 0.92, None)));
        pdf.layer.set_outline_thickness(0.35);
        pdf.layer.add_line(printpdf::Line {
            points: vec![
                (Point::new(Mm(plot_x), Mm(yy)), false),
                (Point::new(Mm(plot_x + plot_w), Mm(yy)), false),
            ],
            is_closed: false,
        });
        pdf.layer
            .set_fill_color(Color::Rgb(Rgb::new(0.42, 0.46, 0.54, None)));
        pdf.layer.use_text(
            label,
            6.5,
            Mm(box_x + 2.0),
            Mm(yy - 0.8),
            &pdf.font_reg,
        );
    }

    // Baseline
    pdf.layer
        .set_outline_color(Color::Rgb(Rgb::new(0.68, 0.72, 0.78, None)));
    pdf.layer.set_outline_thickness(0.5);
    pdf.layer.add_line(printpdf::Line {
        points: vec![
            (Point::new(Mm(plot_x), Mm(plot_y0)), false),
            (Point::new(Mm(plot_x + plot_w), Mm(plot_y0)), false),
        ],
        is_closed: false,
    });

    for p in &mut raw_pts {
        let frac = (p.t / axis_max).clamp(0.0, 1.0).powf(0.45);
        p.x = plot_x + plot_w * frac;
        p.y = plot_y0 + (p.inten / 100.0) * plot_h;
    }

    // Group contiguous segments with same scent profile into unified seamless polygons & curves
    struct Run {
        start: usize,
        end: usize, // inclusive segment end point index
        smell: String,
        rgb: (f32, f32, f32),
    }
    let mut runs: Vec<Run> = Vec::new();
    for i in 0..raw_pts.len().saturating_sub(1) {
        if let Some(last) = runs.last_mut() {
            if last.smell == raw_pts[i].smell {
                last.end = i + 1;
                continue;
            }
        }
        runs.push(Run {
            start: i,
            end: i + 1,
            smell: raw_pts[i].smell.clone(),
            rgb: raw_pts[i].rgb,
        });
    }

    for run in &runs {
        let mut all_curve_pts: Vec<(f32, f32)> = Vec::new();
        for i in run.start..run.end {
            let p1 = &raw_pts[i];
            let p2 = &raw_pts[i + 1];
            let cx = (p1.x + p2.x) * 0.5;
            let steps = 12usize;
            let start_s = if i == run.start { 0 } else { 1 };
            for s in start_s..=steps {
                let u = s as f32 / steps as f32;
                let om = 1.0 - u;
                let bx = om * om * om * p1.x
                    + 3.0 * om * om * u * cx
                    + 3.0 * om * u * u * cx
                    + u * u * u * p2.x;
                let by = om * om * om * p1.y
                    + 3.0 * om * om * u * p1.y
                    + 3.0 * om * u * u * p2.y
                    + u * u * u * p2.y;
                all_curve_pts.push((bx, by));
            }
        }
        if all_curve_pts.len() < 2 {
            continue;
        }

        let tint = (
            0.84 + run.rgb.0 * 0.16,
            0.84 + run.rgb.1 * 0.16,
            0.84 + run.rgb.2 * 0.16,
        );
        let x0 = raw_pts[run.start].x;
        let x1 = raw_pts[run.end].x;
        let mut poly_rings = Vec::with_capacity(all_curve_pts.len() + 2);
        for &(bx, by) in &all_curve_pts {
            poly_rings.push((Point::new(Mm(bx), Mm(by)), false));
        }
        poly_rings.push((Point::new(Mm(x1), Mm(plot_y0)), false));
        poly_rings.push((Point::new(Mm(x0), Mm(plot_y0)), false));

        pdf.layer
            .set_fill_color(Color::Rgb(Rgb::new(tint.0, tint.1, tint.2, None)));
        pdf.layer.set_outline_thickness(0.0);
        pdf.layer.add_polygon(Polygon {
            rings: vec![poly_rings],
            mode: printpdf::path::PaintMode::Fill,
            winding_order: printpdf::path::WindingOrder::NonZero,
        });

        // Colored stroke on top
        pdf.layer
            .set_outline_color(Color::Rgb(Rgb::new(run.rgb.0, run.rgb.1, run.rgb.2, None)));
        pdf.layer.set_outline_thickness(1.8);
        let line_pts = all_curve_pts
            .iter()
            .map(|&(bx, by)| (Point::new(Mm(bx), Mm(by)), false))
            .collect();
        pdf.layer.add_line(printpdf::Line {
            points: line_pts,
            is_closed: false,
        });

        // Draw scent name inside each colored zone (stripped cleanly if narrow)
        let seg_w = x1 - x0;
        let mut sum_y = 0.0_f32;
        let mut min_h = f32::INFINITY;
        let cnt = (run.end - run.start + 1) as f32;
        for k in run.start..=run.end {
            let py = raw_pts[k].y;
            sum_y += py;
            min_h = min_h.min(py - plot_y0);
        }
        let avg_y = sum_y / cnt;
        if seg_w >= 14.0 && min_h >= 6.0 && !run.smell.to_lowercase().contains("faded") {
            let max_chars = ((seg_w - 4.0) / 1.55).floor().max(4.0) as usize;
            let lbl = truncate(&sanitize(&run.smell), max_chars);
            let approx_w = (lbl.len() as f32) * 1.48;
            let lx = ((x0 + x1) * 0.5 - approx_w * 0.5).clamp(x0 + 1.5, (x1 - approx_w - 1.5).max(x0 + 1.5));
            let ly = ((avg_y + plot_y0) * 0.5).clamp(plot_y0 + 2.5, avg_y - 2.0);
            pdf.layer
                .set_fill_color(Color::Rgb(Rgb::new(run.rgb.0 * 0.72, run.rgb.1 * 0.72, run.rgb.2 * 0.72, None)));
            pdf.layer
                .use_text(lbl, 6.8, Mm(lx), Mm(ly), &pdf.font_bold);
        }
    }

    // Draw nodes and non-overlapping X-axis time labels
    let mut last_lbl_x = -100.0_f32;
    for (idx, p) in raw_pts.iter().enumerate() {
        pdf.fill_rect(p.x - 0.85, p.y - 0.85, 1.7, 1.7, p.rgb);
        let is_last = idx + 1 == raw_pts.len();
        if idx == 0 || is_last || (p.x - last_lbl_x >= 11.0 && (plot_x + plot_w - p.x) >= 9.0) {
            let lbl = if p.t <= 0.001 {
                "0h".to_string()
            } else if p.t < 1.0 {
                format!("{}m", (p.t * 60.0).round() as i32)
            } else if (p.t - p.t.round()).abs() < 0.05 {
                format!("{}h", p.t.round() as i32)
            } else {
                format!("{:.1}h", p.t)
            };
            pdf.layer
                .set_fill_color(Color::Rgb(Rgb::new(0.35, 0.39, 0.47, None)));
            pdf.layer.use_text(
                lbl,
                6.8,
                Mm((p.x - 2.2).max(plot_x - 1.0)),
                Mm(box_y + 2.5),
                &pdf.font_reg,
            );
            last_lbl_x = p.x;
        }
    }

    pdf.y = box_y - 4.5;

    // Compact legend of unique scent phases
    let mut seen: Vec<(String, (f32, f32, f32))> = Vec::new();
    for p in &raw_pts {
        if !seen.iter().any(|(name, _)| name == &p.smell) {
            seen.push((p.smell.clone(), p.rgb));
        }
    }
    let mut lx = MARGIN_L;
    for (name, rgb) in seen.iter().take(5) {
        let short_name = truncate(&sanitize(name), 28);
        let item_w = 6.0 + (short_name.len() as f32) * 1.45;
        if lx + item_w > MARGIN_L + CONTENT_W {
            pdf.y -= 4.5;
            lx = MARGIN_L;
        }
        pdf.fill_rect(lx, pdf.y + 0.4, 3.0, 2.0, *rgb);
        pdf.layer
            .set_fill_color(Color::Rgb(Rgb::new(0.22, 0.25, 0.33, None)));
        pdf.layer
            .use_text(short_name, 7.2, Mm(lx + 4.2), Mm(pdf.y + 0.4), &pdf.font_reg);
        lx += item_w + 4.0;
    }
    pdf.y -= 6.0;
    true
}

fn blended_family_rgb(text: &str) -> (f32, f32, f32) {
    if text.contains(" + ") {
        let parts: Vec<&str> = text.split(" + ").map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
        if parts.len() >= 2 {
            let c1 = family_rgb(parts[0]);
            let c2 = family_rgb(parts[1]);
            return ((c1.0 + c2.0) * 0.5, (c1.1 + c2.1) * 0.5, (c1.2 + c2.2) * 0.5);
        }
    }
    family_rgb(text)
}

fn family_rgb(text: &str) -> (f32, f32, f32) {
    let t = text.to_lowercase();
    if t.contains("lemon") { return (0.92, 0.70, 0.03); }
    if t.contains("bergamot") { return (0.98, 0.75, 0.14); }
    if t.contains("citrus") || t.contains("orange") || t.contains("grapefruit") || t.contains("lime") {
        return (0.98, 0.45, 0.09);
    }
    if t.contains("rose") || t.contains("peony") { return (0.93, 0.28, 0.60); }
    if t.contains("jasmine") || t.contains("floral") || t.contains("lavender") { return (0.85, 0.27, 0.94); }
    if t.contains("fruity") || t.contains("berry") || t.contains("peach") || t.contains("apple") {
        return (0.96, 0.25, 0.37);
    }
    if t.contains("green") || t.contains("herbal") || t.contains("mint") { return (0.06, 0.73, 0.51); }
    if t.contains("spicy") || t.contains("clove") || t.contains("cinnamon") { return (0.94, 0.27, 0.27); }
    if t.contains("wood") || t.contains("cedar") || t.contains("sandal") || t.contains("patchouli") {
        return (0.49, 0.23, 0.93);
    }
    if t.contains("vanilla") || t.contains("tonka") || t.contains("coumarin") { return (0.85, 0.47, 0.02); }
    if t.contains("amber") || t.contains("balsamic") || t.contains("sweet") { return (0.71, 0.33, 0.04); }
    if t.contains("musk") || t.contains("animal") { return (0.39, 0.40, 0.95); }
    if t.contains("marine") || t.contains("aquatic") || t.contains("aldehyd") { return (0.02, 0.71, 0.83); }
    if t.contains("sulfur") || t.contains("thiol") { return (0.79, 0.54, 0.02); }
    (0.31, 0.27, 0.90)
}
