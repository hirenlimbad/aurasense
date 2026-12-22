use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabMolecule {
    pub id: String,
    pub name: String,
    pub smiles: String,
    pub tier: String,
    pub category: String,
    pub cas_number: String,
    pub supplier: String,
    pub cost_per_kg: Option<f64>,
    pub mw: Option<f64>,
    pub bp_celsius: Option<f64>,
    pub notes: String,
    pub is_builtin: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsertLabMoleculeRequest {
    pub name: String,
    pub smiles: String,
    #[serde(default = "default_tier")]
    pub tier: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default)]
    pub cas_number: String,
    #[serde(default)]
    pub supplier: String,
    pub cost_per_kg: Option<f64>,
    pub mw: Option<f64>,
    pub bp_celsius: Option<f64>,
    #[serde(default)]
    pub notes: String,
}

fn default_tier() -> String {
    "heart".to_string()
}

fn default_category() -> String {
    "Custom Lab Material".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScentIngredient {
    pub name: String,
    pub smiles: String,
    pub ratio: f64,
    #[serde(default = "default_tier")]
    pub tier: String,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub lab_molecule_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScentRecord {
    pub id: String,
    pub name: String,
    pub description: String,
    pub application_type: String,
    pub gender: String,
    pub age_group: String,
    pub substrate: String,
    pub observer_id: String,
    pub ingredients: Vec<ScentIngredient>,
    pub summary_top: String,
    pub summary_heart: String,
    pub summary_base: String,
    pub summary_text: String,
    pub longevity_hours: f64,
    pub last_prediction: Option<Value>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionPreviewPoint {
    pub t: f64,
    pub intensity_pct: f64,
    pub smell_name: String,
    #[serde(default)]
    pub coarse_parents: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionPreview {
    pub axis_max_hours: f64,
    pub points: Vec<EvolutionPreviewPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScentSummary {
    pub id: String,
    pub name: String,
    pub description: String,
    pub application_type: String,
    pub gender: String,
    pub age_group: String,
    pub substrate: String,
    pub observer_id: String,
    pub ingredients_count: usize,
    pub ingredient_names: Vec<String>,
    pub summary_top: String,
    pub summary_heart: String,
    pub summary_base: String,
    pub summary_text: String,
    pub longevity_hours: f64,
    pub evolution_preview: Option<EvolutionPreview>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SaveScentRequest {
    pub id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_app_type")]
    pub application_type: String,
    #[serde(default = "default_unspecified")]
    pub gender: String,
    #[serde(default = "default_unspecified")]
    pub age_group: String,
    #[serde(default = "default_substrate")]
    pub substrate: String,
    #[serde(default = "default_observer")]
    pub observer_id: String,
    pub ingredients: Vec<ScentIngredient>,
    #[serde(default)]
    pub summary_top: String,
    #[serde(default)]
    pub summary_heart: String,
    #[serde(default)]
    pub summary_base: String,
    #[serde(default)]
    pub summary_text: String,
    #[serde(default)]
    pub longevity_hours: f64,
    pub last_prediction: Option<Value>,
}

fn default_app_type() -> String {
    "fine_fragrance".to_string()
}

fn default_unspecified() -> String {
    "unspecified".to_string()
}

fn default_substrate() -> String {
    "blotter".to_string()
}

fn default_observer() -> String {
    "multi_source".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScentListQuery {
    pub q: Option<String>,
    pub application_type: Option<String>,
    pub gender: Option<String>,
    pub age_group: Option<String>,
    pub substrate: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BulkIdsRequest {
    pub ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExportPdfPayload {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_app_type")]
    pub application_type: String,
    #[serde(default = "default_unspecified")]
    pub gender: String,
    #[serde(default = "default_unspecified")]
    pub age_group: String,
    #[serde(default = "default_substrate")]
    pub substrate: String,
    #[serde(default = "default_observer")]
    pub observer_id: String,
    pub ingredients: Vec<ScentIngredient>,
    #[serde(default)]
    pub summary_top: String,
    #[serde(default)]
    pub summary_heart: String,
    #[serde(default)]
    pub summary_base: String,
    #[serde(default)]
    pub summary_text: String,
    #[serde(default)]
    pub longevity_hours: f64,
    pub prediction: Option<Value>,
}
