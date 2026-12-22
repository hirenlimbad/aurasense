use std::path::Path;
use std::sync::Mutex;

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;
use uuid::Uuid;

use crate::models::{
    EvolutionPreview, EvolutionPreviewPoint, LabMolecule, SaveScentRequest, ScentIngredient,
    ScentListQuery, ScentRecord, ScentSummary, UpsertLabMoleculeRequest,
};

fn find_trajectory_snapshot<'a>(
    trajectory: &'a serde_json::Map<String, Value>,
    t: f64,
) -> Option<&'a Value> {
    let candidates = [
        t.to_string(),
        format!("{t:.1}"),
        format!("{t:.2}"),
        format!("{}", t.round() as i64),
    ];
    for key in &candidates {
        if let Some(snap) = trajectory.get(key) {
            return Some(snap);
        }
    }
    for (k, v) in trajectory {
        if let Ok(parsed) = k.parse::<f64>() {
            if (parsed - t).abs() < 0.005 {
                return Some(v);
            }
        }
    }
    None
}

fn extract_evolution_preview(pred_json: Option<&str>) -> Option<EvolutionPreview> {
    let raw = pred_json?.trim();
    if raw.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_str(raw).ok()?;
    let trajectory = val.get("trajectory")?.as_object()?;
    let mut time_points: Vec<f64> = val
        .get("time_points")?
        .as_array()?
        .iter()
        .filter_map(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .collect();
    if time_points.len() < 2 {
        return None;
    }
    time_points.sort_by(|a, b| a.total_cmp(b));

    let max_tp = time_points.last().copied().unwrap_or(24.0).max(0.01);
    let axis_max_hours = val
        .get("axis_max_hours")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(max_tp);

    let mut points = Vec::new();
    for t in time_points {
        if t > axis_max_hours + 1e-6 {
            continue;
        }
        let Some(snap) = find_trajectory_snapshot(trajectory, t) else {
            continue;
        };
        let dss = snap.get("dominant_single_scent");
        let first_tag = snap
            .get("active_tags")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first());

        let intensity_pct = dss
            .and_then(|d| d.get("intensity_pct"))
            .and_then(|v| v.as_f64())
            .or_else(|| {
                first_tag
                    .and_then(|tag| tag.get("perceived_intensity_pct"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(0.0);

        let smell_name = dss
            .and_then(|d| d.get("smell_name"))
            .and_then(|v| v.as_str())
            .or_else(|| {
                first_tag
                    .and_then(|tag| tag.get("tag_name"))
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("Faded")
            .to_string();

        let coarse_parents = dss
            .and_then(|d| d.get("coarse_parents"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        points.push(EvolutionPreviewPoint {
            t,
            intensity_pct,
            smell_name,
            coarse_parents,
        });
    }

    if points.len() < 2 {
        return None;
    }
    Some(EvolutionPreview {
        axis_max_hours,
        points,
    })
}

pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create database directory: {e}"))?;
        }
        let conn = Connection::open(db_path)
            .map_err(|e| format!("Failed to open SQLite database: {e}"))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            CREATE TABLE IF NOT EXISTS lab_molecules (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                smiles TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'heart',
                category TEXT NOT NULL DEFAULT 'Custom Lab Material',
                cas_number TEXT NOT NULL DEFAULT '',
                supplier TEXT NOT NULL DEFAULT '',
                cost_per_kg REAL,
                mw REAL,
                bp_celsius REAL,
                notes TEXT NOT NULL DEFAULT '',
                is_builtin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scents (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                application_type TEXT NOT NULL DEFAULT 'fine_fragrance',
                gender TEXT NOT NULL DEFAULT 'unspecified',
                age_group TEXT NOT NULL DEFAULT 'unspecified',
                substrate TEXT NOT NULL DEFAULT 'blotter',
                observer_id TEXT NOT NULL DEFAULT 'multi_source',
                ingredients_json TEXT NOT NULL,
                summary_top TEXT NOT NULL DEFAULT '',
                summary_heart TEXT NOT NULL DEFAULT '',
                summary_base TEXT NOT NULL DEFAULT '',
                summary_text TEXT NOT NULL DEFAULT '',
                longevity_hours REAL NOT NULL DEFAULT 0.0,
                last_prediction_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_scents_updated ON scents(updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_lab_mol_name ON lab_molecules(name);
            ",
        )
        .map_err(|e| format!("Failed to initialize database schema: {e}"))?;

        let db = Self {
            conn: Mutex::new(conn),
        };
        db.seed_defaults_if_empty()?;
        Ok(db)
    }

    fn seed_defaults_if_empty(&self) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mol_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM lab_molecules", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;

        let now = Utc::now().to_rfc3339();
        if mol_count == 0 {
            let builtins: &[(&str, &str, &str, &str, &str, Option<f64>, &str)] = &[
                ("Limonene", "CC1=CCC(CC1)C(=C)C", "top", "Citrus Terpene", "5989-27-5", Some(136.24), "Bright expressed citrus peel"),
                ("Citral", "CC(=C)CCC=C(C)C=O", "top", "Citrus Aldehyde", "5392-40-5", Some(152.24), "Sharp lemon-verbena top note"),
                ("Ethyl Butyrate", "CCCC(=O)OCC", "top", "Fruity Ester", "105-54-4", Some(116.16), "Juicy pineapple-apple top ester"),
                ("Isoamyl Acetate", "CC(C)CCOC(=O)C", "top", "Fruity Ester", "123-92-2", Some(130.19), "Crisp pear and banana ester"),
                ("Alpha-Pinene", "CC1=CCC2CC1C2(C)C", "top", "Conifer Terpene", "80-56-8", Some(136.24), "Resinous pine needle opening"),
                ("Eucalyptol", "CC1(C2CCC(O1)(CC2)C)C", "top", "Camphoraceous Oxide", "470-82-6", Some(154.25), "Cooling eucalyptus cineole"),
                ("Octanal", "CCCCCCCC=O", "top", "Aliphatic Aldehyde", "124-13-0", Some(128.21), "Sparkling waxy orange aldehyde"),
                ("Linalool", "CC(=CCCC(C)(C=C)O)C", "heart", "Floral Terpene Alcohol", "78-70-6", Some(154.25), "Fresh lavender-bergamot heart"),
                ("Geraniol", "CC(=CCCC(=CCO)C)C", "heart", "Rosy Alcohol", "106-24-1", Some(154.25), "Sweet dewy damask rose petal"),
                ("2-Phenylethanol", "OCCc1ccccc1", "heart", "Rosy Alcohol", "60-12-8", Some(122.17), "Natural rose water honeyed floral"),
                ("Citronellol", "CC(CCCC(C)CCO)C", "heart", "Rosy Alcohol", "106-22-9", Some(156.27), "Clean fresh rose-geranium"),
                ("Hedione", "COC(=O)CC1C(=O)CCCC1CCC", "heart", "Jasmine Lactone/Ester", "24851-98-7", Some(226.32), "Radiant diffusive jasmine heart"),
                ("Eugenol", "COc1cc(ccc1O)CC=C", "heart", "Spicy Phenol", "97-53-0", Some(164.20), "Warm clove and carnation spice"),
                ("Benzyl Acetate", "CC(=O)OCC1=CC=CC=C1", "heart", "Floral Ester", "140-11-4", Some(150.18), "Fruity jasmine petal ester"),
                ("Calone", "CC1=CC2=C(C=C1)OCC(=O)CO2", "heart", "Marine Ketone", "28940-11-6", Some(178.19), "Crisp ozonic sea-breeze"),
                ("Coumarin", "O=C1OC2=CC=CC=C2C=C1", "base", "Lactone / Tonka", "91-64-5", Some(146.15), "Sweet hay and tonka bean drydown"),
                ("Vanillin", "O=Cc1ccc(O)c(OC)c1", "base", "Gourmand Phenolic Aldehyde", "121-33-5", Some(152.15), "Creamy balsamic vanilla pod"),
                ("Iso E Super", "CC(=O)C1(C)CC(C)C2=C(CCC(C)(C)C2)C1", "base", "Woody Amber Fixative", "54464-57-2", Some(234.38), "Velvety cedarwood ambergris"),
                ("Ambroxan", "CC1(CCCC2(C1CCC3(C2CCC(O3)C)C)C)C", "base", "Ambergris Ether", "6790-58-5", Some(236.40), "Mineral dry ambergris fixative"),
                ("Patchoulol", "CC1CCC2(C(C1)C3(CCC2(C3O)C)C)C", "base", "Earthy Sesquiterpene", "5986-55-0", Some(222.37), "Dark earthy patchouli core"),
                ("Indole", "c1ccc2[nH]ccc2c1", "base", "Animalic / White Floral", "120-72-9", Some(117.15), "Rich narcotic jasmine/animalic"),
                ("Ethanethiol", "CCS", "top", "Industrial / LPG Odorant", "75-08-1", Some(62.13), "High-impact sulfurous warning odorant for LPG"),
                ("Tetrahydrothiophene", "C1CCSC1", "top", "Industrial / Gas Odorant", "110-01-0", Some(88.17), "Standard natural gas pipeline odorant (THT)"),
            ];

            let mut stmt = conn
                .prepare(
                    "INSERT INTO lab_molecules (id, name, smiles, tier, category, cas_number, supplier, cost_per_kg, mw, bp_celsius, notes, is_builtin, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL, ?8, NULL, ?9, 1, ?10, ?11)",
                )
                .map_err(|e| e.to_string())?;
            for (name, smiles, tier, cat, cas, mw, notes) in builtins {
                let id = Uuid::new_v4().to_string();
                stmt.execute(params![
                    id, name, smiles, tier, cat, cas, "Standard Reference", mw, notes, now, now
                ])
                .map_err(|e| e.to_string())?;
            }
        }

        let scent_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM scents", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if scent_count == 0 {
            let starter_scents = vec![
                (
                    "Classic Chypre Accord",
                    "Balanced bergamot-floral-tonka reference formulation",
                    "fine_fragrance",
                    "unisex",
                    "adult",
                    "blotter",
                    serde_json::json!([
                        {"name": "Limonene", "smiles": "CC1=CCC(CC1)C(=C)C", "ratio": 0.50, "tier": "top", "locked": false},
                        {"name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C", "ratio": 0.35, "tier": "heart", "locked": false},
                        {"name": "Coumarin", "smiles": "O=C1OC2=CC=CC=C2C=C1", "ratio": 0.15, "tier": "base", "locked": false}
                    ]),
                    "Citrus",
                    "Floral",
                    "Tonka / Coumarin",
                    "Opens bright citrus, evolves through clean floral heart, settles on warm tonka drydown.",
                    24.0,
                ),
                (
                    "Warm Amber Gourmand",
                    "Rich balsamic vanilla and woody amber drydown",
                    "fine_fragrance",
                    "feminine",
                    "adult",
                    "skin",
                    serde_json::json!([
                        {"name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C", "ratio": 0.35, "tier": "heart", "locked": false},
                        {"name": "Coumarin", "smiles": "O=C1OC2=CC=CC=C2C=C1", "ratio": 0.35, "tier": "base", "locked": false},
                        {"name": "Vanillin", "smiles": "O=Cc1ccc(O)c(OC)c1", "ratio": 0.30, "tier": "base", "locked": false}
                    ]),
                    "Floral",
                    "Tonka / Coumarin",
                    "Gourmand / Sweet",
                    "Soft floral opening transitioning rapidly into persistent coumarin-vanilla warmth.",
                    24.0,
                ),
                (
                    "LPG Leak Warning Blend",
                    "High-detectability sulfurous safety odorant formulation",
                    "industrial_odorant",
                    "unspecified",
                    "all",
                    "glass",
                    serde_json::json!([
                        {"name": "Ethanethiol", "smiles": "CCS", "ratio": 0.70, "tier": "top", "locked": false},
                        {"name": "Tetrahydrothiophene", "smiles": "C1CCSC1", "ratio": 0.30, "tier": "top", "locked": false}
                    ]),
                    "Sulfurous",
                    "Sulfurous",
                    "—",
                    "Immediate high-OAV sulfurous warning signature engineered for rapid leak detection.",
                    4.0,
                ),
            ];

            let mut stmt = conn
                .prepare(
                    "INSERT INTO scents (id, name, description, application_type, gender, age_group, substrate, observer_id, ingredients_json, summary_top, summary_heart, summary_base, summary_text, longevity_hours, last_prediction_json, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'multi_source', ?8, ?9, ?10, ?11, ?12, ?13, NULL, ?14, ?15)",
                )
                .map_err(|e| e.to_string())?;
            for (name, desc, app_type, gender, age, sub, ing_json, st, sh, sb, stxt, long_h) in starter_scents {
                let id = Uuid::new_v4().to_string();
                stmt.execute(params![
                    id,
                    name,
                    desc,
                    app_type,
                    gender,
                    age,
                    sub,
                    ing_json.to_string(),
                    st,
                    sh,
                    sb,
                    stxt,
                    long_h,
                    now,
                    now
                ])
                .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    // ---------------- Lab Molecules ----------------

    pub fn list_lab_molecules(&self, search: Option<&str>) -> Result<Vec<LabMolecule>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let query = match search {
            Some(q) if !q.trim().is_empty() => format!("%{}%", q.trim()),
            _ => String::new(),
        };

        let sql = if query.is_empty() {
            "SELECT id, name, smiles, tier, category, cas_number, supplier, cost_per_kg, mw, bp_celsius, notes, is_builtin, created_at, updated_at
             FROM lab_molecules ORDER BY is_builtin ASC, name COLLATE NOCASE ASC"
        } else {
            "SELECT id, name, smiles, tier, category, cas_number, supplier, cost_per_kg, mw, bp_celsius, notes, is_builtin, created_at, updated_at
             FROM lab_molecules
             WHERE name LIKE ?1 OR smiles LIKE ?1 OR category LIKE ?1 OR cas_number LIKE ?1 OR supplier LIKE ?1 OR notes LIKE ?1
             ORDER BY is_builtin ASC, name COLLATE NOCASE ASC"
        };

        let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
        let mapper = |r: &rusqlite::Row| -> rusqlite::Result<LabMolecule> {
            Ok(LabMolecule {
                id: r.get(0)?,
                name: r.get(1)?,
                smiles: r.get(2)?,
                tier: r.get(3)?,
                category: r.get(4)?,
                cas_number: r.get(5)?,
                supplier: r.get(6)?,
                cost_per_kg: r.get(7)?,
                mw: r.get(8)?,
                bp_celsius: r.get(9)?,
                notes: r.get(10)?,
                is_builtin: r.get::<_, i64>(11)? != 0,
                created_at: r.get(12)?,
                updated_at: r.get(13)?,
            })
        };

        let rows = if query.is_empty() {
            stmt.query_map([], mapper).map_err(|e| e.to_string())?
        } else {
            stmt.query_map(params![query], mapper).map_err(|e| e.to_string())?
        };

        let mut out = Vec::new();
        for item in rows {
            out.push(item.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn create_lab_molecule(&self, req: &UpsertLabMoleculeRequest) -> Result<LabMolecule, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO lab_molecules (id, name, smiles, tier, category, cas_number, supplier, cost_per_kg, mw, bp_celsius, notes, is_builtin, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 0, ?12, ?13)",
            params![
                id,
                req.name.trim(),
                req.smiles.trim(),
                req.tier.trim(),
                req.category.trim(),
                req.cas_number.trim(),
                req.supplier.trim(),
                req.cost_per_kg,
                req.mw,
                req.bp_celsius,
                req.notes.trim(),
                now,
                now
            ],
        )
        .map_err(|e| format!("Could not save lab material (duplicate name or DB error): {e}"))?;

        Ok(LabMolecule {
            id,
            name: req.name.trim().to_string(),
            smiles: req.smiles.trim().to_string(),
            tier: req.tier.trim().to_string(),
            category: req.category.trim().to_string(),
            cas_number: req.cas_number.trim().to_string(),
            supplier: req.supplier.trim().to_string(),
            cost_per_kg: req.cost_per_kg,
            mw: req.mw,
            bp_celsius: req.bp_celsius,
            notes: req.notes.trim().to_string(),
            is_builtin: false,
            created_at: now.clone(),
            updated_at: now,
        })
    }

    pub fn update_lab_molecule(&self, id: &str, req: &UpsertLabMoleculeRequest) -> Result<Option<LabMolecule>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let now = Utc::now().to_rfc3339();
        let changed = conn
            .execute(
                "UPDATE lab_molecules
                 SET name = ?1, smiles = ?2, tier = ?3, category = ?4, cas_number = ?5, supplier = ?6,
                     cost_per_kg = ?7, mw = ?8, bp_celsius = ?9, notes = ?10, updated_at = ?11
                 WHERE id = ?12",
                params![
                    req.name.trim(),
                    req.smiles.trim(),
                    req.tier.trim(),
                    req.category.trim(),
                    req.cas_number.trim(),
                    req.supplier.trim(),
                    req.cost_per_kg,
                    req.mw,
                    req.bp_celsius,
                    req.notes.trim(),
                    now,
                    id
                ],
            )
            .map_err(|e| format!("Failed to update lab material: {e}"))?;

        if changed == 0 {
            return Ok(None);
        }
        let rec = conn
            .query_row(
                "SELECT id, name, smiles, tier, category, cas_number, supplier, cost_per_kg, mw, bp_celsius, notes, is_builtin, created_at, updated_at
                 FROM lab_molecules WHERE id = ?1",
                params![id],
                |r| {
                    Ok(LabMolecule {
                        id: r.get(0)?,
                        name: r.get(1)?,
                        smiles: r.get(2)?,
                        tier: r.get(3)?,
                        category: r.get(4)?,
                        cas_number: r.get(5)?,
                        supplier: r.get(6)?,
                        cost_per_kg: r.get(7)?,
                        mw: r.get(8)?,
                        bp_celsius: r.get(9)?,
                        notes: r.get(10)?,
                        is_builtin: r.get::<_, i64>(11)? != 0,
                        created_at: r.get(12)?,
                        updated_at: r.get(13)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;
        Ok(rec)
    }

    pub fn delete_lab_molecule(&self, id: &str) -> Result<bool, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let changed = conn
            .execute("DELETE FROM lab_molecules WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(changed > 0)
    }

    pub fn bulk_delete_lab_molecules(&self, ids: &[String]) -> Result<usize, String> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        let mut deleted = 0usize;
        for id in ids {
            deleted += tx
                .execute("DELETE FROM lab_molecules WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(deleted)
    }

    // ---------------- Scents Dashboard & Persistence ----------------

    pub fn list_scents(&self, q: &ScentListQuery) -> Result<Vec<ScentSummary>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, description, application_type, gender, age_group, substrate, observer_id,
                        ingredients_json, summary_top, summary_heart, summary_base, summary_text, longevity_hours,
                        created_at, updated_at, last_prediction_json
                 FROM scents ORDER BY updated_at DESC",
            )
            .map_err(|e| e.to_string())?;

        let rows = stmt
            .query_map([], |r| {
                let ing_str: String = r.get(8)?;
                let ings: Vec<ScentIngredient> = serde_json::from_str(&ing_str).unwrap_or_default();
                let ing_names: Vec<String> = ings.iter().map(|i| i.name.clone()).collect();
                let pred_str: Option<String> = r.get(16)?;
                Ok(ScentSummary {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    description: r.get(2)?,
                    application_type: r.get(3)?,
                    gender: r.get(4)?,
                    age_group: r.get(5)?,
                    substrate: r.get(6)?,
                    observer_id: r.get(7)?,
                    ingredients_count: ings.len(),
                    ingredient_names: ing_names,
                    summary_top: r.get(9)?,
                    summary_heart: r.get(10)?,
                    summary_base: r.get(11)?,
                    summary_text: r.get(12)?,
                    longevity_hours: r.get(13)?,
                    evolution_preview: extract_evolution_preview(pred_str.as_deref()),
                    created_at: r.get(14)?,
                    updated_at: r.get(15)?,
                })
            })
            .map_err(|e| e.to_string())?;

        let search_l = q.q.as_deref().unwrap_or("").trim().to_lowercase();
        let app_f = q.application_type.as_deref().unwrap_or("").trim();
        let gen_f = q.gender.as_deref().unwrap_or("").trim();
        let age_f = q.age_group.as_deref().unwrap_or("").trim();
        let sub_f = q.substrate.as_deref().unwrap_or("").trim();

        let mut out = Vec::new();
        for item in rows {
            let s = item.map_err(|e| e.to_string())?;
            if !app_f.is_empty() && app_f != "all" && s.application_type != app_f {
                continue;
            }
            if !gen_f.is_empty() && gen_f != "all" && s.gender != gen_f {
                continue;
            }
            if !age_f.is_empty() && age_f != "all" && s.age_group != age_f {
                continue;
            }
            if !sub_f.is_empty() && sub_f != "all" && s.substrate != sub_f {
                continue;
            }
            if !search_l.is_empty() {
                let hay = format!(
                    "{} {} {} {} {} {} {}",
                    s.name,
                    s.description,
                    s.summary_top,
                    s.summary_heart,
                    s.summary_base,
                    s.summary_text,
                    s.ingredient_names.join(" ")
                )
                .to_lowercase();
                if !hay.contains(&search_l) {
                    continue;
                }
            }
            out.push(s);
        }
        Ok(out)
    }

    pub fn get_scent(&self, id: &str) -> Result<Option<ScentRecord>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let res = conn
            .query_row(
                "SELECT id, name, description, application_type, gender, age_group, substrate, observer_id,
                        ingredients_json, summary_top, summary_heart, summary_base, summary_text, longevity_hours,
                        last_prediction_json, created_at, updated_at
                 FROM scents WHERE id = ?1",
                params![id],
                |r| {
                    let ing_str: String = r.get(8)?;
                    let pred_str: Option<String> = r.get(14)?;
                    let ings: Vec<ScentIngredient> = serde_json::from_str(&ing_str).unwrap_or_default();
                    let pred: Option<Value> = pred_str.and_then(|s| serde_json::from_str(&s).ok());
                    Ok(ScentRecord {
                        id: r.get(0)?,
                        name: r.get(1)?,
                        description: r.get(2)?,
                        application_type: r.get(3)?,
                        gender: r.get(4)?,
                        age_group: r.get(5)?,
                        substrate: r.get(6)?,
                        observer_id: r.get(7)?,
                        ingredients: ings,
                        summary_top: r.get(9)?,
                        summary_heart: r.get(10)?,
                        summary_base: r.get(11)?,
                        summary_text: r.get(12)?,
                        longevity_hours: r.get(13)?,
                        last_prediction: pred,
                        created_at: r.get(15)?,
                        updated_at: r.get(16)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;
        Ok(res)
    }

    pub fn save_scent(&self, req: &SaveScentRequest) -> Result<ScentRecord, String> {
        let now = Utc::now().to_rfc3339();
        let ing_json = serde_json::to_string(&req.ingredients).map_err(|e| e.to_string())?;
        let pred_json = req
            .last_prediction
            .as_ref()
            .map(|v| serde_json::to_string(v))
            .transpose()
            .map_err(|e| e.to_string())?;

        let conn = self.conn.lock().map_err(|e| e.to_string())?;

        if let Some(existing_id) = req.id.as_deref().filter(|s| !s.trim().is_empty()) {
            let exists: Option<String> = conn
                .query_row(
                    "SELECT created_at FROM scents WHERE id = ?1",
                    params![existing_id],
                    |r| r.get(0),
                )
                .optional()
                .map_err(|e| e.to_string())?;

            if let Some(created_at) = exists {
                conn.execute(
                    "UPDATE scents
                     SET name = ?1, description = ?2, application_type = ?3, gender = ?4, age_group = ?5,
                         substrate = ?6, observer_id = ?7, ingredients_json = ?8, summary_top = ?9,
                         summary_heart = ?10, summary_base = ?11, summary_text = ?12, longevity_hours = ?13,
                         last_prediction_json = COALESCE(?14, last_prediction_json), updated_at = ?15
                     WHERE id = ?16",
                    params![
                        req.name.trim(),
                        req.description.trim(),
                        req.application_type.trim(),
                        req.gender.trim(),
                        req.age_group.trim(),
                        req.substrate.trim(),
                        req.observer_id.trim(),
                        ing_json,
                        req.summary_top.trim(),
                        req.summary_heart.trim(),
                        req.summary_base.trim(),
                        req.summary_text.trim(),
                        req.longevity_hours,
                        pred_json,
                        now,
                        existing_id
                    ],
                )
                .map_err(|e| e.to_string())?;
                drop(conn);
                return self
                    .get_scent(existing_id)?
                    .ok_or_else(|| "Failed to reload saved scent".to_string())
                    .map(|mut s| {
                        s.created_at = created_at;
                        s
                    });
            }
        }

        let id = req
            .id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        conn.execute(
            "INSERT INTO scents (id, name, description, application_type, gender, age_group, substrate, observer_id,
                                 ingredients_json, summary_top, summary_heart, summary_base, summary_text,
                                 longevity_hours, last_prediction_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
            params![
                id,
                req.name.trim(),
                req.description.trim(),
                req.application_type.trim(),
                req.gender.trim(),
                req.age_group.trim(),
                req.substrate.trim(),
                req.observer_id.trim(),
                ing_json,
                req.summary_top.trim(),
                req.summary_heart.trim(),
                req.summary_base.trim(),
                req.summary_text.trim(),
                req.longevity_hours,
                pred_json,
                now,
                now
            ],
        )
        .map_err(|e| e.to_string())?;

        drop(conn);
        self.get_scent(&id)?
            .ok_or_else(|| "Failed to reload inserted scent".to_string())
    }

    pub fn delete_scent(&self, id: &str) -> Result<bool, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let changed = conn
            .execute("DELETE FROM scents WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(changed > 0)
    }

    pub fn bulk_delete_scents(&self, ids: &[String]) -> Result<usize, String> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        let mut deleted = 0usize;
        for id in ids {
            deleted += tx
                .execute("DELETE FROM scents WHERE id = ?1", params![id])
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(deleted)
    }

    pub fn get_scents_by_ids(&self, ids: &[String]) -> Result<Vec<ScentRecord>, String> {
        let mut out = Vec::new();
        for id in ids {
            if let Some(s) = self.get_scent(id)? {
                out.push(s);
            }
        }
        Ok(out)
    }
}
