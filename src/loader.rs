//! Policy-aware loader with cross-file relation resolution.
//!
//! Port of `src/loader.py` (fixed revision). Same rules:
//! * a field is included only if the role holds its `policy` (no policy = universal),
//! * `visibility: false` fields go to metadata, not to the text that is embedded,
//! * `relations` merge the related record's visible fields in as `<key>__<field>`,
//!   recursively, with a guard against circular references.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;

use serde_json::{Map, Value};

pub type Record = Map<String, Value>;

#[derive(Debug, Clone)]
pub struct Document {
    pub page_content: String,
    pub metadata: Record,
}

pub struct Loader {
    data_path: PathBuf,
    schema_path: PathBuf,
    policy_file: PathBuf,
    /// (policy name, roles allowed to use it), in policy-file order.
    role_policies: Vec<(String, Vec<String>)>,
    data_cache: HashMap<String, Vec<Record>>,
    schema_cache: HashMap<String, Value>,
    /// (file, key field) -> canonical key -> row index. Built once, so lookups are O(1).
    index_cache: HashMap<(String, String), HashMap<String, usize>>,
}

impl Loader {
    pub fn new(data_path: impl Into<PathBuf>, schema_path: impl Into<PathBuf>, policy_file: impl Into<PathBuf>) -> Self {
        let mut loader = Loader {
            data_path: data_path.into(),
            schema_path: schema_path.into(),
            policy_file: policy_file.into(),
            role_policies: Vec::new(),
            data_cache: HashMap::new(),
            schema_cache: HashMap::new(),
            index_cache: HashMap::new(),
        };
        loader.role_policies = loader.read_role_policies();
        loader
    }

    /// Forget cached data, schemas, indexes and policies so the next call re-reads disk.
    /// Called on every rebuild so data and permission changes take effect.
    pub fn clear_cache(&mut self) {
        self.data_cache.clear();
        self.schema_cache.clear();
        self.index_cache.clear();
        self.role_policies = self.read_role_policies();
    }

    fn read_role_policies(&self) -> Vec<(String, Vec<String>)> {
        let Ok(text) = fs::read_to_string(&self.policy_file) else {
            eprintln!("[loader] Policy file not readable: {}", self.policy_file.display());
            return Vec::new();
        };
        let Ok(root) = serde_json::from_str::<Value>(&text) else {
            eprintln!("[loader] Failed to parse policy file");
            return Vec::new();
        };
        let Some(policies) = root.get("policies").and_then(Value::as_object) else {
            return Vec::new();
        };
        policies
            .iter()
            .map(|(name, roles)| {
                let roles = roles
                    .as_array()
                    .map(|a| a.iter().filter_map(|r| r.as_str().map(str::to_owned)).collect())
                    .unwrap_or_default();
                (name.clone(), roles)
            })
            .collect()
    }

    fn user_policies(&self, role: &str) -> Vec<String> {
        self.role_policies
            .iter()
            .filter(|(_, roles)| roles.iter().any(|r| r == role))
            .map(|(name, _)| name.clone())
            .collect()
    }

    // ------------------------------------------------------------------
    // File helpers (cached)
    // ------------------------------------------------------------------

    fn load_data_file(&mut self, filename: &str) -> &Vec<Record> {
        if !self.data_cache.contains_key(filename) {
            let rows = self.read_records(filename);
            self.data_cache.insert(filename.to_owned(), rows);
        }
        &self.data_cache[filename]
    }

    /// A JSON array of objects, or a single object. Anything else gives no rows.
    fn read_records(&self, filename: &str) -> Vec<Record> {
        let path = self.data_path.join(filename);
        let Ok(text) = fs::read_to_string(&path) else {
            eprintln!("[loader] Data file not found or unreadable: {filename}");
            return Vec::new();
        };
        match serde_json::from_str::<Value>(&text) {
            Ok(Value::Array(items)) => items
                .into_iter()
                .filter_map(|v| match v {
                    Value::Object(m) => Some(m),
                    _ => None,
                })
                .collect(),
            Ok(Value::Object(m)) => vec![m],
            Ok(_) => Vec::new(),
            Err(e) => {
                eprintln!("[loader] Failed to load data file '{filename}': {e}");
                Vec::new()
            }
        }
    }

    fn load_schema_file(&mut self, filename: &str) -> Value {
        if let Some(v) = self.schema_cache.get(filename) {
            return v.clone();
        }
        let path = self.schema_path.join(filename);
        let value = match fs::read_to_string(&path) {
            Err(_) => {
                eprintln!("[loader] Schema file not found: {filename}");
                Value::Null
            }
            Ok(text) => serde_json::from_str::<Value>(&text).unwrap_or_else(|e| {
                eprintln!("[loader] Failed to load schema file '{filename}': {e}");
                Value::Null
            }),
        };
        self.schema_cache.insert(filename.to_owned(), value.clone());
        value
    }

    /// First record in `filename` whose `key_field` equals `value`, using a hash index.
    fn lookup_record(&mut self, filename: &str, key_field: &str, value: &Value) -> Option<Record> {
        let canon = canonical_key(value)?; // unhashable or null keys never match
        let cache_key = (filename.to_owned(), key_field.to_owned());
        if !self.index_cache.contains_key(&cache_key) {
            self.load_data_file(filename);
            let rows = &self.data_cache[filename];
            let mut index = HashMap::new();
            for (i, row) in rows.iter().enumerate() {
                if let Some(k) = row.get(key_field).and_then(canonical_key) {
                    index.entry(k).or_insert(i); // first match wins
                }
            }
            self.index_cache.insert(cache_key.clone(), index);
        }
        let row = *self.index_cache[&cache_key].get(&canon)?;
        Some(self.data_cache[filename][row].clone())
    }

    // ------------------------------------------------------------------
    // PBAC filter
    // ------------------------------------------------------------------

    /// Split an item into (visible, hidden). Fields missing from the schema are dropped.
    fn apply_pbac_filter(item: &Record, attributes: &Map<String, Value>, policies: &[String]) -> (Record, Record) {
        let mut visible = Record::new();
        let mut hidden = Record::new();
        for (attribute, value) in item {
            let Some(config) = attributes.get(attribute).and_then(Value::as_object) else {
                continue;
            };
            if config.is_empty() {
                continue;
            }
            if let Some(required) = config.get("policy").and_then(Value::as_str) {
                if !policies.iter().any(|p| p == required) {
                    continue;
                }
            }
            let visibility = config.get("visibility").and_then(Value::as_bool).unwrap_or(true);
            if visibility {
                visible.insert(attribute.clone(), value.clone());
            } else {
                hidden.insert(format!("internal_{attribute}"), value.clone());
            }
        }
        (visible, hidden)
    }

    // ------------------------------------------------------------------
    // Relation resolver
    // ------------------------------------------------------------------

    fn resolve_relations(
        &mut self,
        item: &Record,
        relations: &Map<String, Value>,
        policies: &[String],
        visiting: &BTreeSet<String>,
    ) -> Record {
        let mut merged = Record::new();
        for (local_key, relation) in relations {
            let ref_file = relation.get("references").and_then(Value::as_str);
            let foreign_key = relation.get("foreign_key").and_then(Value::as_str);
            let (Some(ref_file), Some(foreign_key)) = (ref_file, foreign_key) else {
                continue;
            };
            if visiting.contains(ref_file) {
                eprintln!("[loader] Circular relation detected: {ref_file}. Skipping.");
                continue;
            }
            let Some(local_value) = item.get(local_key).filter(|v| !v.is_null()) else {
                continue;
            };

            let related_schema = self.load_schema_file(ref_file);
            let empty = Map::new();
            let related_attributes = related_schema.get("attributes").and_then(Value::as_object).unwrap_or(&empty).clone();
            let related_relations = related_schema.get("relations").and_then(Value::as_object).unwrap_or(&empty).clone();

            let Some(matched) = self.lookup_record(ref_file, foreign_key, local_value) else {
                continue;
            };

            let (visible, _) = Self::apply_pbac_filter(&matched, &related_attributes, policies);
            for (field, value) in &visible {
                if field != foreign_key {
                    merged.insert(format!("{local_key}__{field}"), value.clone());
                }
            }

            if !related_relations.is_empty() {
                let mut next_visiting = visiting.clone();
                next_visiting.insert(ref_file.to_owned());
                let nested = self.resolve_relations(&matched, &related_relations, policies, &next_visiting);
                for (field, value) in nested {
                    merged.insert(format!("{local_key}__{field}"), value);
                }
            }
        }
        merged
    }

    // ------------------------------------------------------------------
    // Public interface
    // ------------------------------------------------------------------

    /// Documents visible to `role`, with related fields merged in.
    pub fn load_documents(&mut self, role: &str) -> Vec<Document> {
        let policies = self.user_policies(role);
        let mut documents = Vec::new();

        let Ok(entries) = fs::read_dir(&self.data_path) else {
            eprintln!("[loader] Data path does not exist: {}", self.data_path.display());
            return documents;
        };
        let mut filenames: Vec<String> = entries
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.ends_with(".json"))
            .collect();
        filenames.sort();

        for filename in filenames {
            if !self.schema_path.join(&filename).exists() {
                eprintln!("[loader] Skipping '{filename}': no matching schema.");
                continue;
            }
            let schema = self.load_schema_file(&filename);
            if schema.as_object().map_or(true, Map::is_empty) {
                continue;
            }
            let empty = Map::new();
            let attributes = schema.get("attributes").and_then(Value::as_object).unwrap_or(&empty).clone();
            let relations = schema.get("relations").and_then(Value::as_object).unwrap_or(&empty).clone();
            let rows = self.load_data_file(&filename).clone();

            for item in &rows {
                let (mut visible, hidden) = Self::apply_pbac_filter(item, &attributes, &policies);
                if visible.is_empty() {
                    continue;
                }
                if !relations.is_empty() {
                    let related = self.resolve_relations(item, &relations, &policies, &BTreeSet::new());
                    for (k, v) in related {
                        visible.insert(k, v);
                    }
                }
                let page_content = visible
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", py_str(v)))
                    .collect::<Vec<_>>()
                    .join(" | ");

                let mut metadata = Record::new();
                metadata.insert("source".into(), Value::String(filename.clone()));
                metadata.insert("role".into(), Value::String(role.to_owned()));
                for (k, v) in hidden {
                    metadata.insert(k, v);
                }
                documents.push(Document { page_content, metadata });
            }
        }
        documents
    }

    /// Lower-cased word tokens from every string value in every schema-backed data file.
    /// Role-independent on purpose: a name the role can't see still counts, which only
    /// makes semantic-cache matching stricter.
    pub fn vocabulary(&mut self) -> BTreeSet<String> {
        let mut vocab = BTreeSet::new();
        let Ok(entries) = fs::read_dir(&self.data_path) else {
            return vocab;
        };
        let mut filenames: Vec<String> = entries
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.ends_with(".json") && self.schema_path.join(n).exists())
            .collect();
        filenames.sort();
        for filename in filenames {
            for record in self.load_data_file(&filename).clone() {
                for value in record.values() {
                    if let Value::String(s) = value {
                        vocab.extend(tokenize(s));
                    }
                }
            }
        }
        vocab
    }
}

/// Lower-case ASCII alphanumeric runs, the same tokens the Python `[a-z0-9]+` regex finds.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit()))
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Canonical join key. Numbers compare by value (`15000` matches `15000.0`), as in Python.
/// Null, arrays and objects can't be join keys.
fn canonical_key(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(format!("s:{s}")),
        Value::Bool(b) => Some(format!("b:{b}")),
        Value::Number(n) => n.as_f64().map(|f| format!("n:{f}")),
        _ => None,
    }
}

/// Format a value the way Python's `str()` would for the scalar types in JSON.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                n.to_string()
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                let s = format!("{f}");
                if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
                    s
                } else {
                    format!("{s}.0")
                }
            }
        }
        // Python would print a list or dict repr. JSON is used here; the text differs only in quoting.
        other => other.to_string(),
    }
}
