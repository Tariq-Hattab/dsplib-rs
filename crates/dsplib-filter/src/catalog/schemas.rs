// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The catalog entries with the JSON Schema of each method's settings and of each
//! filter type's request.

use serde::Serialize;

use super::{Entry, FilterDefaults, FilterType, MethodFacts};

/// One method's catalog entry: its facts and the JSON Schema of its settings.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct CatalogEntry {
    /// What the method can do.
    #[serde(flatten)]
    pub facts: MethodFacts,
    /// The draft 7 JSON Schema of the object under the method's key: each
    /// setting's type, default and description.
    pub parameters: serde_json::Value,
}

/// One filter type's catalog entry.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FilterTypeEntry {
    /// The filter type, the `type` of a request.
    #[serde(rename = "type")]
    pub filter_type: FilterType,
    /// What the filter type keeps or removes.
    pub summary: &'static str,
    /// The whole default setup, method included.
    pub defaults: FilterDefaults,
    /// Describes the fields that accompany `type` in a filter request. The draft 7 JSON Schema
    /// covers the band edges and filter settings.
    pub parameters: serde_json::Value,
}

/// Returns the catalog entries of the methods in `table`, in table order.
///
/// # Errors
///
/// Returns an error when a schema doesn't serialize.
pub fn catalog_entries(table: &[Entry]) -> serde_json::Result<Vec<CatalogEntry>> {
    let mut generator = generator();
    table
        .iter()
        .map(|entry| {
            Ok(CatalogEntry {
                facts: entry.facts,
                parameters: parameters(&mut generator, entry.schema)?,
            })
        })
        .collect()
}

/// Returns every filter type's catalog entry, in [`FilterType::ALL`] order.
///
/// # Errors
///
/// Returns an error when a schema doesn't serialize.
pub fn filter_types() -> serde_json::Result<Vec<FilterTypeEntry>> {
    let mut generator = generator();
    FilterType::ALL
        .iter()
        .map(|&filter_type| {
            Ok(FilterTypeEntry {
                filter_type,
                summary: filter_type.summary(),
                defaults: filter_type.defaults(),
                parameters: parameters(&mut generator, filter_type.request_schema())?,
            })
        })
        .collect()
}

/// The schema generator of the catalog: draft 7, every subschema inline.
fn generator() -> schemars::r#gen::SchemaGenerator {
    schemars::r#gen::SchemaSettings::draft07()
        .with(|settings| settings.inline_subschemas = true)
        .into_generator()
}

/// The JSON Schema that `schema` writes, with `$schema` set to the draft and
/// without the Rust type's title and description.
fn parameters(
    generator: &mut schemars::r#gen::SchemaGenerator,
    schema: fn(&mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema,
) -> serde_json::Result<serde_json::Value> {
    let meta_schema = generator.settings().meta_schema.clone();
    let mut parameters = serde_json::to_value(schema(generator))?;
    if let Some(object) = parameters.as_object_mut() {
        object.remove("title");
        object.remove("description");
        if let Some(meta_schema) = meta_schema {
            object.insert("$schema".into(), meta_schema.into());
        }
    }
    Ok(parameters)
}
