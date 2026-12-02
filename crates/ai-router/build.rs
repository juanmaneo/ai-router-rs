#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Compiles the bundled citation pools into constants. A malformed or empty pool
//! fails the build here, so the binary never has to parse or check them at runtime.

use anyhow::Context;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::fs;
use std::path::PathBuf;

const CITATIONS_TOML: &str = "data/citations.toml";
const HAIKU_TOML: &str = "data/haiku.toml";

#[derive(Deserialize)]
struct CitationFile {
    quote: Vec<Citation>,
}

#[derive(Deserialize)]
struct HaikuFile {
    haiku: Vec<Citation>,
}

#[derive(Deserialize)]
struct Citation {
    text: String,
    source: String,
}

fn main() -> anyhow::Result<()> {
    let quotes = pool::<CitationFile>(CITATIONS_TOML, "CITATIONS", |file| file.quote)?;
    let haiku = pool::<HaikuFile>(HAIKU_TOML, "HAIKU", |file| file.haiku)?;
    let out = PathBuf::from(std::env::var("OUT_DIR").context("OUT_DIR is not set")?);
    fs::write(out.join("citation_pools.rs"), format!("{quotes}{haiku}"))
        .context("writing citation_pools.rs")?;
    Ok(())
}

fn pool<T: DeserializeOwned>(
    path: &str,
    name: &str,
    entries: fn(T) -> Vec<Citation>,
) -> anyhow::Result<String> {
    println!("cargo:rerun-if-changed={path}");
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let items = entries(toml::from_str(&text).with_context(|| format!("parsing {path}"))?);
    anyhow::ensure!(!items.is_empty(), "{path} has no entries");
    let rows: String = items
        .iter()
        .map(|c| {
            format!(
                "    Citation {{ text: {:?}, source: {:?} }},\n",
                c.text, c.source
            )
        })
        .collect();
    Ok(format!("const {name}: &[Citation] = &[\n{rows}];\n"))
}
