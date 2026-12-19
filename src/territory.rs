//! Where a run may not be placed, and how a machine's country is read
//! from what its provider says about it.
//!
//! Some model licences grant nothing inside named territories. A recipe
//! under one carries `eligible_territory` in its params; a run of it is
//! placed with those territories ruled out, and where it ran is recorded.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};

/// The recipe param that marks a licence with excluded territories.
pub const GATE: &str = "eligible_territory";

/// ISO 3166-1 alpha-2 codes of the territories the Tencent Hunyuan
/// community licences exclude (Hunyuan3D 2.0 and 2.1, HY-Motion 1.0, and
/// the recipes built on them): the European Union's member states, the
/// United Kingdom and South Korea. The one place this list is kept.
pub const EXCLUDED: &[&str] = &[
    // European Union, 27 members.
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV", "LT", "LU", "MT",
    "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", // United Kingdom, and South Korea.
    "GB", "KR",
];

pub fn excluded(country: &str) -> bool {
    EXCLUDED.contains(&country)
}

/// The recipe param that names countries its licence excludes beyond
/// `EXCLUDED`, as ISO codes separated by commas: a licence that also
/// grants nothing in the United States says `also_excluded = US`.
pub const ALSO: &str = "also_excluded";

/// The countries a recipe's params add to `EXCLUDED`. Only a recipe that
/// carries the gate may add any: without it nothing would be ruled out,
/// and the line would read as a protection that is not there.
pub fn also_excluded(params: &BTreeMap<String, String>) -> Result<Vec<String>> {
    let Some(text) = params.get(ALSO) else {
        return Ok(Vec::new());
    };
    let list = countries(text)?;
    ensure!(
        !list.is_empty() && params.contains_key(GATE),
        "a recipe's `{ALSO}` names at least one country and goes with `{GATE}`"
    );
    Ok(list)
}

/// The country of a RunPod data center, from its id. RunPod's catalog
/// gives a data center no country field; the id carries it: `US-TX-3` and
/// `CA-MTL-1` lead with the country, the others with a region and then the
/// country (`EU-RO-1`, `EUR-IS-1`, `AP-JP-1`, `OC-AU-1`). An id of any
/// other shape has no known country, and a constrained run never uses it.
pub fn runpod_country(data_center: &str) -> Option<String> {
    let mut parts = data_center.split('-');
    let (first, second) = (parts.next()?, parts.next()?);
    let code = |part: &str| part.len() == 2 && part.bytes().all(|b| b.is_ascii_uppercase());
    match first {
        "US" | "CA" => Some(first.to_string()),
        "EU" | "EUR" | "AP" | "OC" | "SA" | "AF" | "ME" | "NA" | "AS" if code(second) => Some(second.to_string()),
        _ => None,
    }
}

/// A caller's list of countries: ISO codes separated by commas.
pub fn countries(text: &str) -> Result<Vec<String>> {
    let mut list: Vec<String> = text
        .split(',')
        .map(|word| word.trim().to_ascii_uppercase())
        .filter(|word| !word.is_empty())
        .collect();
    ensure!(
        list.iter()
            .all(|word| word.len() == 2 && word.bytes().all(|b| b.is_ascii_uppercase())),
        "countries are ISO 3166-1 two-letter codes separated by commas, such as US,CA"
    );
    list.sort();
    list.dedup();
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_data_centers_country_is_read_from_its_id_or_not_at_all() {
        for (id, country) in [
            ("US-TX-3", "US"),
            ("US-CA-2", "US"),
            ("CA-MTL-1", "CA"),
            ("EU-RO-1", "RO"),
            ("EUR-IS-1", "IS"),
            ("EUR-NO-2", "NO"),
            ("AP-JP-1", "JP"),
            ("OC-AU-1", "AU"),
        ] {
            assert_eq!(runpod_country(id).as_deref(), Some(country), "{id}");
        }
        for id in ["", "US", "UK-LON-1", "EU-LON-1", "XX-KR-1", "eu-ro-1"] {
            assert_eq!(runpod_country(id), None, "{id}");
        }
    }

    #[test]
    fn the_union_the_kingdom_and_korea_are_excluded_and_their_neighbours_are_not() {
        assert_eq!(EXCLUDED.len(), 29);
        for country in ["FR", "DE", "RO", "SE", "NL", "CZ", "GB", "KR"] {
            assert!(excluded(country), "{country}");
        }
        for country in ["US", "CA", "IS", "NO", "CH", "JP", "AU", "IN", ""] {
            assert!(!excluded(country), "{country}");
        }
    }

    #[test]
    fn a_recipe_may_exclude_more_countries_only_beside_the_gate() {
        let params = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
        };
        assert!(also_excluded(&params(&[(GATE, "unconfirmed")])).unwrap().is_empty());
        assert!(also_excluded(&params(&[])).unwrap().is_empty());
        let more = params(&[(GATE, "unconfirmed"), (ALSO, "us, CA")]);
        assert_eq!(also_excluded(&more).unwrap(), ["CA", "US"]);
        // Without the gate, empty, or not codes: refused, never ignored.
        assert!(also_excluded(&params(&[(ALSO, "US")])).is_err());
        assert!(also_excluded(&params(&[(GATE, "unconfirmed"), (ALSO, "")])).is_err());
        assert!(also_excluded(&params(&[(GATE, "unconfirmed"), (ALSO, "USA")])).is_err());
    }

    #[test]
    fn a_country_list_is_codes_only() {
        assert_eq!(countries("us, CA,us").unwrap(), ["CA", "US"]);
        assert!(countries("").unwrap().is_empty());
        assert!(countries("USA").is_err() && countries("U1").is_err() && countries("US;CA").is_err());
    }
}
