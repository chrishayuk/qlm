//! The acquired programs: a node each, which uses the programs it calls. Its content id is checked when it is read, so
//! a program that has changed is refused under its old name.
use crate::saved::{
    content::settings,
    draft::Draft,
    meaning,
    revision::{field, text, Revision},
    schema::{label, name, role},
    Result,
};
use crate::{
    capability_address::CapabilityAddress, execution_contracts::ExecutionContracts, ModelLibrary,
    Sections,
};
use knotrail::{ordered2::Value as Property, Id};
use qlm_program::capability::json::{capabilities, capabilities_json};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

const CALLS: &str = "calls";
const BODY: &str = "body";
const PROMOTION: &str = "promotion";
const PROGRAM: &str = "program";
const ADDRESS: &str = "address";
const CONTRACTS: &str = "contracts";
/// Where the engine's own form of a program lists what it calls. Here those are uses.
const DEPENDENCIES: &str = "dependencies";

/// The node of each program, by its content id.
pub type Programs = BTreeMap<String, Id>;

/// The content id that a program's node says.
pub fn name_of(saved: &Revision<'_>, program: Id) -> Result<String> {
    let node = saved.node(
        program,
        label::PROGRAM,
        &[name::TEXT],
        &[CALLS, BODY, PROMOTION],
    )?;
    Ok(field(&node, name::TEXT, text)?.into())
}
/// The library, the address over it and its contracts, if the model has programs.
pub fn write(draft: &mut Draft, s: &Sections) -> Result<Option<(Id, Programs)>> {
    let Some(library) = &s.capabilities else {
        return match s.capability_address.is_some() || s.execution_contracts.is_some() {
            true => Err("an address or contracts of no programs".into()),
            false => Ok(None),
        };
    };
    let all = capabilities_json(library.library())?;
    let all = all.as_object().ok_or("a library is a record")?;
    let means = meaning::now(meaning::PROGRAMS)?;
    let node = draft.node(label::LIBRARY, &[(name::MEANING, Property::Text(&means))])?;
    let mut nodes = Programs::new();
    for id in all.keys() {
        let program = draft.node(label::PROGRAM, &[(name::TEXT, Property::Text(id))])?;
        draft.link(node, PROGRAM, program)?;
        nodes.insert(id.clone(), program);
    }
    for (id, content) in all {
        let program = nodes[id.as_str()];
        let mut body = content.as_object().ok_or("a program is a record")?.clone();
        for called in body
            .remove(DEPENDENCIES)
            .as_ref()
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let called = called
                .as_str()
                .and_then(|c| nodes.get(c))
                .ok_or("a program calls one that is not there")?;
            draft.link(program, CALLS, *called)?;
        }
        let body = settings::write_exactly(draft, &body.into())?;
        draft.link(program, BODY, body)?;
        if let Some(record) = library.provenance(id.parse().map_err(|e| format!("{id}: {e:?}"))?) {
            let record = settings::write_exactly(draft, record)?;
            draft.link(program, PROMOTION, record)?;
        }
    }
    if let Some(a) = &s.capability_address {
        let a = settings::write_exactly(draft, &a.to_json())?;
        draft.link(node, ADDRESS, a)?;
    }
    if let Some(c) = &s.execution_contracts {
        let c = settings::write_exactly(draft, &c.to_json())?;
        draft.link(node, CONTRACTS, c)?;
    }
    Ok(Some((node, nodes)))
}

pub fn read(saved: &Revision<'_>, id: Id, s: &mut Sections) -> Result<()> {
    let node = saved.node(
        id,
        label::LIBRARY,
        &[name::MEANING],
        &[PROGRAM, ADDRESS, CONTRACTS],
    )?;
    meaning::check(&node, &meaning::now(meaning::PROGRAMS)?)?;
    let (mut all, mut promotions) = (Map::new(), BTreeMap::new());
    let named = |program| name_of(saved, program);
    for program in saved.uses(id, PROGRAM)? {
        let key = named(program)?;
        let mut body: Value = settings::read(saved, saved.one(program, BODY)?)?;
        let calls = saved
            .uses(program, CALLS)?
            .into_iter()
            .map(named)
            .collect::<Result<Vec<_>>>()?;
        body[DEPENDENCIES] = calls.into();
        if !saved.uses(program, PROMOTION)?.is_empty() {
            let record: Value = settings::read(saved, saved.one(program, PROMOTION)?)?;
            promotions.insert(key.parse().map_err(|e| format!("{key}: {e:?}"))?, record);
        }
        if all.insert(key.clone(), body).is_some() {
            return Err(format!("program {key} is there twice").into());
        }
    }
    let library = ModelLibrary::new(capabilities(&json!({role::CAPABILITIES: all}))?)?;
    let library = if promotions.is_empty() {
        library
    } else {
        library.with_provenance(promotions)?
    };
    if !saved.uses(id, ADDRESS)?.is_empty() {
        let a: Value = settings::read(saved, saved.one(id, ADDRESS)?)?;
        s.capability_address = Some(CapabilityAddress::from_json(&a)?);
    }
    if !saved.uses(id, CONTRACTS)?.is_empty() {
        let c: Value = settings::read(saved, saved.one(id, CONTRACTS)?)?;
        s.execution_contracts = Some(ExecutionContracts::from_json(&c, &library)?);
    }
    s.capabilities = Some(library);
    Ok(())
}
