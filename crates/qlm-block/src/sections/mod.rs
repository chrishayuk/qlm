//! **Checkpoint sections** of the ported research mechanisms: versioned, optional sections that
//! persist the exact memory, its mixture and mask terms, the slot memory, the span copy channel
//! and the open vocabulary, and the order in which they compose.
//!
//! Every section is a `config.<name>` object with `"version": 1`, its arrays named
//! `<name>_...`, and a feature in `config.requires`; a section and its feature come together
//! (either without the other is refused), so an engine without the section refuses the
//! checkpoint instead of ignoring it. Reals are decimal strings (hashed manifests hold no
//! floats); integer data (keys, ids, counts of the exact memory, masks) are integer arrays, so
//! a checkpoint with sections is format version 2. A checkpoint without sections opens exactly
//! as before ([`Sections::from_checkpoint`] gives [`Sections::is_empty`]).
//!
//! | section | feature | content |
//! |---|---|---|
//! | `exact_memory` | `exact-memory/1` | [`crate::ExactMemory`] tables and parameters ([`exact`]) |
//! | `mixture` | `mixture/1` | [`crate::ExactMix`] and [`crate::MaskTerm`]s ([`mixture`]) |
//! | `slots` | `slots/1` | [`crate::SlotConfig`] data and the read ([`slots`]) |
//! | `span_copy` | `span-copy/1` | [`crate::SpanCopyConfig`] ([`span_copy`]) |
//! | `spell` | `spell/1` | [`crate::SpellVocab`], [`crate::CharNgram`], [`crate::SpellParams`] ([`spell`]) |
//! | `numeric_read` | `numeric-read/1` | the computation reads above the open vocabulary ([`numeric`]) |
//! | `read_policy` | `read-policy/1` | a named derivation policy's parameters ([`policy`]) |
//! | `capabilities` | `capabilities/1` | the model's capability library, by content id, and optionally the promotion provenance of its promoted capabilities ([`crate::ModelLibrary`]; `sections/capabilities.rs`) |
//! | `capability_address` | `capability-address/1` | a fitted [`crate::capability_address::CapabilityAddress`] (its JSON form, content id verified; `sections/capability_address.rs`) |
//! | `composition` | `composition/1` | the stages in order, innermost first; the exact memory's history prefix and the slot decision rules |
//!
//! `config.composition` is `{"version": 1, "stages": [...]}`, optionally with `"exact_prefix"`
//! (token ids the exact memory's history starts with) and `"slot_rules"` (`{"topic": bool,
//! "pronouns": [ids], "label": id | null, "question": id | null}`, the slot stage's decision
//! rules, [`crate::compose::SlotRules`]). With them the sections are a complete composition:
//! [`crate::compose::Composition::from_sections`].
//!
//! The **model sections** ([`model`]: `readout_refit`, `story_read`, `interaction`,
//! `story_params`) are parts of the base model itself: [`crate::Model::from_checkpoint`] reads
//! them, so the checkpoint's model is the base model with them applied. They are not stages of
//! the composition.
//!
//! Provenance of every section (its sources' sha256 and its writer) is
//! `provenance.sections.<name>`, required by [`write`]; `provenance.dependencies` is the
//! frozen manifest of every file the checkpoint was made from (a list of `{"path", "sha256"}`,
//! hashed into the checkpoint id like the rest of the manifest).
//!
//! The capability library and the capability address are model-graph data, not stages: the numeric read names its capabilities by id,
//! and a composed session writes one Capability node per capability into its document graph. Like the
//! composition sections, the base model does not read it, so [`crate::Model::from_checkpoint`] refuses a
//! checkpoint that has it (Python's `qlm.load` opens the base model alone and exposes the library).
//!
//! The composition sections are data for a composed session; the base model ([`crate::Model`])
//! does not read them, and [`crate::Model::from_checkpoint`] refuses a checkpoint that has them
//! (a composed session loads its base with [`crate::Model::from_checkpoint_base_only`]).

mod capabilities;
mod capability_address;
mod composition;
mod dependency;
pub mod exact;
mod fields;
pub mod interaction;
pub mod mixture;
pub mod model;
pub mod numeric;
pub mod policy;
pub mod readout_refit;
pub mod slots;
pub mod span_copy;
pub mod spell;
pub mod story_params;
pub mod story_read;

pub use dependency::Dependency;
pub use mixture::Mixture;
pub use model::{ModelSections, MODEL_FEATURES};
pub use numeric::NumericSection;
pub use policy::ReadPolicySection;
pub use slots::{SlotRead, SlotSection};
pub use spell::SpellSection;

use crate::capability_address::CapabilityAddress;
use crate::compose::SlotRulesConfig;
use crate::exact::ExactMemory;
use crate::model_library::ModelLibrary;
use crate::span_copy::SpanCopyConfig;
use fields::{bad, Out};
use qlm_format::{Array, Checkpoint, Error, IntArray, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// (section name, feature) of every composition section (the model sections are
/// [`MODEL_FEATURES`]).
pub const FEATURES: &[(&str, &str)] = &[
    (exact::NAME, "exact-memory/1"),
    (mixture::NAME, "mixture/1"),
    (slots::NAME, "slots/1"),
    (span_copy::NAME, "span-copy/1"),
    (spell::NAME, "spell/1"),
    (numeric::NAME, "numeric-read/1"),
    (policy::NAME, "read-policy/1"),
    (capabilities::NAME, "capabilities/1"),
    (capability_address::NAME, "capability-address/1"),
    (COMPOSITION, "composition/1"),
];

const COMPOSITION: &str = "composition";

/// A stage of the composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionStage {
    /// The exact memory, composed by the mixture section's `exact`.
    ExactMemory,
    /// The mixture section's mask terms, in order.
    MaskTerms,
    Slots,
    SpanCopy,
    Spell,
    /// The computation reads above the open vocabulary (the numeric_read section).
    NumericRead,
}

const STAGES: [CompositionStage; 6] = [
    CompositionStage::ExactMemory,
    CompositionStage::MaskTerms,
    CompositionStage::Slots,
    CompositionStage::SpanCopy,
    CompositionStage::Spell,
    CompositionStage::NumericRead,
];

impl CompositionStage {
    pub fn name(&self) -> &'static str {
        match self {
            CompositionStage::ExactMemory => "exact_memory",
            CompositionStage::MaskTerms => "mask_terms",
            CompositionStage::Slots => "slots",
            CompositionStage::SpanCopy => "span_copy",
            CompositionStage::Spell => "spell",
            CompositionStage::NumericRead => "numeric_read",
        }
    }
    /// The stage of a name.
    pub fn parse(s: &str) -> Result<CompositionStage> {
        STAGES
            .into_iter()
            .find(|x| x.name() == s)
            .ok_or(Error::Format(format!(
                "config.composition: unknown stage {s:?}"
            )))
    }
}

/// The sections of a checkpoint (all optional).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sections {
    pub exact: Option<ExactMemory>,
    pub mixture: Option<Mixture>,
    pub slots: Option<SlotSection>,
    pub span_copy: Option<SpanCopyConfig>,
    pub spell: Option<SpellSection>,
    pub numeric: Option<NumericSection>,
    pub read_policy: Option<ReadPolicySection>,
    /// The model's capability library (section `capabilities`), checked and resolved.
    pub capabilities: Option<ModelLibrary>,
    /// A fitted capability address over the library's capabilities (section `capability_address`), its content id
    /// verified.
    pub capability_address: Option<CapabilityAddress>,
    /// The stages in composition order, innermost (next to the base model) first; empty
    /// exactly when there are no composition sections.
    pub composition: Vec<CompositionStage>,
    /// Tokens the exact memory's history starts with (part of the composition section).
    pub exact_prefix: Vec<u32>,
    /// The slot stage's decision rules (part of the composition section).
    pub slot_rules: Option<SlotRulesConfig>,
    /// The model sections (parts of the base model, read by [`crate::Model`]).
    pub model: ModelSections,
}

impl Sections {
    pub fn is_empty(&self) -> bool {
        *self == Sections::default()
    }

    /// Each section's consistency with the others and with the composition.
    pub fn check(&self) -> Result<()> {
        let has = |s: CompositionStage| match s {
            CompositionStage::ExactMemory => self.exact.is_some(),
            CompositionStage::MaskTerms => self
                .mixture
                .as_ref()
                .is_some_and(|m| !m.mask_terms.is_empty()),
            CompositionStage::Slots => self.slots.is_some(),
            CompositionStage::SpanCopy => self.span_copy.is_some(),
            CompositionStage::Spell => self.spell.is_some(),
            CompositionStage::NumericRead => self.numeric.is_some(),
        };
        if self.exact.is_some() != self.mixture.as_ref().is_some_and(|m| m.exact.is_some()) {
            return bad(
                "an exact memory section and the mixture's exact composition come together",
            );
        }
        if self
            .mixture
            .as_ref()
            .is_some_and(|m| m.exact.is_none() && m.mask_terms.is_empty())
        {
            return bad("an empty mixture section");
        }
        for s in STAGES {
            let listed = self.composition.iter().filter(|&&x| x == s).count();
            if listed > 1 || (listed == 1) != has(s) {
                return bad(format!(
                    "config.composition lists stage {:?} {listed} time(s); its section is {}",
                    s.name(),
                    if has(s) { "present" } else { "absent" }
                ));
            }
        }
        let spell_at = self
            .composition
            .iter()
            .position(|&s| s == CompositionStage::Spell);
        let above = |s: CompositionStage| s == CompositionStage::NumericRead;
        if let Some(i) = spell_at {
            if self.composition[..i].iter().any(|&s| above(s))
                || self.composition[i + 1..].iter().any(|&s| !above(s))
            {
                return bad(
                    "the spell stage extends the vocabulary: it is the outermost stage (only numeric_read sits above it)",
                );
            }
        } else if self.composition.iter().any(|&s| above(s)) {
            return bad("numeric_read sits above the open vocabulary: it needs the spell stage");
        }
        if self.composition.is_empty()
            && (!self.exact_prefix.is_empty() || self.slot_rules.is_some())
        {
            return bad("the exact prefix and slot rules are part of the composition section");
        }
        if !self.exact_prefix.is_empty() && self.exact.is_none() {
            return bad("an exact prefix without the exact memory");
        }
        if self.slot_rules.is_some() && self.slots.is_none() {
            return bad("slot rules without the slots section");
        }
        if let Some(r) = &self.slot_rules {
            if r.label.is_some() && r.label == r.question {
                return bad("slot rules: the label and question tokens must differ");
            }
        }
        if self.read_policy.is_some() && self.numeric.is_none() {
            return bad("a read policy without the numeric read");
        }
        if let Some(p) = &self.read_policy {
            p.check()?;
        }
        if self
            .capabilities
            .as_ref()
            .is_some_and(ModelLibrary::is_empty)
        {
            return bad("an empty capabilities section");
        }
        if let Some(a) = &self.capability_address {
            let Some(l) = &self.capabilities else {
                return bad("a capability address without the capabilities section");
            };
            if let Some((id, _)) = a.capabilities().find(|(id, _)| l.get(*id).is_none()) {
                return bad(format!(
                    "the capability address names capability {id}, which is not in the capabilities section"
                ));
            }
        }
        if let Some(n) = &self.numeric {
            for c in &n.config.derive.capabilities {
                if self
                    .capabilities
                    .as_ref()
                    .and_then(|l| l.get(c.id))
                    .is_none()
                {
                    return bad(format!(
                        "numeric_read names capability {} ({}), which is not in the capabilities section",
                        c.id, c.name
                    ));
                }
            }
        }
        Ok(())
    }

    /// The checkpoint's sections over its V + 1 outcomes (vocabulary and END). Refuses a section
    /// without its feature in `config.requires` and a feature without its section.
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Sections> {
        model::check_features(ck, FEATURES)?;
        let v1 = ck.vocab.len() + 1;
        let get = |n: &str| ck.config(n);
        let capabilities = get(capabilities::NAME)
            .map(capabilities::from_section)
            .transpose()?;
        let s = Sections {
            exact: get(exact::NAME)
                .map(|v| exact::from_section(ck, v, v1))
                .transpose()?,
            mixture: get(mixture::NAME)
                .map(|v| mixture::from_section(ck, v, v1))
                .transpose()?,
            slots: get(slots::NAME)
                .map(|v| slots::from_section(ck, v, v1))
                .transpose()?,
            span_copy: get(span_copy::NAME)
                .map(|v| span_copy::from_section(ck, v, v1))
                .transpose()?,
            spell: get(spell::NAME)
                .map(|v| spell::from_section(ck, v, v1))
                .transpose()?,
            numeric: get(numeric::NAME)
                .map(|v| numeric::from_section(ck, v, v1, capabilities.as_ref()))
                .transpose()?,
            read_policy: get(policy::NAME)
                .map(|v| policy::from_section(ck, v))
                .transpose()?,
            capabilities,
            capability_address: get(capability_address::NAME)
                .map(capability_address::from_section)
                .transpose()?,
            composition: Vec::new(),
            exact_prefix: Vec::new(),
            slot_rules: None,
            model: ModelSections::from_checkpoint(ck)?,
        };
        let mut s = s;
        if let Some(v) = get(COMPOSITION) {
            composition::read(v, v1, &mut s)?;
        }
        s.check()?;
        Ok(s)
    }

    /// The provenance of section `name` (`provenance.sections.<name>`), if recorded.
    pub fn provenance<'a>(ck: &'a Checkpoint, name: &str) -> Option<&'a Value> {
        ck.provenance().get("sections").and_then(|s| s.get(name))
    }

    /// The config sections, their features, and the arrays they add.
    fn to_parts(&self, vocab: &[String]) -> Result<(Vec<(&'static str, Value)>, Out)> {
        let mut out = Out::default();
        let mut secs = Vec::new();
        let ms = &self.model;
        if let Some(r) = &ms.readout {
            secs.push((readout_refit::NAME, readout_refit::to_section(r, &mut out)));
        }
        if let Some(r) = &ms.story_read {
            secs.push((story_read::NAME, story_read::to_section(r, &mut out)));
        }
        if let Some(b) = &ms.interaction {
            secs.push((interaction::NAME, interaction::to_section(b, &mut out)));
        }
        if let Some(p) = &ms.story_params {
            secs.push((story_params::NAME, story_params::to_section(p)));
        }
        if let Some(m) = &self.exact {
            secs.push((exact::NAME, exact::to_section(m, &mut out)));
        }
        if let Some(m) = &self.mixture {
            secs.push((mixture::NAME, mixture::to_section(m, &mut out)));
        }
        if let Some(s) = &self.slots {
            secs.push((slots::NAME, slots::to_section(s, &mut out)));
        }
        if let Some(c) = &self.span_copy {
            secs.push((span_copy::NAME, span_copy::to_section(c, &mut out)));
        }
        if let Some(s) = &self.spell {
            secs.push((spell::NAME, spell::to_section(s, &mut out)));
        }
        if let Some(n) = &self.numeric {
            secs.push((numeric::NAME, numeric::to_section(n, vocab, &mut out)));
        }
        if let Some(p) = &self.read_policy {
            secs.push((policy::NAME, policy::to_section(p, &mut out)));
        }
        if let Some(l) = &self.capabilities {
            secs.push((capabilities::NAME, capabilities::to_section(l)?));
        }
        if let Some(a) = &self.capability_address {
            secs.push((capability_address::NAME, capability_address::to_section(a)));
        }
        if !self.composition.is_empty() {
            secs.push((COMPOSITION, composition::write(self)));
        }
        Ok((secs, out))
    }
}

fn feature_of(name: &str) -> &'static str {
    FEATURES
        .iter()
        .chain(MODEL_FEATURES)
        .find(|(n, _)| *n == name)
        .map(|(_, f)| *f)
        .unwrap_or_default()
}

/// Write a new checkpoint: `base` (its vocabulary, arrays, config, data and provenance) with
/// `sections` added, their features appended to `config.requires`, `provenance.sections` set
/// from `provenance` (one object per section written, each with `"writer"` and `"sources"`, a
/// list of `{"path", "sha256"}`) and `provenance.sections_base` the base's id (the base's own
/// provenance, `derived_from` included, is kept). `dependencies`, if any, is recorded as
/// `provenance.dependencies`, sorted by path: the frozen manifest of the files the checkpoint
/// was made from, so its id changes when any of them does. Refuses a base that already has any
/// of these sections, and model sections that do not fit the base's model. Returns the new
/// checkpoint id.
pub fn write(
    base: &Checkpoint,
    out: impl AsRef<Path>,
    sections: &Sections,
    provenance: &BTreeMap<String, Value>,
    dependencies: &[Dependency],
    created: &str,
) -> Result<String> {
    if sections.is_empty() {
        return bad("no sections to write");
    }
    sections.check()?;
    if !sections.model.is_empty() {
        let m = crate::Model::from_checkpoint_base_only(base)?;
        sections.model.clone().apply(m)?;
    }
    let deps = Dependency::manifest(dependencies)?;
    let v1 = base.vocab.len() + 1;
    let (secs, arrays) = sections.to_parts(&base.vocab)?;
    let mut config = base.manifest.get("config").cloned().unwrap_or(json!({}));
    let cfg = config
        .as_object_mut()
        .ok_or(Error::Format("base config is not an object".into()))?;
    let mut req = base.requires()?;
    let mut prov_secs = serde_json::Map::new();
    for (name, v) in secs {
        if cfg.contains_key(name) || req.iter().any(|r| r == feature_of(name)) {
            return bad(format!("the base checkpoint already has a {name} section"));
        }
        if name != COMPOSITION {
            let size = v.get("vocab").or(v.get("base")).and_then(Value::as_u64);
            if size.is_some_and(|s| s as usize != v1) {
                return bad(format!(
                    "section {name} covers {size:?} outcomes; the base has {v1}"
                ));
            }
        }
        let p = provenance
            .get(name)
            .ok_or(Error::Format(format!("no provenance for section {name}")))?;
        let ok = p.get("writer").is_some_and(Value::is_string)
            && p.get("sources").and_then(Value::as_array).is_some_and(|s| {
                s.iter().all(|x| {
                    x.get("path").is_some_and(Value::is_string)
                        && x.get("sha256").is_some_and(Value::is_string)
                })
            });
        if !ok {
            return bad(format!(
                "provenance of {name}: an object with \"writer\" and \"sources\" [{{\"path\", \"sha256\"}}]"
            ));
        }
        let mut p = p.clone();
        if let Some(o) = p.as_object_mut() {
            o.entry("engine_revision")
                .or_insert(qlm_format::ENGINE_REVISION.into());
        }
        prov_secs.insert(name.into(), p);
        cfg.insert(name.into(), v);
        req.push(feature_of(name).into());
    }
    if let Some(extra) = provenance.keys().find(|k| !prov_secs.contains_key(*k)) {
        return bad(format!("provenance for {extra}, which is not written"));
    }
    cfg.insert("requires".into(), json!(req));
    let mut prov = base
        .manifest
        .get("provenance")
        .cloned()
        .unwrap_or(json!({}));
    let po = prov
        .as_object_mut()
        .ok_or(Error::Format("base provenance is not an object".into()))?;
    if po.contains_key("sections") || po.contains_key("sections_base") {
        return bad("the base provenance already records sections");
    }
    if let Some(d) = deps {
        if po.contains_key("dependencies") {
            return bad("the base provenance already records dependencies");
        }
        po.insert("dependencies".into(), d);
    }
    po.insert("sections".into(), Value::Object(prov_secs));
    po.insert("sections_base".into(), base.id.clone().into());
    let mut floats: BTreeMap<String, Array> = base.arrays.clone();
    let mut ints: BTreeMap<String, IntArray> = base.ints.clone();
    for (k, a) in arrays.floats {
        if floats.insert(k.clone(), a).is_some() || ints.contains_key(&k) {
            return bad(format!("array {k} exists in the base"));
        }
    }
    for (k, a) in arrays.ints {
        if ints.insert(k.clone(), a).is_some() || floats.contains_key(&k) {
            return bad(format!("array {k} exists in the base"));
        }
    }
    qlm_format::write_typed(
        out,
        &floats,
        &ints,
        &base.vocab,
        config,
        base.manifest.get("data").cloned().unwrap_or(json!({})),
        prov,
        created,
    )
}
