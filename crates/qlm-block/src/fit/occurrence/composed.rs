//! Fit the last read on live upstream rows. No checkpoint or benchmark
//! supplies scores. The ordinary native writer persists the returned read.
use super::*;

pub struct Estimate {
    pub read: Read,
    pub trials: usize,
    pub winner: Trial,
    pub stop: &'static str,
}

/// The supplied native parts and exact mixture stay fixed across candidates.
/// Their common description cost is excluded from the incremental objective.
/// Input limits bound the cached score rows by positions × (symbols + 1).
pub fn fit_on(
    model: &NativeModel,
    upstream: &Sections,
    raw: &str,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    record: &mut dyn FnMut(&Trial) -> bool,
) -> Result<Estimate> {
    if upstream.composition != [CompositionStage::ExactMemory]
        || !upstream.steps.is_empty()
        || upstream.occurrences.is_some()
    {
        return Err(Refusal::InvalidPrior);
    }
    upstream.check()?;
    crate::sections::native::check_parts(model, upstream)?;
    let docs: Vec<_> = raw
        .lines()
        .take(limits.documents.saturating_add(1))
        .collect();
    fit_documents(
        model,
        upstream.clone(),
        docs,
        limits,
        HEADER_BITS,
        cancel,
        record,
    )
}

pub(super) fn fit_documents(
    model: &NativeModel,
    mut upstream: Sections,
    docs: Vec<&str>,
    limits: Limits,
    bits: usize,
    cancel: &dyn Fn() -> bool,
    record: &mut dyn FnMut(&Trial) -> bool,
) -> Result<Estimate> {
    if docs.is_empty() {
        return Err(Refusal::Empty);
    }
    if docs.len() > limits.documents {
        return Err(Refusal::Limit("documents"));
    }
    if !(1..=RULE_LIMIT).contains(&limits.rules)
        || !(1..=TOKEN_LIMIT).contains(&limits.tokens)
        || !(1..=PATH_LIMIT).contains(&limits.paths)
        || limits.symbols > u16::MAX as usize
    {
        return Err(Refusal::Limit("codec"));
    }
    let standalone = upstream.composition.is_empty();
    let symbols = model.vocab.len().saturating_sub(usize::from(standalone));
    if symbols == 0 || symbols > limits.symbols {
        return Err(Refusal::Limit("symbols"));
    }
    let width = model.vocab.len() + 1;
    let m = Arc::new(Model::from_checkpoint_base_only(
        &model.parts(Default::default(), policies()),
    )?);
    let mut read = Read {
        version: 1,
        text: if standalone {
            crate::TextLayer::DOCUMENT_1
        } else {
            crate::spell::SENTENCES_1
        }
        .into(),
        weights: WEIGHTS,
        policy: Policy::default(),
        max_tokens: limits.tokens,
        max_paths: limits.paths,
        width,
    };
    // Union of candidate write distances for frozen observations. No
    // candidate predictions, activations or winners are supplied.
    read.policy.rules = (0..SIDE)
        .map(|d| Rule {
            address: d * SIDE,
            weight: 0,
            when: None,
        })
        .collect();
    upstream.composition.push(CompositionStage::Occurrences);
    upstream.occurrences = Some(read.clone().into());
    let layer = crate::TextLayer::for_sections(model.vocab.clone(), &upstream)?;
    let composition = Composition::from_sections(upstream, &model.vocab)?;
    let mut obs = Vec::new();

    // Same address-dependent bound as a reloaded session, applied to
    // the union of candidate distances during observation.
    let allowance = read.allowance();
    for doc in docs {
        let mut s = composition
            .session(m.clone(), crate::Policy::Threshold, limits.tokens)?
            .with_allowance(allowance);
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let tokens = layer.encode_document(doc).map_err(Refusal::Encoding)?;
        if tokens.len() <= 1 {
            return Err(Refusal::Empty);
        }
        if tokens.len() - 1 > limits.tokens
            || tokens.len() > limits.positions.saturating_sub(obs.len())
        {
            return Err(Refusal::Limit("positions"));
        }
        let last = tokens.len() - 1;
        for (index, y) in tokens.into_iter().enumerate() {
            if cancel() {
                return Err(Refusal::Cancelled);
            }
            let f = Observation::gather(&s.document().graph(), 0..ADDRESSES, limits.paths)?;
            obs.push((f, y as usize, s.occurrence_input()?));
            if index != last {
                s.push_unscored_from(y, qlm_wgraph::Mode::Observed)?;
            }
        }
    }

    let mut search = Search {
        obs,
        bits,
        symbols,
        limits,
        trials: 0,
        cancel,
        record,
    };
    let (winner, stop) = search.run()?;
    read.policy = winner.policy.clone();
    Ok(Estimate {
        read,
        trials: search.trials,
        winner,
        stop,
    })
}
