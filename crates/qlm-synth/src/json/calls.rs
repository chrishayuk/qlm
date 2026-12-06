//! The request field `calls`: the further forms of call the graph search may use
//! ([`crate::space::Offer`]), and which windows ([`crate::space::Windows`]). An unknown field or
//! value is refused, never ignored.

use super::only;
use crate::space::{Offer, WindowLen, WindowReg, Windows};
use crate::task::Example;
use serde_json::Value;

/// `calls` (absent: nothing further offered). `windows` is a boolean (`true`: every window) or an
/// object of restrictions, which offers windows; a field absent from it restricts nothing. A length
/// from `"inputs"` is [`WindowLen::Inputs`] with no register yet: see [`with_inputs`].
pub fn calls(v: Option<&Value>) -> Result<(Offer, Windows), String> {
    let Some(c) = v else {
        return Ok((Offer::default(), Windows::ALL));
    };
    only(c, "calls", &["several_results", "windows"])?;
    let flag = |v: &Value, key: &str| match v.get(key).map(Value::as_bool) {
        None => Ok(false),
        Some(Some(b)) => Ok(b),
        Some(None) => Err(format!("`{key}` must be a boolean")),
    };
    let (offered, within) = match c.get("windows") {
        Some(w) if w.is_object() => {
            only(w, "windows", &["declared_only", "base", "stride", "len"])?;
            let from = |key: &str| match w.get(key).map(Value::as_str) {
                None | Some(Some("any")) => Ok(WindowReg::Any),
                Some(Some("constants")) => Ok(WindowReg::Constants),
                _ => Err(format!("`{key}` must be \"any\" or \"constants\"")),
            };
            let len = match w.get("len").map(Value::as_str) {
                None | Some(Some("any")) => WindowLen::Any,
                Some(Some("data")) => WindowLen::Data,
                Some(Some("inputs")) => WindowLen::Inputs(Vec::new()),
                _ => return Err("`len` must be \"any\", \"data\" or \"inputs\"".into()),
            };
            let within = Windows {
                declared_only: flag(w, "declared_only")?,
                base: from("base")?,
                stride: from("stride")?,
                len,
            };
            (true, within)
        }
        Some(Value::Bool(b)) => (*b, Windows::ALL),
        None => (false, Windows::ALL),
        Some(_) => return Err("`windows` must be a boolean or an object".into()),
    };
    let offer = Offer {
        several_results: flag(c, "several_results")?,
        windows: offered,
    };
    Ok((offer, within))
}

/// `windows` with a length from the inputs given the registers that `examples` set, ascending.
pub fn with_inputs<'a>(windows: Windows, examples: impl Iterator<Item = &'a Example>) -> Windows {
    if !matches!(windows.len, WindowLen::Inputs(_)) {
        return windows;
    }
    let mut set: Vec<usize> = examples
        .flat_map(|e| e.inputs.iter().map(|p| p.0))
        .collect();
    set.sort_unstable();
    set.dedup();
    Windows {
        len: WindowLen::Inputs(set),
        ..windows
    }
}
