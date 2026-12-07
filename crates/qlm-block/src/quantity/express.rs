//! Which computed values are said, and as what text.

use qlm_alu::number::write;
use qlm_alu::Value;
use std::collections::HashMap;

/// The expression rule: a value is said if it is a number with |v| ≤ `max_abs` and its decimal
/// expansion ends within `max_places` places (0: integers only). Its text is
/// [`qlm_alu::number::write`]'s numeral (a negative value starts with `-`).
#[derive(Clone, Debug, PartialEq)]
pub struct Expression {
    pub max_abs: Value,
    pub max_places: usize,
}

impl Expression {
    pub fn check(&self) -> Result<(), String> {
        match self.max_abs.as_rational() {
            Some(m) if !num_traits::Signed::is_negative(&m) => Ok(()),
            _ => Err("max_abs must be a non-negative number".into()),
        }
    }

    /// The text of `v`, or None if it is not said.
    pub fn text(&self, v: &Value) -> Option<String> {
        let r = v.as_rational()?;
        let m = self.max_abs.as_rational()?;
        if num_traits::Signed::abs(&r) > m {
            return None;
        }
        if self.max_places == 0 && !matches!(v, Value::Int(_)) {
            return None;
        }
        write(v, self.max_places)
    }

    /// The said values' distribution: P(value) summed by text (in order of first value),
    /// renormalised over the values said. Empty if none is said.
    pub fn distribution(&self, values: &[(Value, f64)]) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = Vec::new();
        let mut at: HashMap<String, usize> = HashMap::new();
        for (v, p) in values {
            let Some(t) = self.text(v) else { continue };
            match at.get(&t) {
                Some(&i) => out[i].1 += p,
                None => {
                    at.insert(t.clone(), out.len());
                    out.push((t, *p));
                }
            }
        }
        let z: f64 = out.iter().map(|x| x.1).sum();
        if z > 0.0 {
            out.iter_mut().for_each(|x| x.1 /= z);
            out
        } else {
            Vec::new()
        }
    }
}
