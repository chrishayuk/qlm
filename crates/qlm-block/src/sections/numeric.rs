//! The computation reads above the open vocabulary ([`crate::compose::NumericStep`]): their settings and learned data.
use crate::compose::{NumericData, NumericReadConfig};

/// The numeric read's settings and data.
#[derive(Clone, Debug)]
pub struct NumericSection {
    pub config: NumericReadConfig,
    pub data: NumericData,
}

impl PartialEq for NumericSection {
    fn eq(&self, o: &Self) -> bool {
        let (a, b) = (&self.data, &o.data);
        let boolean = match (&a.boolean, &b.boolean) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.gate == y.gate && x.comparison == y.comparison && x.table == y.table
            }
            _ => false,
        };
        self.config == o.config
            && a.lexicon == b.lexicon
            && a.value_gate == b.value_gate
            && a.end_prior == b.end_prior
            && boolean
            && a.address == b.address
    }
}
