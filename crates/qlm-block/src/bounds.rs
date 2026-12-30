//! How large the learned numbers of a stage may be. Stages multiply several of them, square what comes out and
//! divide by some. Within these bounds the results stay numbers. Fitted ones are far inside.

/// The largest number, either way.
const MOST: f64 = 1e6;
/// The smallest divisor, either way.
const LEAST_DIVISOR: f64 = 1e-6;

/// Refuses numbers beyond [`MOST`], and what is no number.
pub(crate) fn numbers<'a>(
    what: &str,
    values: impl IntoIterator<Item = &'a f64>,
) -> Result<(), String> {
    let within = |x: &&f64| x.abs() <= MOST;
    match values.into_iter().find(|x| !within(x)) {
        None => Ok(()),
        Some(x) => Err(format!("{what}: {x:e} is not a number of at most {MOST:e}")),
    }
}
/// The same for numbers that others are divided by: also none below [`LEAST_DIVISOR`].
pub(crate) fn divisors(what: &str, values: &[f64]) -> Result<(), String> {
    numbers(what, values)?;
    match values.iter().find(|x| x.abs() < LEAST_DIVISOR) {
        None => Ok(()),
        Some(x) => Err(format!(
            "{what}: {x:e} is a divisor below {LEAST_DIVISOR:e}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bounds_themselves_are_within() {
        assert!(numbers("n", &[MOST, -MOST, 0., f64::MIN_POSITIVE]).is_ok());
        assert!(divisors("d", &[LEAST_DIVISOR, -LEAST_DIVISOR, MOST]).is_ok());
    }
    #[test]
    fn beyond_them_and_no_numbers_are_refused_by_name() {
        for x in [MOST * 1.001, -1e300, f64::INFINITY, f64::NAN] {
            for said in [numbers("n", &[1., x]), divisors("n", &[1., x])] {
                assert!(said.unwrap_err().starts_with("n: "), "{x}");
            }
        }
        for x in [0., -0., 5e-324, -LEAST_DIVISOR * 0.999] {
            assert!(divisors("d", &[x]).unwrap_err().contains("divisor"), "{x}");
        }
    }
}
