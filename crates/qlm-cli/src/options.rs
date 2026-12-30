//! One reading of a command's arguments. A command declares its options, and anything else is refused by name: an
//! option that is ignored in silence changes what a user believes was run.
use std::str::FromStr;

const OPTION: &str = "--";

/// What a command takes.
pub struct Declared {
    /// Options followed by a value.
    pub valued: &'static [&'static str],
    /// Options that stand alone.
    pub switches: &'static [&'static str],
    /// The most arguments that are not options.
    pub places: usize,
}

#[derive(Debug)]
pub struct Arguments {
    places: Vec<String>,
    given: Vec<(&'static str, Option<String>)>,
}

impl Declared {
    pub fn read(&self, args: &[String]) -> Result<Arguments, String> {
        let (mut places, mut given) = (vec![], vec![]);
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            let named = |all: &[&'static str]| all.iter().copied().find(|name| name == arg);
            let option = match (named(self.valued), named(self.switches)) {
                (Some(name), _) => {
                    let value = (args.next())
                        .filter(|v| !self.declares(v))
                        .ok_or_else(|| format!("{name} takes a value"))?;
                    (name, Some(value.clone()))
                }
                (None, Some(name)) => (name, None),
                (None, None) if arg.starts_with(OPTION) => return Err(self.unknown(arg)),
                (None, None) if places.len() == self.places => {
                    return Err(format!("unexpected argument {arg:?}"));
                }
                (None, None) => {
                    places.push(arg.clone());
                    continue;
                }
            };
            if given.iter().any(|(name, _)| *name == option.0) {
                return Err(format!("{} is given twice", option.0));
            }
            given.push(option);
        }
        Ok(Arguments { places, given })
    }

    fn declares(&self, arg: &str) -> bool {
        self.valued.contains(&arg) || self.switches.contains(&arg)
    }

    fn unknown(&self, arg: &str) -> String {
        let known = [self.valued, self.switches].concat();
        match known.is_empty() {
            true => format!("unknown option {arg}: this command takes none"),
            false => format!(
                "unknown option {arg}: this command takes {}",
                known.join(", ")
            ),
        }
    }
}

impl Arguments {
    pub fn place(&self, i: usize) -> Option<&str> {
        self.places.get(i).map(String::as_str)
    }
    pub fn has(&self, name: &str) -> bool {
        self.given.iter().any(|(n, _)| *n == name)
    }
    pub fn value(&self, name: &str) -> Option<&str> {
        let found = self.given.iter().find(|(n, _)| *n == name)?;
        found.1.as_deref()
    }
    pub fn number<T: FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        let read = |v: &str| v.parse().map_err(|_| format!("{name} takes a number"));
        self.value(name).map(read).transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCORE: Declared = Declared {
        valued: &["--tokens", "--max"],
        switches: &["--session"],
        places: 2,
    };
    fn read(line: &str) -> Result<Arguments, String> {
        SCORE.read(&line.split(' ').map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn declared_options_are_read_wherever_they_stand() {
        let a = read("--max 3 model --session text --tokens out").unwrap();
        assert_eq!((a.place(0), a.place(1)), (Some("model"), Some("text")));
        assert_eq!(a.place(2), None);
        assert_eq!(a.number::<usize>("--max"), Ok(Some(3)));
        assert_eq!(a.value("--tokens"), Some("out"));
        assert!(a.has("--session"));
        let a = read("model").unwrap();
        assert!(!a.has("--session") && a.value("--tokens").is_none());
        assert_eq!(a.number::<usize>("--max"), Ok(None));
    }

    #[test]
    fn what_was_not_declared_is_refused_by_name() {
        for (line, why) in [
            ("model text --sesion", "unknown option --sesion"),
            ("model text --session=1", "unknown option --session=1"),
            ("model text more", "unexpected argument \"more\""),
            ("model text --max", "--max takes a value"),
            ("model --max 1 --max 2", "--max is given twice"),
        ] {
            let refused = read(line).unwrap_err();
            assert!(refused.contains(why), "{line}: {refused}");
        }
        let refused = read("m --max few").unwrap().number::<usize>("--max");
        assert_eq!(refused, Err("--max takes a number".into()));
    }

    #[test]
    fn a_forgotten_value_does_not_take_the_next_option() {
        for line in ["model --tokens --session", "model --tokens --max 3"] {
            assert_eq!(read(line).unwrap_err(), "--tokens takes a value");
        }
        let a = read("model --tokens --odd-name").unwrap();
        assert_eq!(a.value("--tokens"), Some("--odd-name"));
    }
}
