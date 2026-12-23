// Same fixed statistics on both sides of the API change. This test module
// can initialise private fields without exposing an engine constructor.
#[cfg(test)]
impl Branches {
    pub(crate) fn delivery_fixture() -> Self {
        Self {
            members: 0.1 + 0.2,
            others: 0.4,
        }
    }
}
