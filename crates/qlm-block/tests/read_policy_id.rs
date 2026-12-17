//! The read policy's content id (sections::policy, T1.2c): its name, description and every parameter, exactly.

use qlm_block::sections::ReadPolicySection;

fn section(theta: f64) -> ReadPolicySection {
    ReadPolicySection {
        name: "numop/test".into(),
        description: serde_json::json!({"theta": "weights"}),
        params: vec![(
            "theta".into(),
            qlm_format::Array::new(vec![2], vec![0.5, theta]),
        )],
    }
}

#[test]
fn the_id_names_every_parameter_exactly() {
    let a = section(1.0).content_id();
    assert_eq!(a, section(1.0).content_id(), "stable");
    assert_ne!(
        a,
        section(1.0 + f64::EPSILON).content_id(),
        "one bit of one parameter"
    );
    let mut renamed = section(1.0);
    renamed.name = "numop/other".into();
    assert_ne!(a, renamed.content_id());
    let mut described = section(1.0);
    described.description = serde_json::json!({"theta": "other"});
    assert_ne!(a, described.content_id());
}
