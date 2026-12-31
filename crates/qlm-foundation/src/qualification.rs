//! Matched measurements over recorded observations. No model reads or promotion decisions.
use super::*;

pub struct Changes {
    pub improved: usize,
    pub degraded: usize,
    pub equal: usize,
    pub gross_gain: f64,
    pub gross_loss: f64,
}

/// Compare authenticated, ordered position reports from the same scoring protocol.
/// Emit loss deltas in input order. Discard all provisional rows if the comparison fails.
/// Learn receives negative costs so larger scores are better.
pub fn paired(
    a: &Value,
    b: &Value,
    mut visit: impl FnMut(usize, &Value, &Value, f64),
) -> Result<Changes> {
    for k in ["vocabulary_pin", "population_sha256", "targets", "unknown"] {
        if a[k].is_null() || a[k] != b[k] {
            return Err(format!(
                "{k} mismatch, use identical vocabulary and ordered stories"
            ));
        }
    }
    let left = a["positions"].as_array().ok_or("missing positions")?;
    let right = b["positions"].as_array().ok_or("missing positions")?;
    if left.len() != right.len() {
        return Err("different coverage".into());
    }
    let mut before = Vec::new();
    let mut after = Vec::new();
    for (story, (x, y)) in left.iter().zip(right).enumerate() {
        let x = x.as_array().ok_or("invalid story")?;
        let y = y.as_array().ok_or("invalid story")?;
        if x.len() != y.len() {
            return Err("different target counts".into());
        }
        for (i, j) in x.iter().zip(y) {
            if (0..3).any(|k| i[k].as_u64().is_none() || i[k] != j[k]) {
                return Err("different position or outcome".into());
            }
            let x = i[3][0].as_f64().ok_or("missing target bits")?;
            let y = j[3][0].as_f64().ok_or("missing target bits")?;
            // A changed gold is a mismatch, never a second observation at this slot.
            let id = format!("{story}/{}/{}", i[0], i[1]);
            before.push((id.clone(), Some(-x)));
            after.push((id, Some(-y)));
            visit(story, i, j, y - x);
        }
    }
    if before.is_empty() || a["targets"] != before.len() {
        return Err("invalid target coverage".into());
    }
    let m = knotrail_learn::qualify_scores(&before, &after).map_err(|e| e.to_string())?;
    Ok(Changes {
        improved: m.improved,
        degraded: m.degraded,
        equal: m.equal,
        gross_gain: m.gross_gain,
        gross_loss: m.gross_loss,
    })
}

/// Pair verified benchmark verdicts. Missing coverage must agree and is never a miss.
pub fn hits(left: &[Value], right: &[Value]) -> Result<Report> {
    fn scores(rows: &[Value]) -> Result<Vec<(String, Option<i64>)>> {
        rows.iter()
            .map(|row| {
                let id = row["id"].as_str().ok_or("missing case ID")?;
                let hit = match row.get("hit") {
                    Some(Value::Bool(v)) => Some(i64::from(*v)),
                    Some(Value::Null) => None,
                    _ => return Err("invalid verdict".into()),
                };
                Ok((id.to_owned(), hit))
            })
            .collect()
    }
    let m = knotrail_learn::qualify(&scores(left)?, &scores(right)?).map_err(|e| e.to_string())?;
    if m.gained_coverage + m.lost_coverage > 0 {
        return Err("inconsistent verdict coverage".into());
    }
    Ok(
        json!({"improved":m.improved,"degraded":m.degraded,"unchanged":m.equal,"unscored":m.both_absent}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_verdict_is_neither_a_miss_nor_a_match() {
        let missing = json!({"id":"b","hit":null});
        let hit = json!({"id":"a","hit":true});
        let miss = json!({"id":"a","hit":false});
        let before = [miss, missing.clone()];
        let after = [hit, missing.clone()];
        assert_eq!(
            hits(&before, &after).unwrap(),
            json!({"improved":1,"degraded":0,"unchanged":0,"unscored":1})
        );
        assert!(hits(&before, &[missing, after[0].clone()]).is_err());
        let absent = [json!({"id":"a","hit":null})];
        assert!(hits(&before[..1], &absent).is_err());
        assert!(hits(&absent, &[json!({"id":"a"})]).is_err());
    }
}
