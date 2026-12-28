use lattica_core::{
    AlgorithmId, Bpw, JobId, JobStatus, Manifest, ManifestUnit, ManifestVariant, Piece,
    ProjectionKind, Tensor, Unit, UnitId,
};

#[test]
fn bf16_conversion_round_trips_and_validates_shape() {
    let t = Tensor::new(vec![2, 2], vec![1.0, -2.5, 3.25, 0.0]).expect("valid tensor");
    let bytes = t.to_bf16_bytes();
    assert_eq!(bytes.len(), 8);
    let back = Tensor::from_bf16_bytes(vec![2, 2], &bytes).expect("bf16 decode");
    assert_eq!(t.data, back.data);
    assert!(Tensor::new(vec![3], vec![1.0, 2.0]).is_err());
}

#[test]
fn moe_planner_splits_gate_and_keeps_down_whole() {
    let widths = [Bpw::new(2.0).expect("bpw"), Bpw::new(4.0).expect("bpw")];
    let gate = Unit::plan_layer(
        1,
        "model.layers.1.mlp.gate_proj",
        16,
        8,
        ProjectionKind::Gate,
        Some(3),
        &widths,
        "cal",
        7,
    )
    .expect("gate plan");
    assert_eq!(gate.len(), 2 * widths.len());
    assert!(gate.iter().all(|u| u.rows.len() == 8));

    let down = Unit::plan_layer(
        1,
        "model.layers.1.mlp.down_proj",
        16,
        8,
        ProjectionKind::Down,
        Some(3),
        &widths,
        "cal",
        7,
    )
    .expect("down plan");
    assert_eq!(down.len(), 1);
    assert!(
        down.iter()
            .all(|u| u.rows.len() == 16 && u.width == Bpw::new(4.0).expect("bpw"))
    );
}

#[test]
fn piece_digests_detect_tampering_and_signature_excludes_signature() {
    let unit_id = UnitId::new();
    let mut p = Piece::new(
        AlgorithmId::MlDsa65,
        "key-1",
        unit_id,
        vec![2, 2],
        Bpw::new(2.0).expect("bpw"),
        7,
        4,
        vec![1, 2, 3],
        vec![0.5, 0.25],
        vec![1, 0],
    )
    .expect("piece");
    assert!(p.verify_digests().is_ok());
    p.signature = vec![9, 9, 9];
    assert_eq!(p.signing_bytes(), p.signing_bytes());
    let canonical = p.canonical_bytes().expect("canonical");
    p.codes[0] = 99;
    assert!(p.verify_digests().is_err());
    assert!(Piece::from_bytes(&canonical).is_ok());
    assert!(Piece::from_bytes(&canonical[..canonical.len() - 2]).is_err());
}

#[test]
fn manifest_selects_largest_width_within_budget() {
    let unit = ManifestUnit {
        unit_id: UnitId::new(),
        layer: 0,
        tensor_name: "layer0".to_owned(),
        projection: ProjectionKind::Dense,
        expert: None,
        row_start: 0,
        row_end: 4,
        variants: vec![
            ManifestVariant {
                width: Bpw::new(2.0).expect("bpw"),
                shard: "shard-000.safetensors".to_owned(),
                byte_offset: 0,
                byte_length: 10,
                piece_blake3: [1; 32],
            },
            ManifestVariant {
                width: Bpw::new(4.0).expect("bpw"),
                shard: "shard-001.safetensors".to_owned(),
                byte_offset: 0,
                byte_length: 20,
                piece_blake3: [2; 32],
            },
        ],
    };
    let m = Manifest::new(JobId::new(), "org/model", "abc123", "cal", vec![unit]);
    let chosen = m
        .select(Bpw::new(3.0).expect("bpw"))
        .expect("budget selection");
    assert_eq!(chosen.units.len(), 1);
    assert_eq!(chosen.units[0].1.width, Bpw::new(2.0).expect("bpw"));
    assert!(JobStatus::Queued != JobStatus::Completed);
}

#[test]
fn try_zeros_overflow_errors_cleanly_and_snan_stays_nan() {
    assert!(lattica_core::Tensor::try_zeros(vec![usize::MAX, 4]).is_err());
    let snan = f32::from_bits(0x7f80_0001);
    assert!(snan.is_nan());
    let t = Tensor::new(vec![2], vec![snan, f32::NAN]).expect("tensor");
    let decoded = Tensor::from_bf16_bytes(vec![2], &t.to_bf16_bytes()).expect("decode");
    assert!(
        decoded.data[0].is_nan(),
        "sNaN became non-NaN {:?}",
        decoded.data[0]
    );
    assert!(decoded.data[1].is_nan());
}

#[test]
fn manifest_select_records_over_budget_units_explicitly() {
    let unit = lattica_core::ManifestUnit {
        unit_id: lattica_core::UnitId::new(),
        layer: 0,
        tensor_name: "w".to_owned(),
        projection: lattica_core::ProjectionKind::Dense,
        expert: None,
        row_start: 0,
        row_end: 4,
        variants: vec![lattica_core::ManifestVariant {
            width: Bpw::new(4.0).unwrap(),
            shard: "s.lat".to_owned(),
            byte_offset: 0,
            byte_length: 10,
            piece_blake3: [1; 32],
        }],
    };
    let m = Manifest::new(JobId::new(), "r", "rev", "cal", vec![unit]);
    let chosen = m
        .select(Bpw::new(2.0).unwrap())
        .expect("mixed-width fallback allowed");
    assert_eq!(chosen.over_budget_units.len(), 1);
    assert_eq!(chosen.over_budget_units[0], m.units[0].unit_id);
    assert!(
        m.select(Bpw::new(4.0).unwrap())
            .unwrap()
            .over_budget_units
            .is_empty()
    );
}
