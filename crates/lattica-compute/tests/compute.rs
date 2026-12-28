use lattica_compute::{Backend, BackendKind, CpuBackend, extract_rows, select_backend};
use lattica_core::{Bpw, ProjectionKind, Tensor, Unit};
use lattica_quant::{cholesky, hessian_accum};

#[test]
fn cpu_backend_matches_trait_contract_and_reference_decoder() {
    let x = Tensor::new(
        vec![8, 16],
        (0..128).map(|i| (i % 13) as f32 * 0.1).collect(),
    )
    .unwrap();
    let mut h = Tensor::zeros(vec![16, 16]);
    hessian_accum(&x, &mut h).unwrap();
    let l = cholesky(&h, 0.5).unwrap();
    let w = Tensor::new(
        vec![16, 16],
        (0..256)
            .map(|i| ((i * 7) % 23) as f32 * 0.05 - 0.5)
            .collect(),
    )
    .unwrap();
    let units = Unit::plan_layer(
        0,
        "layer0.gate_proj",
        16,
        16,
        ProjectionKind::Gate,
        None,
        &[Bpw::new(2.0).unwrap()],
        "cal",
        42,
    )
    .unwrap();
    let backend = CpuBackend::new();
    backend
        .hessian_accum(&x, &mut Tensor::zeros(vec![16, 16]))
        .unwrap();
    let w_slice = extract_rows(&w, units[0].rows).unwrap();
    let p = backend.encode_unit(&units[0], &w_slice, &l).unwrap();
    assert_eq!(p.header.unit_id, units[0].id);
    assert!(p.verify_digests().is_ok());
    let decoded = backend.decode_ref(&p).unwrap();
    assert_eq!(decoded.shape, w_slice.shape);
}

#[test]
fn auto_selects_a_working_backend_without_gpu_features() {
    let b = select_backend(BackendKind::Auto).unwrap();
    assert!(b.caps().determinism == lattica_compute::DeterminismClass::CanonicalInteger);
}
