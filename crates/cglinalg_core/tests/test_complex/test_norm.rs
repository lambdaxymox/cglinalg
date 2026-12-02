use cglinalg_core::Complex;

#[test]
fn test_unit_re_should_have_unit_norm() {
    let one: Complex<f64> = Complex::unit_re();

    assert_eq!(one.norm(), 1_f64);
}

#[test]
fn test_unit_im_should_have_unit_norm() {
    let i: Complex<f64> = Complex::unit_im();

    assert_eq!(i.norm(), 1_f64);
}
