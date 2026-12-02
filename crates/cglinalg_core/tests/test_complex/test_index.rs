use cglinalg_core::Complex;

#[test]
fn test_as_ref() {
    let z = Complex::new(1_i32, 2_i32);
    let z_ref: &[i32; 2] = z.as_ref();

    assert_eq!(z_ref, &[1_i32, 2_i32]);
}

#[test]
fn test_indices_match_components() {
    let z = Complex::new(1_i32, 2_i32);

    assert_eq!(z[0], z.re);
    assert_eq!(z[1], z.im);
}

#[test]
#[should_panic]
fn test_complex_components_out_of_bounds1() {
    let z = Complex::new(1_i32, 2_i32);

    assert_eq!(z[2], z[2]);
}

#[test]
#[should_panic]
fn test_complex_components_out_of_bounds2() {
    let z = Complex::new(1_i32, 2_i32);

    assert_eq!(z[usize::MAX], z[usize::MAX]);
}
