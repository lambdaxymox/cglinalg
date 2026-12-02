use cglinalg_core::Complex;

#[test]
fn test_conjugate() {
    let z = Complex::new(1_i32, 2_i32);
    let expected = Complex::new(1_i32, -2_i32);
    let result = z.conjugate();

    assert_eq!(result, expected);
}
