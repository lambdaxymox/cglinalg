use cglinalg_core::Complex;

#[test]
fn test_components1() {
    let z = Complex::new(1_i32, 2_i32);

    assert_eq!(z[0], 1_i32);
    assert_eq!(z[1], 2_i32);
}

#[test]
fn test_components2() {
    let z = Complex::new(1_i32, 2_i32);

    assert_eq!(z.re, 1_i32);
    assert_eq!(z.im, 2_i32);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let z = Complex::new(1_i32, 2_i32);

    assert_ne!(z[2], z[2]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let z = Complex::new(1_i32, 2_i32);

    assert_ne!(z[usize::MAX], z[usize::MAX]);
}

#[test]
fn test_all_slices() {
    let z = Complex::new(1_i32, 2_i32);

    assert_eq!(&z[0..0], &[]);
    assert_eq!(&z[1..1], &[]);
    assert_eq!(&z[2..2], &[]);

    assert_eq!(&z[0..1], &[1_i32]);
    assert_eq!(&z[1..2], &[2_i32]);

    assert_eq!(&z[0..2], &[1_i32, 2_i32]);

    assert_eq!(&z[0..], &[1_i32, 2_i32]);
    assert_eq!(&z[1..], &[2_i32]);
    assert_eq!(&z[2..], &[]);

    assert_eq!(&z[..0], &[]);
    assert_eq!(&z[..1], &[1_i32]);
    assert_eq!(&z[..2], &[1_i32, 2_i32]);

    assert_eq!(&z[..], &[1_i32, 2_i32]);
}
