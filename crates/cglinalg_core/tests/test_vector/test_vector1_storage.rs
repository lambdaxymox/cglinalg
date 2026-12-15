use cglinalg_core::Vector1;

#[test]
fn test_components1() {
    let vector = Vector1::new(1_i32);

    assert_eq!(vector[0], 1_i32);
}

#[test]
fn test_components2() {
    let vector = Vector1::new(1_i32);

    assert_eq!(vector.x, vector[0]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let vector = Vector1::new(1_f32);

    assert_eq!(vector[1], vector[1]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let vector = Vector1::new(1_f32);

    assert_eq!(vector[usize::MAX], vector[usize::MAX]);
}

#[test]
fn test_all_slices() {
    let vector = Vector1::new(1_i32);

    assert_eq!(&vector[0..0], &[]);
    assert_eq!(&vector[1..1], &[]);

    assert_eq!(&vector[0..1], &[1_i32]);

    assert_eq!(&vector[0..], &[1_i32]);
    assert_eq!(&vector[1..], &[]);

    assert_eq!(&vector[..0], &[]);
    assert_eq!(&vector[..1], &[1_i32]);

    assert_eq!(&vector[..], &[1_i32]);
}
