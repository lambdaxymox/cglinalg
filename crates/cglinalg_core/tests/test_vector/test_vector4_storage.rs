use cglinalg_core::Vector4;

#[test]
fn test_components1() {
    let vector = Vector4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(vector[0], 1_i32);
    assert_eq!(vector[1], 2_i32);
    assert_eq!(vector[2], 3_i32);
    assert_eq!(vector[3], 4_i32);
}

#[test]
fn test_components2() {
    let vector = Vector4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(vector.x, vector[0]);
    assert_eq!(vector.y, vector[1]);
    assert_eq!(vector.z, vector[2]);
    assert_eq!(vector.w, vector[3]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let vector = Vector4::new(1_f32, 2_f32, 3_f32, 4_f32);

    assert_eq!(vector[4], vector[4]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let vector = Vector4::new(1_f32, 2_f32, 3_f32, 4_f32);

    assert_eq!(vector[usize::MAX], vector[usize::MAX]);
}

#[test]
fn test_all_slices() {
    let vector = Vector4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(&vector[0..0], &[]);
    assert_eq!(&vector[1..1], &[]);
    assert_eq!(&vector[2..2], &[]);
    assert_eq!(&vector[3..3], &[]);
    assert_eq!(&vector[4..4], &[]);

    assert_eq!(&vector[0..1], &[1_i32]);
    assert_eq!(&vector[1..2], &[2_i32]);
    assert_eq!(&vector[2..3], &[3_i32]);
    assert_eq!(&vector[3..4], &[4_i32]);

    assert_eq!(&vector[0..2], &[1_i32, 2_i32]);
    assert_eq!(&vector[1..3], &[2_i32, 3_i32]);
    assert_eq!(&vector[2..4], &[3_i32, 4_i32]);

    assert_eq!(&vector[0..3], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&vector[1..4], &[2_i32, 3_i32, 4_i32]);

    assert_eq!(&vector[0..4], &[1_i32, 2_i32, 3_i32, 4_i32]);

    assert_eq!(&vector[0..], &[1_i32, 2_i32, 3_i32, 4_i32]);
    assert_eq!(&vector[1..], &[2_i32, 3_i32, 4_i32]);
    assert_eq!(&vector[2..], &[3_i32, 4_i32]);
    assert_eq!(&vector[3..], &[4_i32]);
    assert_eq!(&vector[4..], &[]);

    assert_eq!(&vector[..0], &[]);
    assert_eq!(&vector[..1], &[1_i32]);
    assert_eq!(&vector[..2], &[1_i32, 2_i32]);
    assert_eq!(&vector[..3], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&vector[..4], &[1_i32, 2_i32, 3_i32, 4_i32]);

    assert_eq!(&vector[..], &[1_i32, 2_i32, 3_i32, 4_i32]);
}
