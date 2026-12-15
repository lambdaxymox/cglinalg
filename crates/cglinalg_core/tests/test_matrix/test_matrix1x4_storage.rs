use cglinalg_core::Matrix1x4;

#[test]
fn test_components1() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[0][0], 1_i32);
    assert_eq!(matrix[1][0], 2_i32);
    assert_eq!(matrix[2][0], 3_i32);
    assert_eq!(matrix[3][0], 4_i32);
}

#[test]
fn test_components2() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c2r0, matrix[2][0]);
    assert_eq!(matrix.c3r0, matrix[3][0]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[4][0], matrix[4][0]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[0][1], matrix[0][1]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds3() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[4][1], matrix[4][1]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds4() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds5() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[test]
#[should_panic]
fn test_components_out_of_bounds6() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[test]
fn test_all_slices1() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(&matrix[0][0..0], &[]);
    assert_eq!(&matrix[0][1..1], &[]);

    assert_eq!(&matrix[0][0..1], &[1_i32]);

    assert_eq!(&matrix[0][0..], &[1_i32]);
    assert_eq!(&matrix[0][1..], &[]);

    assert_eq!(&matrix[0][..0], &[]);
    assert_eq!(&matrix[0][..1], &[1_i32]);

    assert_eq!(&matrix[0][..], &[1_i32]);
}

#[test]
fn test_all_slices2() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(&matrix[1][0..0], &[]);
    assert_eq!(&matrix[1][1..1], &[]);

    assert_eq!(&matrix[1][0..1], &[2_i32]);

    assert_eq!(&matrix[1][0..], &[2_i32]);
    assert_eq!(&matrix[1][1..], &[]);

    assert_eq!(&matrix[1][..0], &[]);
    assert_eq!(&matrix[1][..1], &[2_i32]);

    assert_eq!(&matrix[1][..], &[2_i32]);
}

#[test]
fn test_all_slices3() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(&matrix[2][0..0], &[]);
    assert_eq!(&matrix[2][1..1], &[]);

    assert_eq!(&matrix[2][0..1], &[3_i32]);

    assert_eq!(&matrix[2][0..], &[3_i32]);
    assert_eq!(&matrix[2][1..], &[]);

    assert_eq!(&matrix[2][..0], &[]);
    assert_eq!(&matrix[2][..1], &[3_i32]);

    assert_eq!(&matrix[2][..], &[3_i32]);
}

#[test]
fn test_all_slices4() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(&matrix[3][0..0], &[]);
    assert_eq!(&matrix[3][1..1], &[]);

    assert_eq!(&matrix[3][0..1], &[4_i32]);

    assert_eq!(&matrix[3][0..], &[4_i32]);
    assert_eq!(&matrix[3][1..], &[]);

    assert_eq!(&matrix[3][..0], &[]);
    assert_eq!(&matrix[3][..1], &[4_i32]);

    assert_eq!(&matrix[3][..], &[4_i32]);
}
