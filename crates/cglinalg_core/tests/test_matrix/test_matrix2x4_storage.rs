use cglinalg_core::Matrix2x4;

#[rustfmt::skip]
#[test]
fn test_components1() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[0][0], 1_i32);
    assert_eq!(matrix[0][1], 2_i32);
    assert_eq!(matrix[1][0], 3_i32);
    assert_eq!(matrix[1][1], 4_i32);
    assert_eq!(matrix[2][0], 5_i32);
    assert_eq!(matrix[2][1], 6_i32);
    assert_eq!(matrix[3][0], 7_i32);
    assert_eq!(matrix[3][1], 8_i32);
}

#[rustfmt::skip]
#[test]
fn test_components2() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c0r1, matrix[0][1]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c1r1, matrix[1][1]);
    assert_eq!(matrix.c2r0, matrix[2][0]);
    assert_eq!(matrix.c2r1, matrix[2][1]);
    assert_eq!(matrix.c3r0, matrix[3][0]);
    assert_eq!(matrix.c3r1, matrix[3][1]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[4][0], matrix[4][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[0][2], matrix[0][2]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds3() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[4][2], matrix[4][2]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds4() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds5() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds6() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices1() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(&matrix[0][0..0], &[]);
    assert_eq!(&matrix[0][1..1], &[]);
    assert_eq!(&matrix[0][2..2], &[]);

    assert_eq!(&matrix[0][0..1], &[1_i32]);
    assert_eq!(&matrix[0][1..2], &[2_i32]);

    assert_eq!(&matrix[0][0..2], &[1_i32, 2_i32]);

    assert_eq!(&matrix[0][0..], &[1_i32, 2_i32]);
    assert_eq!(&matrix[0][1..], &[2_i32]);
    assert_eq!(&matrix[0][2..], &[]);

    assert_eq!(&matrix[0][..0], &[]);
    assert_eq!(&matrix[0][..1], &[1_i32]);
    assert_eq!(&matrix[0][..2], &[1_i32, 2_i32]);

    assert_eq!(&matrix[0][..], &[1_i32, 2_i32]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices2() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(&matrix[1][0..0], &[]);
    assert_eq!(&matrix[1][1..1], &[]);
    assert_eq!(&matrix[1][2..2], &[]);

    assert_eq!(&matrix[1][0..1], &[3_i32]);
    assert_eq!(&matrix[1][1..2], &[4_i32]);

    assert_eq!(&matrix[1][0..2], &[3_i32, 4_i32]);

    assert_eq!(&matrix[1][0..], &[3_i32, 4_i32]);
    assert_eq!(&matrix[1][1..], &[4_i32]);
    assert_eq!(&matrix[1][2..], &[]);

    assert_eq!(&matrix[1][..0], &[]);
    assert_eq!(&matrix[1][..1], &[3_i32]);
    assert_eq!(&matrix[1][..2], &[3_i32, 4_i32]);

    assert_eq!(&matrix[1][..], &[3_i32, 4_i32]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices3() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(&matrix[2][0..0], &[]);
    assert_eq!(&matrix[2][1..1], &[]);
    assert_eq!(&matrix[2][2..2], &[]);

    assert_eq!(&matrix[2][0..1], &[5_i32]);
    assert_eq!(&matrix[2][1..2], &[6_i32]);

    assert_eq!(&matrix[2][0..2], &[5_i32, 6_i32]);

    assert_eq!(&matrix[2][0..], &[5_i32, 6_i32]);
    assert_eq!(&matrix[2][1..], &[6_i32]);
    assert_eq!(&matrix[2][2..], &[]);

    assert_eq!(&matrix[2][..0], &[]);
    assert_eq!(&matrix[2][..1], &[5_i32]);
    assert_eq!(&matrix[2][..2], &[5_i32, 6_i32]);

    assert_eq!(&matrix[2][..], &[5_i32, 6_i32]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices4() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );

    assert_eq!(&matrix[3][0..0], &[]);
    assert_eq!(&matrix[3][1..1], &[]);
    assert_eq!(&matrix[3][2..2], &[]);

    assert_eq!(&matrix[3][0..1], &[7_i32]);
    assert_eq!(&matrix[3][1..2], &[8_i32]);

    assert_eq!(&matrix[3][0..2], &[7_i32, 8_i32]);

    assert_eq!(&matrix[3][0..], &[7_i32, 8_i32]);
    assert_eq!(&matrix[3][1..], &[8_i32]);
    assert_eq!(&matrix[3][2..], &[]);

    assert_eq!(&matrix[3][..0], &[]);
    assert_eq!(&matrix[3][..1], &[7_i32]);
    assert_eq!(&matrix[3][..2], &[7_i32, 8_i32]);

    assert_eq!(&matrix[3][..], &[7_i32, 8_i32]);
}
