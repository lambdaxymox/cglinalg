use cglinalg_core::Matrix3x4;

#[rustfmt::skip]
#[test]
fn test_components1() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[0][0], 1_i32);
    assert_eq!(matrix[0][1], 2_i32);
    assert_eq!(matrix[0][2], 3_i32);
    assert_eq!(matrix[1][0], 4_i32);
    assert_eq!(matrix[1][1], 5_i32);
    assert_eq!(matrix[1][2], 6_i32);
    assert_eq!(matrix[2][0], 7_i32);
    assert_eq!(matrix[2][1], 8_i32);
    assert_eq!(matrix[2][2], 9_i32);
    assert_eq!(matrix[3][0], 10_i32);
    assert_eq!(matrix[3][1], 11_i32);
    assert_eq!(matrix[3][2], 12_i32);
}

#[rustfmt::skip]
#[test]
fn test_components2() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c0r1, matrix[0][1]);
    assert_eq!(matrix.c0r2, matrix[0][2]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c1r1, matrix[1][1]);
    assert_eq!(matrix.c1r2, matrix[1][2]);
    assert_eq!(matrix.c2r0, matrix[2][0]);
    assert_eq!(matrix.c2r1, matrix[2][1]);
    assert_eq!(matrix.c2r2, matrix[2][2]);
    assert_eq!(matrix.c3r0, matrix[3][0]);
    assert_eq!(matrix.c3r1, matrix[3][1]);
    assert_eq!(matrix.c3r2, matrix[3][2]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds1() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[4][0], matrix[4][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds2() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[0][3], matrix[0][3]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds3() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[4][3], matrix[4][3]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds4() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds5() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_components_out_of_bounds6() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices1() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(&matrix[0][0..0], &[]);
    assert_eq!(&matrix[0][1..1], &[]);
    assert_eq!(&matrix[0][2..2], &[]);
    assert_eq!(&matrix[0][3..3], &[]);

    assert_eq!(&matrix[0][0..1], &[1_i32]);
    assert_eq!(&matrix[0][1..2], &[2_i32]);
    assert_eq!(&matrix[0][2..3], &[3_i32]);

    assert_eq!(&matrix[0][0..2], &[1_i32, 2_i32]);
    assert_eq!(&matrix[0][1..3], &[2_i32, 3_i32]);

    assert_eq!(&matrix[0][0..3], &[1_i32, 2_i32, 3_i32]);

    assert_eq!(&matrix[0][0..], &[1_i32, 2_i32, 3_i32]);
    assert_eq!(&matrix[0][1..], &[2_i32, 3_i32]);
    assert_eq!(&matrix[0][2..], &[3_i32]);
    assert_eq!(&matrix[0][3..], &[]);

    assert_eq!(&matrix[0][..0], &[]);
    assert_eq!(&matrix[0][..1], &[1_i32]);
    assert_eq!(&matrix[0][..2], &[1_i32, 2_i32]);
    assert_eq!(&matrix[0][..3], &[1_i32, 2_i32, 3_i32]);

    assert_eq!(&matrix[0][..], &[1_i32, 2_i32, 3_i32]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices2() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(&matrix[1][0..0], &[]);
    assert_eq!(&matrix[1][1..1], &[]);
    assert_eq!(&matrix[1][2..2], &[]);
    assert_eq!(&matrix[1][3..3], &[]);

    assert_eq!(&matrix[1][0..1], &[4_i32]);
    assert_eq!(&matrix[1][1..2], &[5_i32]);
    assert_eq!(&matrix[1][2..3], &[6_i32]);

    assert_eq!(&matrix[1][0..2], &[4_i32, 5_i32]);
    assert_eq!(&matrix[1][1..3], &[5_i32, 6_i32]);

    assert_eq!(&matrix[1][0..3], &[4_i32, 5_i32, 6_i32]);

    assert_eq!(&matrix[1][0..], &[4_i32, 5_i32, 6_i32]);
    assert_eq!(&matrix[1][1..], &[5_i32, 6_i32]);
    assert_eq!(&matrix[1][2..], &[6_i32]);
    assert_eq!(&matrix[1][3..], &[]);

    assert_eq!(&matrix[1][..0], &[]);
    assert_eq!(&matrix[1][..1], &[4_i32]);
    assert_eq!(&matrix[1][..2], &[4_i32, 5_i32]);
    assert_eq!(&matrix[1][..3], &[4_i32, 5_i32, 6_i32]);

    assert_eq!(&matrix[1][..], &[4_i32, 5_i32, 6_i32]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices3() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(&matrix[2][0..0], &[]);
    assert_eq!(&matrix[2][1..1], &[]);
    assert_eq!(&matrix[2][2..2], &[]);
    assert_eq!(&matrix[2][3..3], &[]);

    assert_eq!(&matrix[2][0..1], &[7_i32]);
    assert_eq!(&matrix[2][1..2], &[8_i32]);
    assert_eq!(&matrix[2][2..3], &[9_i32]);

    assert_eq!(&matrix[2][0..2], &[7_i32, 8_i32]);
    assert_eq!(&matrix[2][1..3], &[8_i32, 9_i32]);

    assert_eq!(&matrix[2][0..3], &[7_i32, 8_i32, 9_i32]);

    assert_eq!(&matrix[2][0..], &[7_i32, 8_i32, 9_i32]);
    assert_eq!(&matrix[2][1..], &[8_i32, 9_i32]);
    assert_eq!(&matrix[2][2..], &[9_i32]);
    assert_eq!(&matrix[2][3..], &[]);

    assert_eq!(&matrix[2][..0], &[]);
    assert_eq!(&matrix[2][..1], &[7_i32]);
    assert_eq!(&matrix[2][..2], &[7_i32, 8_i32]);
    assert_eq!(&matrix[2][..3], &[7_i32, 8_i32, 9_i32]);

    assert_eq!(&matrix[2][..], &[7_i32, 8_i32, 9_i32]);
}

#[rustfmt::skip]
#[test]
fn test_all_slices4() {
    let matrix = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );

    assert_eq!(&matrix[3][0..0], &[]);
    assert_eq!(&matrix[3][1..1], &[]);
    assert_eq!(&matrix[3][2..2], &[]);
    assert_eq!(&matrix[3][3..3], &[]);

    assert_eq!(&matrix[3][0..1], &[10_i32]);
    assert_eq!(&matrix[3][1..2], &[11_i32]);
    assert_eq!(&matrix[3][2..3], &[12_i32]);

    assert_eq!(&matrix[3][0..2], &[10_i32, 11_i32]);
    assert_eq!(&matrix[3][1..3], &[11_i32, 12_i32]);

    assert_eq!(&matrix[3][0..3], &[10_i32, 11_i32, 12_i32]);

    assert_eq!(&matrix[3][0..], &[10_i32, 11_i32, 12_i32]);
    assert_eq!(&matrix[3][1..], &[11_i32, 12_i32]);
    assert_eq!(&matrix[3][2..], &[12_i32]);
    assert_eq!(&matrix[3][3..], &[]);

    assert_eq!(&matrix[3][..0], &[]);
    assert_eq!(&matrix[3][..1], &[10_i32]);
    assert_eq!(&matrix[3][..2], &[10_i32, 11_i32]);
    assert_eq!(&matrix[3][..3], &[10_i32, 11_i32, 12_i32]);

    assert_eq!(&matrix[3][..], &[10_i32, 11_i32, 12_i32]);
}
