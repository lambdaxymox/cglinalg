use cglinalg_core::{
    Matrix2x2,
    Matrix2x4,
    Matrix4x2,
    Matrix4x4,
    Vector2,
    Vector4,
};

#[rustfmt::skip]
#[test]
fn test_matrix_components1() {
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
fn test_matrix_components2() {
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
fn test_matrix_components_out_of_bounds1() {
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
fn test_matrix_components_out_of_bounds2() {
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
fn test_matrix_components_out_of_bounds3() {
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
fn test_matrix_components_out_of_bounds4() {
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
fn test_matrix_components_out_of_bounds5() {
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
fn test_matrix_components_out_of_bounds6() {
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
fn test_matrix_times_identity_equals_matrix() {
    let matrix = Matrix2x4::new(
        2_i32, 3_i32,
        4_i32, 5_i32,
        6_i32, 7_i32,
        8_i32, 9_i32,
    );
    let identity = Matrix4x4::identity();

    assert_eq!(matrix * identity, matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero() {
    let matrix = Matrix2x4::new(
        33_i32,  54_i32,
        19_i32,  5_i32,
        793_i32, 23_i32,
        49_i32,  11_i32,
    );
    let zero_matrix4x4 = Matrix4x4::zero();
    let zero_matrix2x4 = Matrix2x4::zero();

    assert_eq!(matrix * zero_matrix4x4, zero_matrix2x4);
}

#[rustfmt::skip]
#[test]
fn test_zero_matrix_times_matrix_equals_zero() {
    let matrix = Matrix2x4::new(
        33_i32,  54_i32,
        19_i32,  5_i32,
        793_i32, 23_i32,
        49_i32,  11_i32,
    );
    let zero_matrix2x2 = Matrix2x2::zero();
    let zero_matrix2x4 = Matrix2x4::zero();

    assert_eq!(zero_matrix2x2 * matrix, zero_matrix2x4);
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero() {
    let matrix = Matrix2x4::new(
        33_i32,  54_i32,
        19_i32,  5_i32,
        234_i32, 98_i32,
        64_i32,  28_i32,
    );
    let zero = 0_i32;
    let zero_matrix2x4 = Matrix2x4::zero();

    assert_eq!(zero * matrix, zero_matrix2x4);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication1() {
    let matrix2x4 = Matrix2x4::new(
        2_i32, 3_i32,
        4_i32, 5_i32,
        6_i32, 7_i32,
        8_i32, 9_i32,
    );
    let matrix4x4 = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );
    let expected = Matrix2x4::new(
        60_i32,  70_i32,
        140_i32, 166_i32,
        220_i32, 262_i32,
        300_i32, 358_i32,
    );
    let result = matrix2x4 * matrix4x4;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication2() {
    let matrix2x4 = Matrix2x4::new(
        4_i32,  5_i32,
        6_i32,  7_i32,
        8_i32,  9_i32,
        10_i32, 11_i32,
    );
    let vector = Vector4::new(9_i32, 6_i32, -12_i32, -24_i32);
    let expected = Vector2::new(-264_i32, -285_i32);
    let result = matrix2x4 * vector;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication3() {
    let matrix2x4 = Matrix2x4::new(
        2_i32, 3_i32,
        4_i32, 5_i32,
        6_i32, 7_i32,
        8_i32, 9_i32,
    );
    let vector = Vector4::new(9_i32, -6_i32, 12_i32, 4_i32);
    let expected = Vector2::new(98_i32, 117_i32);
    let result = matrix2x4 * vector;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_scalar_multiplication() {
    let matrix2x4 = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 7_i32,
        8_i32, 9_i32,
    );
    let scalar = 13_i32;
    let expected = Matrix2x4::new(
        13_i32,  26_i32,
        39_i32,  52_i32,
        65_i32,  91_i32,
        104_i32, 117_i32,
    );
    let result = matrix2x4 * scalar;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_scalar_matrix_multiplication() {
    let matrix2x4 = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 7_i32,
        8_i32, 9_i32,
    );
    let scalar = 13_i32;
    let expected = Matrix2x4::new(
        13_i32,  26_i32,
        39_i32,  52_i32,
        65_i32,  91_i32,
        104_i32, 117_i32,
    );
    let result = scalar * matrix2x4;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_plus_zero_equals_matrix() {
    let zero_matrix2x4 = Matrix2x4::zero();
    let matrix = Matrix2x4::new(
        3684_i32, 42746_i32,
        345_i32,  546_i32,
        76_i32,   167_i32,
        415_i32,  251_i32,
    );

    assert_eq!(matrix + zero_matrix2x4, matrix);
}

#[rustfmt::skip]
#[test]
fn test_zero_plus_matrix_equals_matrix() {
    let zero_matrix2x4 = Matrix2x4::zero();
    let matrix = Matrix2x4::new(
        3684_i32, 42746_i32,
        345_i32,  546_i32,
        76_i32,   167_i32,
        415_i32,  251_i32,
    );

    assert_eq!(zero_matrix2x4 + matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_addition() {
    let matrix1 = Matrix2x4::new(
        23_i32,  76_i32,
        89_i32,  34_i32,
        324_i32, 75_i32,
        614_i32, 15_i32,
    );
    let matrix2 = Matrix2x4::new(
        1_i32,  5_i32,
        9_i32,  13_i32,
        17_i32, 21_i32,
        87_i32, 41_i32,
    );
    let expected = Matrix2x4::new(
        24_i32,  81_i32,
        98_i32,  47_i32,
        341_i32, 96_i32,
        701_i32, 56_i32,
    );
    let result = matrix1 + matrix2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_subtraction() {
    let matrix1 = Matrix2x4::new(
        3_i32,  6_i32,
        9_i32,  12_i32,
        15_i32, 18_i32,
        21_i32, 24_i32,
    );
    let matrix2 = Matrix2x4::new(
        1_i32,   15_i32,
        29_i32,  6_i32,
        234_i32, 93_i32,
        93_i32,  7_i32,
    );
    let expected = Matrix2x4::new(
        2_i32,   -9_i32,
        -20_i32,   6_i32,
        -219_i32, -75_i32,
        -72_i32,   17_i32,
    );
    let result = matrix1 - matrix2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_minus_matrix_is_zero() {
    let matrix = Matrix2x4::new(
        3_i32,  6_i32,
        9_i32,  12_i32,
        15_i32, 18_i32,
        21_i32, 24_i32,
    );
    let zero_matrix2x4 = Matrix2x4::zero();

    assert_eq!(matrix - matrix, zero_matrix2x4);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose() {
    let matrix = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );
    let expected = Matrix4x2::new(
        1_i32, 3_i32, 5_i32, 7_i32,
        2_i32, 4_i32, 6_i32, 8_i32,
    );
    let result = matrix.transpose();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_cols() {
    let c0 = Vector2::new(1_i32, 2_i32);
    let c1 = Vector2::new(3_i32, 4_i32);
    let c2 = Vector2::new(5_i32, 6_i32);
    let c3 = Vector2::new(7_i32, 8_i32);
    let columns = [c0, c1, c2, c3];
    let expected = Matrix2x4::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
        5_i32, 6_i32,
        7_i32, 8_i32,
    );
    let result = Matrix2x4::from_columns(&columns);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_rows() {
    let r0 = Vector4::new(1_i32, 2_i32, 3_i32, 4_i32);
    let r1 = Vector4::new(5_i32, 6_i32, 7_i32, 8_i32);
    let rows = [r0, r1];
    let expected = Matrix2x4::new(
        1_i32, 5_i32,
        2_i32, 6_i32,
        3_i32, 7_i32,
        4_i32, 8_i32,
    );
    let result = Matrix2x4::from_rows(&rows);

    assert_eq!(result, expected);
}
