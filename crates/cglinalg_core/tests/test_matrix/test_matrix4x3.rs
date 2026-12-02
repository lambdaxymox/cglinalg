use cglinalg_core::{
    Matrix3x3,
    Matrix3x4,
    Matrix4x3,
    Matrix4x4,
    Vector3,
    Vector4,
};

#[rustfmt::skip]
#[test]
fn test_matrix_components1() {
    let matrix = Matrix4x3::new(
        1_i32, 2_i32,  3_i32,  4_i32,
        5_i32, 6_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix[0][0], 1_i32);
    assert_eq!(matrix[0][1], 2_i32);
    assert_eq!(matrix[0][2], 3_i32);
    assert_eq!(matrix[0][3], 4_i32);
    assert_eq!(matrix[1][0], 5_i32);
    assert_eq!(matrix[1][1], 6_i32);
    assert_eq!(matrix[1][2], 7_i32);
    assert_eq!(matrix[1][3], 8_i32);
    assert_eq!(matrix[2][0], 9_i32);
    assert_eq!(matrix[2][1], 10_i32);
    assert_eq!(matrix[2][2], 11_i32);
    assert_eq!(matrix[2][3], 12_i32);
}

#[rustfmt::skip]
#[test]
fn test_matrix_components2() {
    let matrix = Matrix4x3::new(
        1_i32, 2_i32,  3_i32,  4_i32,
        5_i32, 6_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c0r1, matrix[0][1]);
    assert_eq!(matrix.c0r2, matrix[0][2]);
    assert_eq!(matrix.c0r3, matrix[0][3]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c1r1, matrix[1][1]);
    assert_eq!(matrix.c1r2, matrix[1][2]);
    assert_eq!(matrix.c1r3, matrix[1][3]);
    assert_eq!(matrix.c2r0, matrix[2][0]);
    assert_eq!(matrix.c2r1, matrix[2][1]);
    assert_eq!(matrix.c2r2, matrix[2][2]);
    assert_eq!(matrix.c2r3, matrix[2][3]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds1() {
    let matrix = Matrix4x3::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );

    assert_eq!(matrix[0][4], matrix[0][4]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds2() {
    let matrix = Matrix4x3::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );

    assert_eq!(matrix[3][0], matrix[3][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds3() {
    let matrix = Matrix4x3::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );

    assert_eq!(matrix[3][4], matrix[3][4]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds4() {
    let matrix = Matrix4x3::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds5() {
    let matrix = Matrix4x3::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds6() {
    let matrix = Matrix4x3::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix() {
    let matrix = Matrix4x3::new(
        2_i32,  3_i32,  4_i32,  5_i32,
        6_i32,  7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32, 13_i32,
    );
    let identity = Matrix3x3::identity();

    assert_eq!(matrix * identity, matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero() {
    let matrix = Matrix4x3::new(
        33_i32, 54_i32,  19_i32, 345_i32,
        5_i32,  793_i32, 23_i32, 324_i32,
        23_i32, 98_i32,  84_i32, 89_i32,
    );
    let zero_matrix3x3 = Matrix3x3::zero();
    let zero_matrix4x3 = Matrix4x3::zero();

    assert_eq!(matrix * zero_matrix3x3, zero_matrix4x3);
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero() {
    let matrix = Matrix4x3::new(
        33_i32, 54_i32,  19_i32, 29_i32,
        5_i32,  234_i32, 98_i32, 7_i32,
        23_i32, 98_i32,  84_i32, 89_i32,
    );
    let zero = 0_i32;
    let zero_matrix4x3 = Matrix4x3::zero();

    assert_eq!(zero * matrix, zero_matrix4x3);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication1() {
    let matrix4x3 = Matrix4x3::new(
        2_i32, 3_i32,  4_i32,  5_i32,
        5_i32, 6_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );
    let matrix3x3 = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );
    let expected = Matrix4x3::new(
        39_i32,  45_i32,  51_i32,  57_i32,
        87_i32,  102_i32, 117_i32, 132_i32,
        135_i32, 159_i32, 183_i32, 207_i32,
    );
    let result = matrix4x3 * matrix3x3;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication2() {
    let matrix4x3 = Matrix4x3::new(
        2_i32, 3_i32, 4_i32,  5_i32,
        5_i32, 6_i32, 7_i32,  8_i32,
        8_i32, 9_i32, 10_i32, 11_i32,
    );
    let matrix3x4 = Matrix3x4::new(
        1_i32,  2_i32,  3_i32,
        4_i32,  5_i32,  6_i32,
        7_i32,  8_i32,  9_i32,
        10_i32, 11_i32, 12_i32,
    );
    let expected = Matrix4x4::new(
        36_i32,  42_i32,  48_i32,  54_i32,
        81_i32,  96_i32,  111_i32, 126_i32,
        126_i32, 150_i32, 174_i32, 198_i32,
        171_i32, 204_i32, 237_i32, 270_i32,
    );
    let result = matrix4x3 * matrix3x4;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication3() {
    let matrix4x3 = Matrix4x3::new(
        4_i32,  5_i32,  6_i32,  7_i32,
        8_i32,  9_i32,  10_i32, 11_i32,
        12_i32, 13_i32, 14_i32, 15_i32,
    );
    let vector = Vector3::new(9_i32, -6_i32, 34_i32);
    let expected = Vector4::new(396_i32, 433_i32, 470_i32, 507_i32);
    let result = matrix4x3 * vector;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_scalar_multiplication() {
    let matrix4x3 = Matrix4x3::new(
        1_i32, 2_i32,  3_i32,  4_i32,
        4_i32, 5_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );
    let scalar = 13_i32;
    let expected = Matrix4x3::new(
        13_i32,  26_i32,  39_i32,  52_i32,
        52_i32,  65_i32,  91_i32,  104_i32,
        117_i32, 130_i32, 143_i32, 156_i32,
    );
    let result = matrix4x3 * scalar;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_scalar_matrix_multiplication() {
    let matrix4x3 = Matrix4x3::new(
        1_i32, 2_i32,  3_i32,  4_i32,
        4_i32, 5_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );
    let scalar = 13_i32;
    let expected = Matrix4x3::new(
        13_i32,  26_i32,  39_i32,  52_i32,
        52_i32,  65_i32,  91_i32,  104_i32,
        117_i32, 130_i32, 143_i32, 156_i32,
    );
    let result = scalar * matrix4x3;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_plus_zero_equals_matrix() {
    let zero_matrix4x3 = Matrix4x3::zero();
    let matrix = Matrix4x3::new(
        3684_i32, 42746_i32, 345_i32, 456_i32,
        546_i32,  76_i32,    167_i32, 915_i32,
        320_i32,  2430_i32,  894_i32, 324_i32,
    );

    assert_eq!(matrix + zero_matrix4x3, matrix);
}

#[rustfmt::skip]
#[test]
fn test_zero_plus_matrix_equals_matrix() {
    let zero_matrix4x3 = Matrix4x3::zero();
    let matrix = Matrix4x3::new(
        3684_i32, 42746_i32, 345_i32, 456_i32,
        546_i32,  76_i32,    167_i32, 915_i32,
        320_i32,  2430_i32,  894_i32, 324_i32,
    );

    assert_eq!(zero_matrix4x3 + matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_addition() {
    let matrix1 = Matrix4x3::new(
        23_i32, 76_i32,  89_i32, 11_i32,
        34_i32, 324_i32, 75_i32, 62_i32,
        88_i32, 61_i32,  45_i32, 16_i32,
    );
    let matrix2 = Matrix4x3::new(
        1_i32,  5_i32,  9_i32,  82_i32,
        13_i32, 17_i32, 21_i32, 6_i32,
        29_i32, 91_i32, 64_i32, 43_i32,
    );
    let expected = Matrix4x3::new(
        24_i32,  81_i32,  98_i32,  93_i32,
        47_i32,  341_i32, 96_i32,  68_i32,
        117_i32, 152_i32, 109_i32, 59_i32,
    );
    let result = matrix1 + matrix2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_subtraction() {
    let matrix1 = Matrix4x3::new(
        3_i32,  6_i32,  9_i32,  65_i32,
        12_i32, 15_i32, 18_i32, 333_i32,
        28_i32, 71_i32, 4_i32,  92_i32,
    );
    let matrix2 = Matrix4x3::new(
        1_i32, 15_i32,  29_i32, 27_i32,
        6_i32, 234_i32, 93_i32, 38_i32,
        74_i32, 97_i32, 10_i32, 100_i32,
    );
    let expected = Matrix4x3::new(
        2_i32,  -9_i32,   -20_i32,  38_i32,
        6_i32,  -219_i32, -75_i32,  295_i32,
        -46_i32, -26_i32,  -6_i32,  -8_i32,
    );
    let result = matrix1 - matrix2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_minus_matrix_is_zero() {
    let matrix = Matrix4x3::new(
        3_i32,  6_i32,  9_i32,  12_i32,
        12_i32, 15_i32, 18_i32, 21_i32,
        34_i32, 17_i32, 8_i32,  84_i32,
    );
    let zero_matrix4x3 = Matrix4x3::zero();

    assert_eq!(matrix - matrix, zero_matrix4x3);
}

#[rustfmt::skip]
#[test]
fn test_transpose() {
    let matrix = Matrix4x3::new(
        1_i32, 2_i32,  3_i32,  4_i32,
        5_i32, 6_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );
    let expected = Matrix3x4::new(
        1_i32, 5_i32, 9_i32,
        2_i32, 6_i32, 10_i32,
        3_i32, 7_i32, 11_i32,
        4_i32, 8_i32, 12_i32,
    );
    let result = matrix.transpose();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_cols() {
    let c0 = Vector4::new(1_i32, 2_i32,  3_i32,  4_i32);
    let c1 = Vector4::new(5_i32, 6_i32,  7_i32,  8_i32);
    let c2 = Vector4::new(9_i32, 10_i32, 11_i32, 12_i32);
    let columns = [c0, c1, c2];
    let expected = Matrix4x3::new(
        1_i32, 2_i32,  3_i32,  4_i32,
        5_i32, 6_i32,  7_i32,  8_i32,
        9_i32, 10_i32, 11_i32, 12_i32,
    );
    let result = Matrix4x3::from_columns(&columns);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_rows() {
    let r0 = Vector3::new(1_i32,  2_i32,  3_i32);
    let r1 = Vector3::new(4_i32,  5_i32,  6_i32);
    let r2 = Vector3::new(7_i32,  8_i32,  9_i32);
    let r3 = Vector3::new(10_i32, 11_i32, 12_i32);
    let rows = [r0, r1, r2, r3];
    let expected = Matrix4x3::new(
        1_i32, 4_i32, 7_i32, 10_i32,
        2_i32, 5_i32, 8_i32, 11_i32,
        3_i32, 6_i32, 9_i32, 12_i32,
    );
    let result = Matrix4x3::from_rows(&rows);

    assert_eq!(result, expected);
}
