use cglinalg_core::{
    Matrix1x4,
    Matrix4x4,
    Vector1,
    Vector4,
};

#[test]
fn test_matrix_components1() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[0][0], 1_i32);
    assert_eq!(matrix[1][0], 2_i32);
    assert_eq!(matrix[2][0], 3_i32);
    assert_eq!(matrix[3][0], 4_i32);
}

#[test]
fn test_matrix_components2() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c2r0, matrix[2][0]);
    assert_eq!(matrix.c3r0, matrix[3][0]);
}

#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds1() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[4][0], matrix[4][0]);
}

#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds2() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[0][1], matrix[0][1]);
}

#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds3() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[4][1], matrix[4][1]);
}

#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds4() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds5() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds6() {
    let matrix = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[test]
fn test_matrix_times_identity_equals_matrix() {
    let matrix = Matrix1x4::new(2_i32, 3_i32, 4_i32, 5_i32);
    let identity = Matrix4x4::identity();

    assert_eq!(matrix * identity, matrix);
}

#[test]
fn test_matrix_times_zero_equals_zero() {
    let matrix = Matrix1x4::new(33_i32, 54_i32, 19_i32, 5_i32);
    let zero_matrix4x4 = Matrix4x4::zero();
    let zero_matrix1x4 = Matrix1x4::zero();

    assert_eq!(matrix * zero_matrix4x4, zero_matrix1x4);
}

#[test]
fn test_zero_times_matrix_equals_zero() {
    let matrix = Matrix1x4::new(33_i32, 54_i32, 19_i32, 5_i32);
    let zero = 0_i32;
    let zero_matrix1x4 = Matrix1x4::zero();

    assert_eq!(zero * matrix, zero_matrix1x4);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication1() {
    let matrix1x4 = Matrix1x4::new(2_i32, 3_i32, 4_i32, 5_i32);
    let matrix4x4 = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32
    );
    let expected = Matrix1x4::new(40_i32, 96_i32, 152_i32, 208_i32);
    let result = matrix1x4 * matrix4x4;

    assert_eq!(result, expected);
}

#[test]
fn test_matrix_multiplication2() {
    let matrix1x4 = Matrix1x4::new(4_i32, 5_i32, 6_i32, 7_i32);
    let vector = Vector4::new(9_i32, 6_i32, -12_i32, -72_i32);
    let expected = Vector1::new(-510_i32);
    let result = matrix1x4 * vector;

    assert_eq!(result, expected);
}

#[test]
fn test_matrix_scalar_multiplication() {
    let matrix1x4 = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);
    let scalar = 13_i32;
    let expected = Matrix1x4::new(13_i32, 26_i32, 39_i32, 52_i32);
    let result = matrix1x4 * scalar;

    assert_eq!(result, expected);
}

#[test]
fn test_scalar_matrix_multiplication() {
    let matrix1x4 = Matrix1x4::new(1_i32, 2_i32, 3_i32, 4_i32);
    let scalar = 13_i32;
    let expected = Matrix1x4::new(13_i32, 26_i32, 39_i32, 52_i32);
    let result = scalar * matrix1x4;

    assert_eq!(result, expected);
}

#[test]
fn test_matrix_plus_zero_equals_matrix() {
    let zero_matrix1x4 = Matrix1x4::zero();
    let matrix = Matrix1x4::new(3684_i32, 42746_i32, 345_i32, 546_i32);

    assert_eq!(matrix + zero_matrix1x4, matrix);
}

#[test]
fn test_zero_plus_matrix_equals_matrix() {
    let zero_matrix1x4 = Matrix1x4::zero();
    let matrix = Matrix1x4::new(3684_i32, 42746_i32, 345_i32, 546_i32);

    assert_eq!(zero_matrix1x4 + matrix, matrix);
}

#[test]
fn test_addition() {
    let matrix1 = Matrix1x4::new(23_i32, 76_i32, 89_i32, 34_i32);
    let matrix2 = Matrix1x4::new(1_i32, 5_i32, 9_i32, 13_i32);
    let expected = Matrix1x4::new(24_i32, 81_i32, 98_i32, 47_i32);
    let result = matrix1 + matrix2;

    assert_eq!(result, expected);
}

#[test]
fn test_subtraction() {
    let matrix1 = Matrix1x4::new(3_i32, 6_i32, 9_i32, 12_i32);
    let matrix2 = Matrix1x4::new(1_i32, 15_i32, 29_i32, 6_i32);
    let expected = Matrix1x4::new(2_i32, -9_i32, -20_i32, 6_i32);
    let result = matrix1 - matrix2;

    assert_eq!(result, expected);
}

#[test]
fn test_matrix_minus_matrix_is_zero() {
    let matrix = Matrix1x4::new(3_i32, 6_i32, 9_i32, 12_i32);
    let zero_matrix1x4 = Matrix1x4::zero();

    assert_eq!(matrix - matrix, zero_matrix1x4);
}
