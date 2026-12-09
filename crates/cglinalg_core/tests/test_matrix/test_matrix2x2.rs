use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix2x2,
    Vector2,
};

#[rustfmt::skip]
#[test]
fn test_matrix_components1() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[0][0], 1_i32);
    assert_eq!(matrix[0][1], 2_i32);
    assert_eq!(matrix[1][0], 3_i32);
    assert_eq!(matrix[1][1], 4_i32);
}

#[rustfmt::skip]
#[test]
fn test_matrix_components2() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c0r1, matrix[0][1]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c1r1, matrix[1][1]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds1() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[2][0], matrix[2][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds2() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[0][2], matrix[0][2]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds3() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[2][2], matrix[2][2]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds4() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds5() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds6() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[test]
fn test_identity_matrix_times_identity_matrix_equals_identity_matrix() {
    let identity_matrix: Matrix2x2<f32> = Matrix2x2::identity();

    assert_eq!(identity_matrix * identity_matrix, identity_matrix);
}

#[test]
fn test_zero_matrix_times_zero_matrix_equals_zero_matrix() {
    let zero_matrix: Matrix2x2<f32> = Matrix2x2::zero();

    assert_eq!(zero_matrix * zero_matrix, zero_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix1() {
    let a_matrix = Matrix2x2::new(
        80_f32,      23.43_f32,
        426.1_f32,   23.5724_f32,
    );
    let b_matrix = Matrix2x2::new(
        36.84_f32,   427.46894_f32,
        7.04217_f32, 61.891390_f32,
    );
    // let expected = Matrix2x2::new(
    //     185091.72_f32, 10939.63_f32,
    //     26935.295_f32, 1623.9266_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix2x2::identity();
    let b_matrix_times_identity = b_matrix * Matrix2x2::identity();

    assert_eq!(a_matrix_times_identity, a_matrix);
    assert_eq!(b_matrix_times_identity, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero1() {
    let a_matrix = Matrix2x2::new(
        80_f32,      23.43_f32,
        426.1_f32,   23.5724_f32,
    );
    let b_matrix = Matrix2x2::new(
        36.84_f32,   427.46894_f32,
        7.04217_f32, 61.891390_f32,
    );
    // let expected = Matrix2x2::new(
    //     185091.72_f32, 10939.63_f32,
    //     26935.295_f32, 1623.9266_f32,
    // );
    let a_matrix_times_zero_matrix = a_matrix * Matrix2x2::zero();
    let b_matrix_times_zero_matrix = b_matrix * Matrix2x2::zero();

    assert_eq!(a_matrix_times_zero_matrix, Matrix2x2::zero());
    assert_eq!(b_matrix_times_zero_matrix, Matrix2x2::zero());
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero1() {
    let a_matrix = Matrix2x2::new(
        80_f32,      23.43_f32,
        426.1_f32,   23.5724_f32,
    );
    let b_matrix = Matrix2x2::new(
        36.84_f32,   427.46894_f32,
        7.04217_f32, 61.891390_f32,
    );
    // let expected = Matrix2x2::new(
    //     185091.72_f32, 10939.63_f32,
    //     26935.295_f32, 1623.9266_f32,
    // );
    let zero_times_a_matrix = Matrix2x2::zero() * a_matrix;
    let zero_times_b_matrix = Matrix2x2::zero() * b_matrix;

    assert_eq!(zero_times_a_matrix, Matrix2x2::zero());
    assert_eq!(zero_times_b_matrix, Matrix2x2::zero());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_identity_times_matrix1() {
    let a_matrix = Matrix2x2::new(
        80_f32,      23.43_f32,
        426.1_f32,   23.5724_f32,
    );
    let b_matrix = Matrix2x2::new(
        36.84_f32,   427.46894_f32,
        7.04217_f32, 61.891390_f32,
    );
    // let expected = Matrix2x2::new(
    //     185091.72_f32, 10939.63_f32,
    //     26935.295_f32, 1623.9266_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix2x2::identity();
    let identity_times_a_matrix = Matrix2x2::identity() * a_matrix;
    let b_matrix_times_identity = b_matrix * Matrix2x2::identity();
    let identity_times_b_matrix = Matrix2x2::identity() * b_matrix;

    assert_eq!(a_matrix_times_identity, identity_times_a_matrix);
    assert_eq!(b_matrix_times_identity, identity_times_b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_transpose_equals_matrix1() {
    let a_matrix = Matrix2x2::new(
        80_f32,      23.43_f32,
        426.1_f32,   23.5724_f32,
    );
    let b_matrix = Matrix2x2::new(
        36.84_f32,   427.46894_f32,
        7.04217_f32, 61.891390_f32,
    );
    // let expected = Matrix2x2::new(
    //     185091.72_f32, 10939.63_f32,
    //     26935.295_f32, 1623.9266_f32,
    // );
    let a_matrix_transpose_transpose = a_matrix.transpose().transpose();
    let b_matrix_transpose_transpose = b_matrix.transpose().transpose();

    assert_eq!(a_matrix_transpose_transpose, a_matrix);
    assert_eq!(b_matrix_transpose_transpose, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication1() {
    let a_matrix = Matrix2x2::new(
        80_f32,      23.43_f32,
        426.1_f32,   23.5724_f32,
    );
    let b_matrix = Matrix2x2::new(
        36.84_f32,   427.46894_f32,
        7.04217_f32, 61.891390_f32,
    );
    let expected = Matrix2x2::new(
        185091.72_f32, 10939.63_f32,
        26935.295_f32, 1623.9266_f32,
    );
    let result = a_matrix * b_matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f32>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix2() {
    let a_matrix = Matrix2x2::new(
        68.32_f32, 0_f32,
        0_f32,     37.397_f32,
    );
    let b_matrix = Matrix2x2::new(
        57.72_f32, 0_f32,
        0_f32,     9.5433127_f32,
    );
    // let expected = Matrix2x2::new(
    //     3943.4304_f32, 0_f32,
    //     0_f32,         356.89127_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix2x2::identity();
    let b_matrix_times_identity = b_matrix * Matrix2x2::identity();

    assert_eq!(a_matrix_times_identity, a_matrix);
    assert_eq!(b_matrix_times_identity, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero2() {
    let a_matrix = Matrix2x2::new(
        68.32_f32, 0_f32,
        0_f32,     37.397_f32,
    );
    let b_matrix = Matrix2x2::new(
        57.72_f32, 0_f32,
        0_f32,     9.5433127_f32,
    );
    // let expected = Matrix2x2::new(
    //     3943.4304_f32, 0_f32,
    //     0_f32,         356.89127_f32,
    // );
    let a_matrix_times_zero_matrix = a_matrix * Matrix2x2::zero();
    let b_matrix_times_zero_matrix = b_matrix * Matrix2x2::zero();

    assert_eq!(a_matrix_times_zero_matrix, Matrix2x2::zero());
    assert_eq!(b_matrix_times_zero_matrix, Matrix2x2::zero());
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero2() {
    let a_matrix = Matrix2x2::new(
        68.32_f32, 0_f32,
        0_f32,     37.397_f32,
    );
    let b_matrix = Matrix2x2::new(
        57.72_f32, 0_f32,
        0_f32,     9.5433127_f32,
    );
    // let expected = Matrix2x2::new(
    //     3943.4304_f32, 0_f32,
    //     0_f32,         356.89127_f32,
    // );
    let zero_times_a_matrix = Matrix2x2::zero() * a_matrix;
    let zero_times_b_matrix = Matrix2x2::zero() * b_matrix;

    assert_eq!(zero_times_a_matrix, Matrix2x2::zero());
    assert_eq!(zero_times_b_matrix, Matrix2x2::zero());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_identity_times_matrix2() {
    let a_matrix = Matrix2x2::new(
        68.32_f32, 0_f32,
        0_f32,     37.397_f32,
    );
    let b_matrix = Matrix2x2::new(
        57.72_f32, 0_f32,
        0_f32,     9.5433127_f32,
    );
    // let expected = Matrix2x2::new(
    //     3943.4304_f32, 0_f32,
    //     0_f32,         356.89127_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix2x2::identity();
    let identity_times_a_matrix = Matrix2x2::identity() * a_matrix;
    let b_matrix_times_identity = b_matrix * Matrix2x2::identity();
    let identity_times_b_matrix = Matrix2x2::identity() * b_matrix;

    assert_eq!(a_matrix_times_identity, identity_times_a_matrix);
    assert_eq!(b_matrix_times_identity, identity_times_b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_transpose_equals_matrix2() {
    let a_matrix = Matrix2x2::new(
        68.32_f32, 0_f32,
        0_f32,     37.397_f32,
    );
    let b_matrix = Matrix2x2::new(
        57.72_f32, 0_f32,
        0_f32,     9.5433127_f32,
    );
    // let expected = Matrix2x2::new(
    //     3943.4304_f32, 0_f32,
    //     0_f32,         356.89127_f32,
    // );
    let a_matrix_transpose_transpose = a_matrix.transpose().transpose();
    let b_matrix_transpose_transpose = b_matrix.transpose().transpose();

    assert_eq!(a_matrix_transpose_transpose, a_matrix);
    assert_eq!(b_matrix_transpose_transpose, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication2() {
    let a_matrix = Matrix2x2::new(
        68.32_f32, 0_f32,
        0_f32,     37.397_f32,
    );
    let b_matrix = Matrix2x2::new(
        57.72_f32, 0_f32,
        0_f32,     9.5433127_f32,
    );
    let expected = Matrix2x2::new(
        3943.4304_f32, 0_f32,
        0_f32,         356.89127_f32,
    );
    let result = a_matrix * b_matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f32>::EPSILON);
}

#[test]
fn test_identity_transpose_equals_identity() {
    let identity = Matrix2x2::<f32>::identity();
    let identity_transpose = identity.transpose();

    assert_eq!(identity, identity_transpose);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_cols() {
    let c0 = Vector2::new(1_i32, 2_i32);
    let c1 = Vector2::new(3_i32, 4_i32);
    let columns = [c0, c1];
    let expected = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );
    let result = Matrix2x2::from_columns(&columns);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_rows() {
    let r0 = Vector2::new(1_i32, 2_i32);
    let r1 = Vector2::new(3_i32, 4_i32);
    let rows = [r0, r1];
    let expected = Matrix2x2::new(
        1_i32, 3_i32,
        2_i32, 4_i32,
    );
    let result = Matrix2x2::from_rows(&rows);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_constant_times_identity_is_constant_along_diagonal() {
    let c = 802.3435169_f64;
    let identity = Matrix2x2::identity();
    let expected = Matrix2x2::new(
        c,     0_f64,
        0_f64, c,
    );

    assert_eq!(identity * c, expected);
}

#[rustfmt::skip]
#[test]
fn test_identity_divide_constant_is_constant_inverse_along_diagonal() {
    let c = 802.3435169_f64;
    let identity = Matrix2x2::identity();
    let expected = Matrix2x2::new(
        1_f64 / c, 0_f64,
        0_f64,     1_f64 / c,
    );

    assert_eq!(identity / c, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_plus_zero_equals_matrix() {
    let zero_matrix = Matrix2x2::zero();
    let matrix = Matrix2x2::new(
        36.84_f64, 427.46_f64,
        7.47_f64,  61.89_f64,
    );

    assert_eq!(matrix + zero_matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_zero_plus_matrix_equals_matrix() {
    let zero_matrix = Matrix2x2::zero();
    let matrix = Matrix2x2::new(
        36.84_f64, 427.46_f64,
        7.47_f64,  61.89_f64,
    );

    assert_eq!(zero_matrix + matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_zero_determinant() {
    let matrix = Matrix2x2::new(
        1_f64, 2_f64,
        4_f64, 8_f64,
    );

    assert_eq!(matrix.determinant(), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_lower_triangular_matrix_determinant() {
    let matrix = Matrix2x2::new(
        2_f64,  0_f64,
        5_f64,  3_f64,
    );

    assert_eq!(matrix.determinant(), 2_f64 * 3_f64);
}

#[rustfmt::skip]
#[test]
fn test_upper_triangular_matrix_determinant() {
    let matrix = Matrix2x2::new(
        2_f64,  5_f64,
        0_f64,  3_f64,
    );

    assert_eq!(matrix.determinant(), 2_f64 * 3_f64);
}

#[rustfmt::skip]
#[test]
fn test_matrix_inverse() {
    let matrix = Matrix2x2::new(
         5_f64, 1_f64,
         1_f64, 5_f64,
    );
    let expected = (1_f64 / 24_f64) * Matrix2x2::new(
         5_f64, -1_f64,
        -1_f64,  5_f64,
    );
    let result = matrix.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_identity_is_invertible() {
    let identity: Matrix2x2<f64> = Matrix2x2::identity();

    assert!(identity.is_invertible());
}

#[test]
fn test_identity_inverse_is_identity() {
    let result: Matrix2x2<f64> = Matrix2x2::identity().try_inverse().unwrap();
    let expected: Matrix2x2<f64> = Matrix2x2::identity();

    assert_eq!(result, expected);
}

#[test]
fn test_inverse_diagonal_matrix() {
    let matrix = 4_f64 * Matrix2x2::identity();
    let expected = (1_f64 / 4_f64) * Matrix2x2::identity();
    let result = matrix.try_inverse().unwrap();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_nonzero_determinant_is_invertible() {
    let matrix = Matrix2x2::new(
        1_f32, 2_f32,
        3_f32, 4_f32,
    );

    assert!(matrix.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_zero_determinant_is_not_invertible() {
    let matrix = Matrix2x2::new(
        1_f32, 2_f32,
        4_f32, 8_f32,
    );

    assert!(!matrix.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_noninvertible_matrix_returns_none() {
    let matrix = Matrix2x2::new(
        1_f32, 2_f32,
        4_f32, 8_f32,
    );

    assert!(matrix.try_inverse().is_none());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_inverse_is_identity() {
    let matrix = Matrix2x2::new(
        36.84_f64, 427.46_f64,
        7.47_f64,  61.89_f64,
    );
    let matrix_inverse = matrix.try_inverse().unwrap();
    let identity = Matrix2x2::identity();

    assert_relative_eq!(matrix * matrix_inverse, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_inverse_times_matrix_is_identity() {
    let matrix = Matrix2x2::new(
        36.84_f64, 427.46_f64,
        7.47_f64,  61.89_f64,
    );
    let matrix_inverse = matrix.try_inverse().unwrap();
    let identity = Matrix2x2::identity();

    assert_relative_eq!(matrix_inverse * matrix, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_constant_times_matrix_inverse_equals_constant_inverse_times_matrix_inverse() {
    let matrix = Matrix2x2::new(
        80_f64,    426.1_f64,
        23.43_f64, 23.5724_f64,
    );
    let constant: f64 = 4_f64;
    let constant_times_matrix_inverse = (constant * matrix).try_inverse().unwrap();
    let constant_inverse_times_matrix_inverse = (1_f64 / constant) * matrix.try_inverse().unwrap();

    assert_eq!(constant_times_matrix_inverse, constant_inverse_times_matrix_inverse);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_inverse_equals_matrix_inverse_transpose() {
    let matrix = Matrix2x2::new(
        80_f64,    426.1_f64,
        23.43_f64, 23.5724_f64,
    );
    let matrix_transpose_inverse = matrix.transpose().try_inverse().unwrap();
    let matrix_inverse_transpose = matrix.try_inverse().unwrap().transpose();

    assert_eq!(matrix_transpose_inverse, matrix_inverse_transpose);
}

#[rustfmt::skip]
#[test]
fn test_matrix_inverse_inverse_equals_matrix() {
    let matrix = Matrix2x2::new(
        80_f64,    426.1_f64,
        23.43_f64, 23.5724_f64,
    );
    let result = matrix.try_inverse().unwrap().try_inverse().unwrap();
    let expected = matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_elements_should_be_column_major_order() {
    let matrix = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );

    assert_eq!(matrix.c0r0, matrix[0][0]);
    assert_eq!(matrix.c0r1, matrix[0][1]);
    assert_eq!(matrix.c1r0, matrix[1][0]);
    assert_eq!(matrix.c1r1, matrix[1][1]);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_columns() {
    let mut result = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );
    result.swap_columns(0, 1);
    let expected = Matrix2x2::new(
        3_i32, 4_i32,
        1_i32, 2_i32,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_rows() {
    let mut result = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );
    result.swap_rows(0, 1);
    let expected = Matrix2x2::new(
        2_i32, 1_i32,
        4_i32, 3_i32,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_elements() {
    let mut result = Matrix2x2::new(
        1_i32, 2_i32,
        3_i32, 4_i32,
    );
    result.swap((0, 0), (1, 1));
    let expected = Matrix2x2::new(
        4_i32, 2_i32,
        3_i32, 1_i32,
    );

    assert_eq!(result, expected);
}

#[test]
fn test_from_scale() {
    let matrix = Matrix2x2::from_scale(3_i32);
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();
    let expected = unit_x * 3_i32 + unit_y * 3_i32;
    let result = matrix * Vector2::new(1_i32, 1_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_from_nonuniform_scale() {
    let matrix = Matrix2x2::from_nonuniform_scale(&Vector2::new(3_i32, 7_i32));
    let unit_x = Vector2::unit_x();
    let unit_y = Vector2::unit_y();
    let expected = unit_x * 3_i32 + unit_y * 7_i32;
    let result = matrix * Vector2::new(1_i32, 1_i32);

    assert_eq!(result, expected);
}
