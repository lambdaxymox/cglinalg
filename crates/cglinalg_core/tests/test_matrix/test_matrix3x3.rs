use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix3x3,
    Vector2,
    Vector3,
};

#[rustfmt::skip]
#[test]
fn test_matrix_components1() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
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
}

#[rustfmt::skip]
#[test]
fn test_matrix_components2() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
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
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds1() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(matrix[3][0], matrix[3][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds2() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(matrix[0][3], matrix[0][3]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds3() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(matrix[3][3], matrix[3][3]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds4() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds5() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds6() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[test]
fn test_identity_matrix_times_identity_matrix_equals_identity_matrix() {
    let identity_matrix: Matrix3x3<f32> = Matrix3x3::identity();

    assert_eq!(identity_matrix * identity_matrix, identity_matrix);
}

#[test]
fn test_zero_matrix_times_zero_matrix_equals_zero_matrix() {
    let zero_matrix: Matrix3x3<f32> = Matrix3x3::zero();

    assert_eq!(zero_matrix * zero_matrix, zero_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix1() {
    let a_matrix = Matrix3x3::new(
        80_f32,     426.1_f32,   43.393_f32,
        23.43_f32,  23.5724_f32, 1.27_f32,
        81.439_f32, 12.19_f32,   43.36_f32,
    );
    let b_matrix = Matrix3x3::new(
        36.84_f32,     7.04217_f32,  5.74_f32,
        427.46894_f32, 61.89139_f32, 96.27_f32,
        152.66_f32,    86.333_f32,   26.71_f32,
    );
    // let expected = Matrix3x3::new(
    //     3579.6579_f32,  15933.496_f32,   1856.4281_f32,
    //     43487.7660_f32, 184776.9752_f32, 22802.0289_f32,
    //     16410.8178_f32, 67409.1000_f32,  7892.1646_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix3x3::identity();
    let b_matrix_times_identity = b_matrix * Matrix3x3::identity();

    assert_eq!(a_matrix_times_identity, a_matrix);
    assert_eq!(b_matrix_times_identity, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero1() {
    let a_matrix = Matrix3x3::new(
        80_f32,     426.1_f32,   43.393_f32,
        23.43_f32,  23.5724_f32, 1.27_f32,
        81.439_f32, 12.19_f32,   43.36_f32
    );
    let b_matrix = Matrix3x3::new(
        36.84_f32,     7.04217_f32,  5.74_f32,
        427.46894_f32, 61.89139_f32, 96.27_f32,
        152.66_f32,    86.333_f32,   26.71_f32,
    );
    // let expected = Matrix3x3::new(
    //     3579.6579_f32,  15933.496_f32,   1856.4281_f32,
    //     43487.7660_f32, 184776.9752_f32, 22802.0289_f32,
    //     16410.8178_f32, 67409.1000_f32,  7892.1646_f32,
    // );
    let a_matrix_times_zero_matrix = a_matrix * Matrix3x3::zero();
    let b_matrix_times_zero_matrix = b_matrix * Matrix3x3::zero();

    assert_eq!(a_matrix_times_zero_matrix, Matrix3x3::zero());
    assert_eq!(b_matrix_times_zero_matrix, Matrix3x3::zero());
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero1() {
    let a_matrix = Matrix3x3::new(
        80_f32,     426.1_f32,   43.393_f32,
        23.43_f32,  23.5724_f32, 1.27_f32,
        81.439_f32, 12.19_f32,   43.36_f32,
    );
    let b_matrix = Matrix3x3::new(
        36.84_f32,     7.04217_f32,  5.74_f32,
        427.46894_f32, 61.89139_f32, 96.27_f32,
        152.66_f32,    86.333_f32,   26.71_f32,
    );
    // let expected = Matrix3x3::new(
    //     3579.6579_f32,  15933.496_f32,   1856.4281_f32,
    //     43487.7660_f32, 184776.9752_f32, 22802.0289_f32,
    //     16410.8178_f32, 67409.1000_f32,  7892.1646_f32,
    // );
    let zero_times_a_matrix = Matrix3x3::zero() * a_matrix;
    let zero_times_b_matrix = Matrix3x3::zero() * b_matrix;

    assert_eq!(zero_times_a_matrix, Matrix3x3::zero());
    assert_eq!(zero_times_b_matrix, Matrix3x3::zero());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_identity_times_matrix1() {
    let a_matrix = Matrix3x3::new(
        80_f32,     426.1_f32,   43.393_f32,
        23.43_f32,  23.5724_f32, 1.27_f32,
        81.439_f32, 12.19_f32,   43.36_f32,
    );
    let b_matrix = Matrix3x3::new(
        36.84_f32,     7.04217_f32,  5.74_f32,
        427.46894_f32, 61.89139_f32, 96.27_f32,
        152.66_f32,    86.333_f32,   26.71_f32,
    );
    // let expected = Matrix3x3::new(
    //     3579.6579_f32,  15933.496_f32,   1856.4281_f32,
    //     43487.7660_f32, 184776.9752_f32, 22802.0289_f32,
    //     16410.8178_f32, 67409.1000_f32,  7892.1646_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix3x3::identity();
    let identity_times_a_matrix = Matrix3x3::identity() * a_matrix;
    let b_matrix_times_identity = b_matrix * Matrix3x3::identity();
    let identity_times_b_matrix = Matrix3x3::identity() * b_matrix;

    assert_eq!(a_matrix_times_identity, identity_times_a_matrix);
    assert_eq!(b_matrix_times_identity, identity_times_b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_transpose_equals_matrix1() {
    let a_matrix = Matrix3x3::new(
        80_f32,     426.1_f32,   43.393_f32,
        23.43_f32,  23.5724_f32, 1.27_f32,
        81.439_f32, 12.19_f32,   43.36_f32,
    );
    let b_matrix = Matrix3x3::new(
        36.84_f32,     7.04217_f32,  5.74_f32,
        427.46894_f32, 61.89139_f32, 96.27_f32,
        152.66_f32,    86.333_f32,   26.71_f32,
    );
    // let expected = Matrix3x3::new(
    //     3579.6579_f32,  15933.496_f32,   1856.4281_f32,
    //     43487.7660_f32, 184776.9752_f32, 22802.0289_f32,
    //     16410.8178_f32, 67409.1000_f32,  7892.1646_f32,
    // );
    let a_matrix_transpose_transpose = a_matrix.transpose().transpose();
    let b_matrix_transpose_transpose = b_matrix.transpose().transpose();

    assert_eq!(a_matrix_transpose_transpose, a_matrix);
    assert_eq!(b_matrix_transpose_transpose, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication1() {
    let a_matrix = Matrix3x3::new(
        80_f32,     426.1_f32,   43.393_f32,
        23.43_f32,  23.5724_f32, 1.27_f32,
        81.439_f32, 12.19_f32,   43.36_f32,
    );
    let b_matrix = Matrix3x3::new(
        36.84_f32,     7.04217_f32,  5.74_f32,
        427.46894_f32, 61.89139_f32, 96.27_f32,
        152.66_f32,    86.333_f32,   26.71_f32,
    );
    let expected = Matrix3x3::new(
        3579.6579_f32,  15933.496_f32,   1856.4281_f32,
        43487.7660_f32, 184776.9752_f32, 22802.0289_f32,
        16410.8178_f32, 67409.1000_f32,  7892.1646_f32,
    );
    let result = a_matrix * b_matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f32>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix2() {
    let a_matrix = Matrix3x3::new(
        68.32_f32, 0_f32,      0_f32,
        0_f32,     37.397_f32, 0_f32,
        0_f32,     0_f32,      43.393_f32,
    );
    let b_matrix = Matrix3x3::new(
        57.72_f32, 0_f32,         0_f32,
        0_f32,     9.5433127_f32, 0_f32,
        0_f32,     0_f32,         12.19_f32,
    );
    // let expected = Matrix3x3::new(
    //     3943.4304_f32, 0_f32,         0_f32,
    //     0_f32,         356.89127_f32, 0_f32,
    //     0_f32,         0_f32,         528.96067_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix3x3::identity();
    let b_matrix_times_identity = b_matrix * Matrix3x3::identity();

    assert_eq!(a_matrix_times_identity, a_matrix);
    assert_eq!(b_matrix_times_identity, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero2() {
    let a_matrix = Matrix3x3::new(
        68.32_f32, 0_f32,      0_f32,
        0_f32,     37.397_f32, 0_f32,
        0_f32,     0_f32,      43.393_f32,
    );
    let b_matrix = Matrix3x3::new(
        57.72_f32, 0_f32,         0_f32,
        0_f32,     9.5433127_f32, 0_f32,
        0_f32,     0_f32,         12.19_f32,
    );
    // let expected = Matrix3x3::new(
    //     3943.4304_f32, 0_f32,         0_f32,
    //     0_f32,         356.89127_f32, 0_f32,
    //     0_f32,         0_f32,         528.96067_f32,
    // );
    let a_matrix_times_zero_matrix = a_matrix * Matrix3x3::zero();
    let b_matrix_times_zero_matrix = b_matrix * Matrix3x3::zero();

    assert_eq!(a_matrix_times_zero_matrix, Matrix3x3::zero());
    assert_eq!(b_matrix_times_zero_matrix, Matrix3x3::zero());
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero2() {
    let a_matrix = Matrix3x3::new(
        68.32_f32, 0_f32,      0_f32,
        0_f32,     37.397_f32, 0_f32,
        0_f32,     0_f32,      43.393_f32,
    );
    let b_matrix = Matrix3x3::new(
        57.72_f32, 0_f32,         0_f32,
        0_f32,     9.5433127_f32, 0_f32,
        0_f32,     0_f32,         12.19_f32,
    );
    // let expected = Matrix3x3::new(
    //     3943.4304_f32, 0_f32,         0_f32,
    //     0_f32,         356.89127_f32, 0_f32,
    //     0_f32,         0_f32,         528.96067_f32,
    // );
    let zero_times_a_matrix = Matrix3x3::zero() * a_matrix;
    let zero_times_b_matrix = Matrix3x3::zero() * b_matrix;

    assert_eq!(zero_times_a_matrix, Matrix3x3::zero());
    assert_eq!(zero_times_b_matrix, Matrix3x3::zero());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_identity_times_matrix2() {
    let a_matrix = Matrix3x3::new(
        68.32_f32, 0_f32,      0_f32,
        0_f32,     37.397_f32, 0_f32,
        0_f32,     0_f32,      43.393_f32,
    );
    let b_matrix = Matrix3x3::new(
        57.72_f32, 0_f32,         0_f32,
        0_f32,     9.5433127_f32, 0_f32,
        0_f32,     0_f32,         12.19_f32,
    );
    // let expected = Matrix3x3::new(
    //     3943.4304_f32, 0_f32,         0_f32,
    //     0_f32,         356.89127_f32, 0_f32,
    //     0_f32,         0_f32,         528.96067_f32,
    // );
    let a_matrix_times_identity = a_matrix * Matrix3x3::identity();
    let identity_times_a_matrix = Matrix3x3::identity() * a_matrix;
    let b_matrix_times_identity = b_matrix * Matrix3x3::identity();
    let identity_times_b_matrix = Matrix3x3::identity() * b_matrix;

    assert_eq!(a_matrix_times_identity, identity_times_a_matrix);
    assert_eq!(b_matrix_times_identity, identity_times_b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_transpose_equals_matrix2() {
    let a_matrix = Matrix3x3::new(
        68.32_f32, 0_f32,      0_f32,
        0_f32,     37.397_f32, 0_f32,
        0_f32,     0_f32,      43.393_f32,
    );
    let b_matrix = Matrix3x3::new(
        57.72_f32, 0_f32,         0_f32,
        0_f32,     9.5433127_f32, 0_f32,
        0_f32,     0_f32,         12.19_f32,
    );
    // let expected = Matrix3x3::new(
    //     3943.4304_f32, 0_f32,         0_f32,
    //     0_f32,         356.89127_f32, 0_f32,
    //     0_f32,         0_f32,         528.96067_f32,
    // );
    let a_matrix_transpose_transpose = a_matrix.transpose().transpose();
    let b_matrix_transpose_transpose = b_matrix.transpose().transpose();

    assert_eq!(a_matrix_transpose_transpose, a_matrix);
    assert_eq!(b_matrix_transpose_transpose, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication2() {
    let a_matrix = Matrix3x3::new(
        68.32_f32, 0_f32,      0_f32,
        0_f32,     37.397_f32, 0_f32,
        0_f32,     0_f32,      43.393_f32,
    );
    let b_matrix = Matrix3x3::new(
        57.72_f32, 0_f32,         0_f32,
        0_f32,     9.5433127_f32, 0_f32,
        0_f32,     0_f32,         12.19_f32,
    );
    let expected = Matrix3x3::new(
        3943.4304_f32, 0_f32,         0_f32,
        0_f32,         356.89127_f32, 0_f32,
        0_f32,         0_f32,         528.96067_f32,
    );
    let result = a_matrix * b_matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f32>::EPSILON);
}

#[test]
fn test_identity_transpose_equals_identity() {
    let identity = Matrix3x3::<f32>::identity();
    let identity_transpose = identity.transpose();

    assert_eq!(identity, identity_transpose);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_cols() {
    let c0 = Vector3::new(1_i32, 2_i32, 3_i32);
    let c1 = Vector3::new(4_i32, 5_i32, 6_i32);
    let c2 = Vector3::new(7_i32, 8_i32, 9_i32);
    let columns = [c0, c1, c2];
    let expected = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );
    let result = Matrix3x3::from_columns(&columns);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_rows() {
    let r0 = Vector3::new(1_i32, 2_i32, 3_i32);
    let r1 = Vector3::new(4_i32, 5_i32, 6_i32);
    let r2 = Vector3::new(7_i32, 8_i32, 9_i32);
    let rows = [r0, r1, r2];
    let expected = Matrix3x3::new(
        1_i32, 4_i32, 7_i32,
        2_i32, 5_i32, 8_i32,
        3_i32, 6_i32, 9_i32
    );
    let result = Matrix3x3::from_rows(&rows);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
    #[test]
    fn test_constant_times_identity_is_constant_along_diagonal() {
        let c = 802.3435169_f64;
        let identity = Matrix3x3::identity();
        let expected = Matrix3x3::new(
            c,     0_f64, 0_f64,
            0_f64, c,     0_f64,
            0_f64, 0_f64, c,
        );

        assert_eq!(identity * c, expected);
    }

#[rustfmt::skip]
#[test]
fn test_identity_divide_constant_is_constant_inverse_along_diagonal() {
    let c = 802.3435169;
    let identity = Matrix3x3::identity();
    let expected = Matrix3x3::new(
        1_f64 / c, 0_f64,     0_f64,
        0_f64,     1_f64 / c, 0_f64,
        0_f64,     0_f64,     1_f64 / c,
    );

    assert_eq!(identity / c, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_plus_zero_equals_matrix() {
    let zero_matrix = Matrix3x3::zero();
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );

    assert_eq!(matrix + zero_matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_zero_plus_matrix_equals_matrix() {
    let zero_matrix = Matrix3x3::zero();
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );

    assert_eq!(zero_matrix + matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_zero_determinant() {
    let matrix = Matrix3x3::new(
        1_f32, 2_f32, 3_f32,
        4_f32, 5_f32, 6_f32,
        4_f32, 5_f32, 6_f32,
    );

    assert_eq!(matrix.determinant(), 0_f32);
}

#[rustfmt::skip]
#[test]
fn test_lower_triangular_matrix_determinant() {
    let matrix = Matrix3x3::new(
        1_f64,  0_f64,  0_f64,
        5_f64,  2_f64,  0_f64,
        5_f64,  5_f64,  3_f64,
    );

    assert_eq!(matrix.determinant(), 1_f64 * 2_f64 * 3_f64);
}

#[rustfmt::skip]
#[test]
fn test_upper_triangular_matrix_determinant() {
    let matrix = Matrix3x3::new(
        1_f64,  5_f64,  5_f64,
        0_f64,  2_f64,  5_f64,
        0_f64,  0_f64,  3_f64,
    );

    assert_eq!(matrix.determinant(), 1_f64 * 2_f64 * 3_f64);
}

#[rustfmt::skip]
#[test]
fn test_matrix_inverse() {
    let matrix = Matrix3x3::new(
         5_f64, 1_f64, 1_f64,
         1_f64, 5_f64, 1_f64,
         1_f64, 1_f64, 5_f64,
    );
    let expected = (1_f64 / 28_f64) * Matrix3x3::new(
         6_f64, -1_f64, -1_f64,
        -1_f64,  6_f64, -1_f64,
        -1_f64, -1_f64,  6_f64,
    );
    let result = matrix.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_identity_is_invertible() {
    assert!(Matrix3x3::<f64>::identity().is_invertible());
}

#[test]
fn test_identity_inverse_is_identity() {
    let result: Matrix3x3<f64> = Matrix3x3::identity().try_inverse().unwrap();
    let expected: Matrix3x3<f64> = Matrix3x3::identity();

    assert_eq!(result, expected);
}

#[test]
fn test_inverse_diagonal_matrix() {
    let matrix = 4_f64 * Matrix3x3::identity();
    let expected = (1_f64 / 4_f64) * Matrix3x3::identity();
    let result = matrix.try_inverse().unwrap();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_nonzero_determinant_is_invertible() {
    let matrix = Matrix3x3::new(
        1_f32, 2_f32, 3_f32,
        0_f32, 4_f32, 5_f32,
        0_f32, 0_f32, 6_f32,
    );

    assert!(matrix.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_zero_determinant_is_not_invertible() {
    let matrix = Matrix3x3::new(
        1_f32, 2_f32, 3_f32,
        4_f32, 5_f32, 6_f32,
        4_f32, 5_f32, 6_f32,
    );

    assert!(!matrix.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_noninvertible_matrix_returns_none() {
    let matrix = Matrix3x3::new(
        1_f32, 2_f32, 3_f32,
        4_f32, 5_f32, 6_f32,
        4_f32, 5_f32, 6_f32,
    );

    assert!(matrix.try_inverse().is_none());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_inverse_is_identity() {
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );
    let matrix_inverse = matrix.try_inverse().unwrap();
    let identity = Matrix3x3::identity();

    assert_relative_eq!(matrix * matrix_inverse, identity, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_constant_times_matrix_inverse_equals_constant_inverse_times_matrix_inverse() {
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );
    let constant = 4_f64;
    let constant_times_matrix_inverse = (constant * matrix).try_inverse().unwrap();
    let constant_inverse_times_matrix_inverse = (1_f64 / constant) * matrix.try_inverse().unwrap();

    assert_eq!(constant_times_matrix_inverse, constant_inverse_times_matrix_inverse);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_inverse_equals_matrix_inverse_transpose() {
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );
    let matrix_transpose_inverse = matrix.transpose().try_inverse().unwrap();
    let matrix_inverse_transpose = matrix.try_inverse().unwrap().transpose();

    assert_eq!(matrix_transpose_inverse, matrix_inverse_transpose);
}

#[rustfmt::skip]
#[test]
fn test_inverse_times_matrix_is_identity() {
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );
    let matrix_inverse = matrix.try_inverse().unwrap();
    let identity = Matrix3x3::identity();

    assert_relative_eq!(matrix_inverse * matrix, identity, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_inverse_inverse_equals_matrix() {
    let matrix = Matrix3x3::new(
        80_f64,     426.1_f64,   43.393_f64,
        23.43_f64,  23.5724_f64, 1.27_f64,
        81.439_f64, 12.19_f64,   43.36_f64,
    );
    let result = matrix.try_inverse().unwrap().try_inverse().unwrap();
    let expected = matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-8, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_elements_should_be_column_major_order() {
    let matrix = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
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
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_columns() {
    let mut result = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );
    result.swap_columns(0, 1);
    let expected = Matrix3x3::new(
        4_i32, 5_i32, 6_i32,
        1_i32, 2_i32, 3_i32,
        7_i32, 8_i32, 9_i32,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_rows() {
    let mut result = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );
    result.swap_rows(0, 1);
    let expected = Matrix3x3::new(
        2_i32, 1_i32, 3_i32,
        5_i32, 4_i32, 6_i32,
        8_i32, 7_i32, 9_i32,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_elements() {
    let mut result = Matrix3x3::new(
        1_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 8_i32, 9_i32,
    );
    result.swap((0, 0), (2, 1));
    let expected = Matrix3x3::new(
        8_i32, 2_i32, 3_i32,
        4_i32, 5_i32, 6_i32,
        7_i32, 1_i32, 9_i32,
    );

    assert_eq!(result, expected);
}

#[test]
fn test_from_scale() {
    let matrix = Matrix3x3::from_scale(3_i32);
    let unit_x = Vector3::unit_x();
    let unit_y = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let expected = unit_x * 3 + unit_y * 3_i32 + unit_z * 3_i32;
    let result = matrix * Vector3::new(1_i32, 1_i32, 1_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_from_nonuniform_scale() {
    let matrix = Matrix3x3::from_nonuniform_scale(&Vector3::new(3_i32, 5_i32, 7_i32));
    let unit_x = Vector3::unit_x();
    let unit_y = Vector3::unit_y();
    let unit_z = Vector3::unit_z();
    let expected = unit_x * 3_i32 + unit_y * 5_i32 + unit_z * 7_i32;
    let result = matrix * Vector3::new(1_i32, 1_i32, 1_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_scale_does_not_change_homogeneous_coordinate() {
    let matrix = Matrix3x3::from_affine_scale(5_i32);
    let unit_z = Vector3::unit_z();
    let expected = unit_z;
    let result = matrix * unit_z;

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_nonuniform_scale() {
    let matrix = Matrix3x3::from_affine_nonuniform_scale(&Vector2::new(7_i32, 11_i32));
    let expected = Vector3::new(7_i32, 11_i32, 1_i32);
    let result = matrix * Vector3::new(1_i32, 1_i32, 1_i32);

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_nonuniform_scale_does_not_change_homogeneous_coordinate() {
    let matrix = Matrix3x3::from_affine_nonuniform_scale(&Vector2::new(7_i32, 11_i32));
    let unit_z = Vector3::unit_z();
    let expected = unit_z;
    let result = matrix * unit_z;

    assert_eq!(result, expected);
}

/// An affine translation should only displace points and not vectors. We
/// distinguish points by using a `1` in the last coordinate, and vectors
/// by using a `0` in the last coordinate.
#[test]
fn test_from_affine_translation_point() {
    let distance = Vector2::new(3_i32, 7_i32);
    let matrix = Matrix3x3::from_affine_translation(&distance);
    let point = Vector3::new(0_i32, 0_i32, 1_i32);
    let expected = Vector3::new(3_i32, 7_i32, 1_i32);
    let result = matrix * point;

    assert_eq!(result, expected);
}

/// An affine translation should only displace points and not vectors. We
/// distinguish points by using a `1` in the last coordinate, and vectors
/// by using a `0` in the last coordinate.
#[test]
fn test_from_affine_translation_vector() {
    let distance = Vector2::new(3_i32, 7_i32);
    let matrix = Matrix3x3::from_affine_translation(&distance);
    let vector = Vector3::zero();
    let expected = vector;
    let result = matrix * vector;

    assert_eq!(result, expected);
}
