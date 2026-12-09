use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Matrix4x4,
    Vector3,
    Vector4,
};

#[rustfmt::skip]
#[test]
fn test_matrix_components1() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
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
    assert_eq!(matrix[3][0], 13_i32);
    assert_eq!(matrix[3][1], 14_i32);
    assert_eq!(matrix[3][2], 15_i32);
    assert_eq!(matrix[3][3], 16_i32);
}

#[rustfmt::skip]
#[test]
fn test_matrix_components2() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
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
    assert_eq!(matrix.c3r0, matrix[3][0]);
    assert_eq!(matrix.c3r1, matrix[3][1]);
    assert_eq!(matrix.c3r2, matrix[3][2]);
    assert_eq!(matrix.c3r3, matrix[3][3]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds1() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(matrix[4][0], matrix[4][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds2() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(matrix[0][4], matrix[0][4]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds3() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(matrix[4][4], matrix[4][4]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds4() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(matrix[0][usize::MAX], matrix[0][usize::MAX]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds5() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(matrix[usize::MAX][0], matrix[usize::MAX][0]);
}

#[rustfmt::skip]
#[test]
#[should_panic]
fn test_matrix_components_out_of_bounds6() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(matrix[usize::MAX][usize::MAX], matrix[usize::MAX][usize::MAX]);
}

#[test]
fn test_identity_matrix_times_identity_matrix_equals_identity_matrix() {
    let identity_matrix: Matrix4x4<f32> = Matrix4x4::identity();

    assert_eq!(identity_matrix * identity_matrix, identity_matrix);
}

#[test]
fn test_zero_matrix_times_zero_matrix_equals_zero_matrix() {
    let zero_matrix: Matrix4x4<f32> = Matrix4x4::zero();

    assert_eq!(zero_matrix * zero_matrix, zero_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix1() {
    let a_matrix = Matrix4x4::new(
        80_f64,    23.43_f64,  43.56_f64, 6.74_f64,
        426.1_f64, 23.57_f64,  27.61_f64, 13.90_f64,
        4.22_f64,  258.08_f64, 31.70_f64, 42.17_f64,
        70_f64,    49_f64,     95_f64,    89.91_f64,
    );
    let b_matrix = Matrix4x4::new(
        36.84_f64, 427.46_f64, 882.19_f64, 89.50_f64,
        7.04_f64,  61.89_f64,  56.31_f64,  89_f64,
        72_f64,    936.5_f64,  413.80_f64, 50.31_f64,
        37.69_f64, 311.8_f64,  60.81_f64,  73.83_f64,
    );
    // let expected = Matrix4x4::new(
    //     195075.7478_f64, 242999.4886_f64, 49874.8440_f64, 51438.8929_f64,
    //     33402.1572_f64,  20517.1793_f64,  12255.4723_f64, 11284.3033_f64,
    //     410070.5860_f64, 133018.9590_f64, 46889.9950_f64, 35475.9481_f64,
    //     141297.8982_f64, 27543.7175_f64,  19192.1014_f64, 13790.4636_f64,
    // );
    let a_matrix_times_identity = a_matrix * Matrix4x4::identity();
    let b_matrix_times_identity = b_matrix * Matrix4x4::identity();

    assert_eq!(a_matrix_times_identity, a_matrix);
    assert_eq!(b_matrix_times_identity, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero1() {
    let a_matrix = Matrix4x4::new(
        80_f64,    23.43_f64,  43.56_f64, 6.74_f64,
        426.1_f64, 23.57_f64,  27.61_f64, 13.90_f64,
        4.22_f64,  258.08_f64, 31.70_f64, 42.17_f64,
        70_f64,    49_f64,     95_f64,    89.91_f64,
    );
    let b_matrix = Matrix4x4::new(
        36.84_f64, 427.46_f64, 882.19_f64, 89.50_f64,
        7.04_f64,  61.89_f64,  56.31_f64,  89_f64,
        72_f64,    936.5_f64,  413.80_f64, 50.31_f64,
        37.69_f64, 311.8_f64,  60.81_f64,  73.83_f64,
    );
    // let expected = Matrix4x4::new(
    //     195075.7478_f64, 242999.4886_f64, 49874.8440_f64, 51438.8929_f64,
    //     33402.1572_f64,  20517.1793_f64,  12255.4723_f64, 11284.3033_f64,
    //     410070.5860_f64, 133018.9590_f64, 46889.9950_f64, 35475.9481_f64,
    //     141297.8982_f64, 27543.7175_f64,  19192.1014_f64, 13790.4636_f64,
    // );
    let a_matrix_times_zero_matrix = a_matrix * Matrix4x4::zero();
    let b_matrix_times_zero_matrix = b_matrix * Matrix4x4::zero();

    assert_eq!(a_matrix_times_zero_matrix, Matrix4x4::zero());
    assert_eq!(b_matrix_times_zero_matrix, Matrix4x4::zero());
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero1() {
    let a_matrix = Matrix4x4::new(
        80_f64,    23.43_f64,  43.56_f64, 6.74_f64,
        426.1_f64, 23.57_f64,  27.61_f64, 13.90_f64,
        4.22_f64,  258.08_f64, 31.70_f64, 42.17_f64,
        70_f64,    49_f64,     95_f64,    89.91_f64,
    );
    let b_matrix = Matrix4x4::new(
        36.84_f64, 427.46_f64, 882.19_f64, 89.50_f64,
        7.04_f64,  61.89_f64,  56.31_f64,  89_f64,
        72_f64,    936.5_f64,  413.80_f64, 50.31_f64,
        37.69_f64, 311.8_f64,  60.81_f64,  73.83_f64,
    );
    // let expected = Matrix4x4::new(
    //     195075.7478_f64, 242999.4886_f64, 49874.8440_f64, 51438.8929_f64,
    //     33402.1572_f64,  20517.1793_f64,  12255.4723_f64, 11284.3033_f64,
    //     410070.5860_f64, 133018.9590_f64, 46889.9950_f64, 35475.9481_f64,
    //     141297.8982_f64, 27543.7175_f64,  19192.1014_f64, 13790.4636_f64,
    // );
    let zero_times_a_matrix = Matrix4x4::zero() * a_matrix;
    let zero_times_b_matrix = Matrix4x4::zero() * b_matrix;

    assert_eq!(zero_times_a_matrix, Matrix4x4::zero());
    assert_eq!(zero_times_b_matrix, Matrix4x4::zero());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_identity_times_matrix1() {
    let a_matrix = Matrix4x4::new(
        80_f64,    23.43_f64,  43.56_f64, 6.74_f64,
        426.1_f64, 23.57_f64,  27.61_f64, 13.90_f64,
        4.22_f64,  258.08_f64, 31.70_f64, 42.17_f64,
        70_f64,    49_f64,     95_f64,    89.91_f64
    );
    let b_matrix = Matrix4x4::new(
        36.84_f64, 427.46_f64, 882.19_f64, 89.50_f64,
        7.04_f64,  61.89_f64,  56.31_f64,  89_f64,
        72_f64,    936.5_f64,  413.80_f64, 50.31_f64,
        37.69_f64, 311.8_f64,  60.81_f64,  73.83_f64,
    );
    // let expected = Matrix4x4::new(
    //     195075.7478_f64, 242999.4886_f64, 49874.8440_f64, 51438.8929_f64,
    //     33402.1572_f64,  20517.1793_f64,  12255.4723_f64, 11284.3033_f64,
    //     410070.5860_f64, 133018.9590_f64, 46889.9950_f64, 35475.9481_f64,
    //     141297.8982_f64, 27543.7175_f64,  19192.1014_f64, 13790.4636_f64,
    // );
    let a_matrix_times_identity = a_matrix * Matrix4x4::identity();
    let identity_times_a_matrix = Matrix4x4::identity() * a_matrix;
    let b_matrix_times_identity = b_matrix * Matrix4x4::identity();
    let identity_times_b_matrix = Matrix4x4::identity() * b_matrix;

    assert_eq!(a_matrix_times_identity, identity_times_a_matrix);
    assert_eq!(b_matrix_times_identity, identity_times_b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_transpose_equals_matrix1() {
    let a_matrix = Matrix4x4::new(
        80_f64,    23.43_f64,  43.56_f64, 6.74_f64,
        426.1_f64, 23.57_f64,  27.61_f64, 13.90_f64,
        4.22_f64,  258.08_f64, 31.70_f64, 42.17_f64,
        70_f64,    49_f64,     95_f64,    89.91_f64,
    );
    let b_matrix = Matrix4x4::new(
        36.84_f64, 427.46_f64, 882.19_f64, 89.50_f64,
        7.04_f64,  61.89_f64,  56.31_f64,  89_f64,
        72_f64,    936.5_f64,  413.80_f64, 50.31_f64,
        37.69_f64, 311.8_f64,  60.81_f64,  73.83_f64,
    );
    // let expected = Matrix4x4::new(
    //     195075.7478_f64, 242999.4886_f64, 49874.8440_f64, 51438.8929_f64,
    //     33402.1572_f64,  20517.1793_f64,  12255.4723_f64, 11284.3033_f64,
    //     410070.5860_f64, 133018.9590_f64, 46889.9950_f64, 35475.9481_f64,
    //     141297.8982_f64, 27543.7175_f64,  19192.1014_f64, 13790.4636_f64,
    // );
    let a_matrix_transpose_transpose = a_matrix.transpose().transpose();
    let b_matrix_transpose_transpose = b_matrix.transpose().transpose();

    assert_eq!(a_matrix_transpose_transpose, a_matrix);
    assert_eq!(b_matrix_transpose_transpose, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication1() {
    let a_matrix = Matrix4x4::new(
        80_f64,    23.43_f64,  43.56_f64, 6.74_f64,
        426.1_f64, 23.57_f64,  27.61_f64, 13.90_f64,
        4.22_f64,  258.08_f64, 31.70_f64, 42.17_f64,
        70_f64,    49_f64,     95_f64,    89.91_f64,
    );
    let b_matrix = Matrix4x4::new(
        36.84_f64, 427.46_f64, 882.19_f64, 89.50_f64,
        7.04_f64,  61.89_f64,  56.31_f64,  89_f64,
        72_f64,    936.5_f64,  413.80_f64, 50.31_f64,
        37.69_f64, 311.8_f64,  60.81_f64,  73.83_f64,
    );
    let expected = Matrix4x4::new(
        195075.7478_f64, 242999.4886_f64, 49874.8440_f64, 51438.8929_f64,
        33402.1572_f64,  20517.1793_f64,  12255.4723_f64, 11284.3033_f64,
        410070.5860_f64, 133018.9590_f64, 46889.9950_f64, 35475.9481_f64,
        141297.8982_f64, 27543.7175_f64,  19192.1014_f64, 13790.4636_f64,
    );
    let result = a_matrix * b_matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_matrix2() {
    let a_matrix = Matrix4x4::new(
        68.32_f64, 0_f64,      0_f64,     0_f64,
        0_f64,     37.397_f64, 0_f64,     0_f64,
        0_f64,     0_f64,      9.483_f64, 0_f64,
        0_f64,     0_f64,      0_f64,     887.710_f64,
    );
    let b_matrix = Matrix4x4::new(
        57.72_f64, 0_f64,      0_f64,       0_f64,
        0_f64,     9.5433_f64, 0_f64,       0_f64,
        0_f64,     0_f64,      86.7312_f64, 0_f64,
        0_f64,     0_f64,      0_f64,       269.1134_f64,
    );
    // let expected = Matrix4x4::new(
    //     3943.4304_f64, 0_f64,           0_f64,           0_f64,
    //     0_f64,         356.8907901_f64, 0_f64,           0_f64,
    //     0_f64,         0_f64,           822.4719696_f64, 0_f64,
    //     0_f64,         0_f64,           0_f64,           238894.656314_f64,
    // );
    let a_matrix_times_identity = a_matrix * Matrix4x4::identity();
    let b_matrix_times_identity = b_matrix * Matrix4x4::identity();

    assert_eq!(a_matrix_times_identity, a_matrix);
    assert_eq!(b_matrix_times_identity, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_zero_equals_zero2() {
    let a_matrix = Matrix4x4::new(
        68.32_f64, 0_f64,      0_f64,     0_f64,
        0_f64,     37.397_f64, 0_f64,     0_f64,
        0_f64,     0_f64,      9.483_f64, 0_f64,
        0_f64,     0_f64,      0_f64,     887.710_f64,
    );
    let b_matrix = Matrix4x4::new(
        57.72_f64, 0_f64,      0_f64,       0_f64,
        0_f64,     9.5433_f64, 0_f64,       0_f64,
        0_f64,     0_f64,      86.7312_f64, 0_f64,
        0_f64,     0_f64,      0_f64,       269.1134_f64,
    );
    // let expected = Matrix4x4::new(
    //     3943.4304_f64, 0_f64,           0_f64,           0_f64,
    //     0_f64,         356.8907901_f64, 0_f64,           0_f64,
    //     0_f64,         0_f64,           822.4719696_f64, 0_f64,
    //     0_f64,         0_f64,           0_f64,           238894.656314_f64,
    // );
    let a_matrix_times_zero_matrix = a_matrix * Matrix4x4::zero();
    let b_matrix_times_zero_matrix = b_matrix * Matrix4x4::zero();

    assert_eq!(a_matrix_times_zero_matrix, Matrix4x4::zero());
    assert_eq!(b_matrix_times_zero_matrix, Matrix4x4::zero());
}

#[rustfmt::skip]
#[test]
fn test_zero_times_matrix_equals_zero2() {
    let a_matrix = Matrix4x4::new(
        68.32_f64, 0_f64,      0_f64,     0_f64,
        0_f64,     37.397_f64, 0_f64,     0_f64,
        0_f64,     0_f64,      9.483_f64, 0_f64,
        0_f64,     0_f64,      0_f64,     887.710_f64,
    );
    let b_matrix = Matrix4x4::new(
        57.72_f64, 0_f64,      0_f64,       0_f64,
        0_f64,     9.5433_f64, 0_f64,       0_f64,
        0_f64,     0_f64,      86.7312_f64, 0_f64,
        0_f64,     0_f64,      0_f64,       269.1134_f64,
    );
    // let expected = Matrix4x4::new(
    //     3943.4304_f64, 0_f64,           0_f64,           0_f64,
    //     0_f64,         356.8907901_f64, 0_f64,           0_f64,
    //     0_f64,         0_f64,           822.4719696_f64, 0_f64,
    //     0_f64,         0_f64,           0_f64,           238894.656314_f64,
    // );
    let zero_times_a_matrix = Matrix4x4::zero() * a_matrix;
    let zero_times_b_matrix = Matrix4x4::zero() * b_matrix;

    assert_eq!(zero_times_a_matrix, Matrix4x4::zero());
    assert_eq!(zero_times_b_matrix, Matrix4x4::zero());
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_identity_equals_identity_times_matrix2() {
    let a_matrix = Matrix4x4::new(
        68.32_f64, 0_f64,      0_f64,     0_f64,
        0_f64,     37.397_f64, 0_f64,     0_f64,
        0_f64,     0_f64,      9.483_f64, 0_f64,
        0_f64,     0_f64,      0_f64,     887.710_f64,
    );
    let b_matrix = Matrix4x4::new(
        57.72_f64, 0_f64,      0_f64,       0_f64,
        0_f64,     9.5433_f64, 0_f64,       0_f64,
        0_f64,     0_f64,      86.7312_f64, 0_f64,
        0_f64,     0_f64,      0_f64,       269.1134_f64,
    );
    // let expected = Matrix4x4::new(
    //     3943.4304_f64, 0_f64,           0_f64,           0_f64,
    //     0_f64,         356.8907901_f64, 0_f64,           0_f64,
    //     0_f64,         0_f64,           822.4719696_f64, 0_f64,
    //     0_f64,         0_f64,           0_f64,           238894.656314_f64,
    // );
    let a_matrix_times_identity = a_matrix * Matrix4x4::identity();
    let identity_times_a_matrix = Matrix4x4::identity() * a_matrix;
    let b_matrix_times_identity = b_matrix * Matrix4x4::identity();
    let identity_times_b_matrix = Matrix4x4::identity() * b_matrix;

    assert_eq!(a_matrix_times_identity, identity_times_a_matrix);
    assert_eq!(b_matrix_times_identity, identity_times_b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_transpose_equals_matrix2() {
    let a_matrix = Matrix4x4::new(
        68.32_f64, 0_f64,      0_f64,     0_f64,
        0_f64,     37.397_f64, 0_f64,     0_f64,
        0_f64,     0_f64,      9.483_f64, 0_f64,
        0_f64,     0_f64,      0_f64,     887.710_f64
    );
    let b_matrix = Matrix4x4::new(
        57.72_f64, 0_f64,      0_f64,       0_f64,
        0_f64,     9.5433_f64, 0_f64,       0_f64,
        0_f64,     0_f64,      86.7312_f64, 0_f64,
        0_f64,     0_f64,      0_f64,       269.1134_f64
    );
    // let expected = Matrix4x4::new(
    //     3943.4304_f64, 0_f64,           0_f64,           0_f64,
    //     0_f64,         356.8907901_f64, 0_f64,           0_f64,
    //     0_f64,         0_f64,           822.4719696_f64, 0_f64,
    //     0_f64,         0_f64,           0_f64,           238894.656314_f64,
    // );
    let a_matrix_transpose_transpose = a_matrix.transpose().transpose();
    let b_matrix_transpose_transpose = b_matrix.transpose().transpose();

    assert_eq!(a_matrix_transpose_transpose, a_matrix);
    assert_eq!(b_matrix_transpose_transpose, b_matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_multiplication2() {
    let a_matrix = Matrix4x4::new(
        68.32_f64, 0_f64,      0_f64,     0_f64,
        0_f64,     37.397_f64, 0_f64,     0_f64,
        0_f64,     0_f64,      9.483_f64, 0_f64,
        0_f64,     0_f64,      0_f64,     887.710_f64
    );
    let b_matrix = Matrix4x4::new(
        57.72_f64, 0_f64,      0_f64,       0_f64,
        0_f64,     9.5433_f64, 0_f64,       0_f64,
        0_f64,     0_f64,      86.7312_f64, 0_f64,
        0_f64,     0_f64,      0_f64,       269.1134_f64
    );
    let expected = Matrix4x4::new(
        3943.4304_f64, 0_f64,           0_f64,           0_f64,
        0_f64,         356.8907901_f64, 0_f64,           0_f64,
        0_f64,         0_f64,           822.4719696_f64, 0_f64,
        0_f64,         0_f64,           0_f64,           238894.656314_f64,
    );
    let result = a_matrix * b_matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_identity_transpose_equals_identity() {
    let identity = Matrix4x4::<f32>::identity();
    let identity_transpose = identity.transpose();

    assert_eq!(identity, identity_transpose);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_cols() {
    let c0 = Vector4::new(1_i32,  2_i32,  3_i32,  4_i32);
    let c1 = Vector4::new(5_i32,  6_i32,  7_i32,  8_i32);
    let c2 = Vector4::new(9_i32,  10_i32, 11_i32, 12_i32);
    let c3 = Vector4::new(13_i32, 14_i32, 15_i32, 16_i32);
    let columns = [c0, c1, c2, c3];
    let expected = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );
    let result = Matrix4x4::from_columns(&columns);

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_construction_from_rows() {
    let r0 = Vector4::new(1_i32,  2_i32,  3_i32,  4_i32);
    let r1 = Vector4::new(5_i32,  6_i32,  7_i32,  8_i32);
    let r2 = Vector4::new(9_i32,  10_i32, 11_i32, 12_i32);
    let r3 = Vector4::new(13_i32, 14_i32, 15_i32, 16_i32);
    let rows = [r0, r1, r2, r3];
    let expected = Matrix4x4::new(
        1_i32, 5_i32, 9_i32,  13_i32,
        2_i32, 6_i32, 10_i32, 14_i32,
        3_i32, 7_i32, 11_i32, 15_i32,
        4_i32, 8_i32, 12_i32, 16_i32,
    );
    let result = Matrix4x4::from_rows(&rows);

    assert_eq!(result, expected);
}

#[test]
fn test_identity_matrix4x4_translates_vector_along_vector() {
    let vector = Vector3::from((2_f64, 2_f64, 2_f64));
    let trans_matrix = Matrix4x4::from_affine_translation(&vector);
    let zero_vector4 = Vector4::from((0_f64, 0_f64, 0_f64, 1_f64));
    let zero_vector3 = Vector3::from((0_f64, 0_f64, 0_f64));

    let result = trans_matrix * zero_vector4;
    assert_eq!(result, (zero_vector3 + vector).extend(1_f64));
}

#[rustfmt::skip]
#[test]
fn test_constant_times_identity_is_constant_along_diagonal() {
    let c = 802.3435169_f64;
    let identity = Matrix4x4::identity();
    let expected = Matrix4x4::new(
        c,     0_f64, 0_f64, 0_f64,
        0_f64, c,     0_f64, 0_f64,
        0_f64, 0_f64, c,     0_f64,
        0_f64, 0_f64, 0_f64, c,
    );

    assert_eq!(identity * c, expected);
}

#[rustfmt::skip]
#[test]
fn test_identity_divide_constant_is_constant_inverse_along_diagonal() {
    let c = 802.3435169_f64;
    let identity = Matrix4x4::identity();
    let expected = Matrix4x4::new(
        1_f64 / c, 0_f64,     0_f64,     0_f64,
        0_f64,     1_f64 / c, 0_f64,     0_f64,
        0_f64,     0_f64,     1_f64 / c, 0_f64,
        0_f64,     0_f64,     0_f64,     1_f64 / c,
    );

    assert_eq!(identity / c, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_plus_zero_equals_matrix() {
    let zero_matrix = Matrix4x4::zero();
    let matrix = Matrix4x4::new(
        36.84_f64,   427.46894_f64, 8827.1983_f64, 89.5049494_f64,
        7.04217_f64, 61.891390_f64, 56.31_f64,     89_f64,
        72_f64,      936.5_f64,     413.80_f64,    50.311160_f64,
        37.6985_f64, 311.8_f64,     60.81_f64,     73.8393_f64,
    );

    assert_eq!(matrix + zero_matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_zero_plus_matrix_equals_matrix() {
    let zero_matrix = Matrix4x4::zero();
    let matrix = Matrix4x4::new(
        36.84_f64,   427.46894_f64, 8827.1983_f64, 89.5049494_f64,
        7.04217_f64, 61.891390_f64, 56.31_f64,     89_f64,
        72_f64,      936.5_f64,     413.80_f64,    50.311160_f64,
        37.6985_f64, 311.8_f64,     60.81_f64,     73.8393_f64,
    );

    assert_eq!(zero_matrix + matrix, matrix);
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_zero_determinant() {
    // This matrix should have a zero determinant since it has two repeating columns.
    let matrix = Matrix4x4::new(
        1_f64,  2_f64,  3_f64,  4_f64,
        5_f64,  6_f64,  7_f64,  8_f64,
        5_f64,  6_f64,  7_f64,  8_f64,
        9_f64,  10_f64, 11_f64, 12_f64,
    );

    assert_eq!(matrix.determinant(), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_lower_triangular_matrix_determinant() {
    let matrix = Matrix4x4::new(
        1_f64,  0_f64,  0_f64,  0_f64,
        5_f64,  2_f64,  0_f64,  0_f64,
        5_f64,  5_f64,  3_f64,  0_f64,
        5_f64,  5_f64,  5_f64,  4_f64,
    );

    assert_eq!(matrix.determinant(), 1_f64 * 2_f64 * 3_f64 * 4_f64);
}

#[rustfmt::skip]
#[test]
fn test_upper_triangular_matrix_determinant() {
    let matrix = Matrix4x4::new(
        1_f64,  5_f64,  5_f64,  5_f64,
        0_f64,  2_f64,  5_f64,  5_f64,
        0_f64,  0_f64,  3_f64,  5_f64,
        0_f64,  0_f64,  0_f64,  4_f64,
    );

    assert_eq!(matrix.determinant(), 1_f64 * 2_f64 * 3_f64 * 4_f64);
}

#[rustfmt::skip]
#[test]
fn test_scalar_multiplication() {
    let result = (1_f64 / 32_f64) * Matrix4x4::new(
         7_f64, -1_f64, -1_f64, -1_f64,
        -1_f64,  7_f64, -1_f64, -1_f64,
        -1_f64, -1_f64,  7_f64, -1_f64,
        -1_f64, -1_f64, -1_f64,  7_f64,
    );
    let expected = Matrix4x4::new(
        (1_f64 / 32_f64) *  7_f64, (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) * -1_f64,
        (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) *  7_f64, (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) * -1_f64,
        (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) *  7_f64, (1_f64 / 32_f64) * -1_f64,
        (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) * -1_f64, (1_f64 / 32_f64) *  7_f64,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_inverse() {
    let matrix = Matrix4x4::new(
        5_f64, 1_f64, 1_f64, 1_f64,
        1_f64, 5_f64, 1_f64, 1_f64,
        1_f64, 1_f64, 5_f64, 1_f64,
        1_f64, 1_f64, 1_f64, 5_f64,
    );
    let expected = (1_f64 / 32_f64) * Matrix4x4::new(
         7_f64, -1_f64, -1_f64, -1_f64,
        -1_f64,  7_f64, -1_f64, -1_f64,
        -1_f64, -1_f64,  7_f64, -1_f64,
        -1_f64, -1_f64, -1_f64,  7_f64,
    );
    let result = matrix.try_inverse().unwrap();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_identity_is_invertible() {
    assert!(Matrix4x4::<f64>::identity().is_invertible());
}

#[test]
fn test_identity_inverse_is_identity() {
    let result: Matrix4x4<f64> = Matrix4x4::identity().try_inverse().unwrap();
    let expected: Matrix4x4<f64> = Matrix4x4::identity();

    assert_eq!(result, expected);
}

#[test]
fn test_inverse_diagonal_matrix() {
    let matrix = 4_f64 * Matrix4x4::identity();
    let expected = (1_f64 / 4_f64) * Matrix4x4::identity();
    let result = matrix.try_inverse().unwrap();

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_nonzero_determinant_is_invertible() {
    let matrix = Matrix4x4::new(
        1_f64,  2_f64,  3_f64,   4_f64,
        5_f64,  60_f64, 7_f64,   8_f64,
        9_f64,  10_f64, 11_f64,  12_f64,
        13_f64, 14_f64, 150_f64, 16_f64,
    );

    assert!(matrix.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_matrix_with_zero_determinant_is_not_invertible() {
    // This matrix should not be invertible since it has two identical columns.
    let matrix = Matrix4x4::new(
        1_f64,  2_f64,   3_f64,  4_f64,
        5_f64,  6_f64,   7_f64,  8_f64,
        5_f64,  6_f64,   7_f64,  8_f64,
        9_f64,  10_f64,  11_f64, 12_f64,
    );

    assert!(!matrix.is_invertible());
}

#[rustfmt::skip]
#[test]
fn test_noninvertible_matrix_returns_none() {
    let matrix = Matrix4x4::new(
        1_f64,  2_f64,  3_f64,  4_f64,
        5_f64,  6_f64,  7_f64,  8_f64,
        5_f64,  6_f64,  7_f64,  8_f64,
        9_f64,  10_f64, 11_f64, 12_f64,
    );

    assert!(matrix.try_inverse().is_none());
}

#[rustfmt::skip]
#[test]
fn test_matrix_inversion2() {
    let matrix = Matrix4x4::new(
        36.84_f64,  427.468_f64, 882.198_f64, 89.504_f64,
        7.042_f64,  61.891_f64,  56.31_f64,   89_f64,
        72_f64,     936.5_f64,   413.80_f64,  50.311_f64,
        37.698_f64, 311.8_f64,   60.81_f64,   73.839_f64,
    );
    let result = matrix.try_inverse().unwrap();
    let expected = Matrix4x4::new(
        0.01146093272878252_f64,  -0.06212100841992658_f64, -0.02771783718075694_f64,    0.07986947998777854_f64,
        -0.00148039611514755_f64,   0.004464130960444646_f64, 0.003417891441120325_f64,  -0.005915083057511776_f64,
        0.001453087396607042_f64, -0.0009538600348427_f64,  -0.0005129477357421059_f64, -0.0002621470728476185_f64,
        -0.0007967195911958656_f64, 0.01365031989418242_f64,  0.0001408581712825875_f64, -0.002040325515611523_f64,
    );

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_times_inverse_is_identity() {
    let matrix = Matrix4x4::new(
        36.84_f64,  427.468_f64, 882.198_f64, 89.504_f64,
        7.042_f64,  61.891_f64,  56.31_f64,   89_f64,
        72_f64,     936.5_f64,   413.80_f64,  50.311_f64,
        37.698_f64, 311.8_f64,   60.81_f64,   73.839_f64,
    );
    let matrix_inverse = matrix.try_inverse().unwrap();
    let identity = Matrix4x4::identity();

    assert_relative_eq!(matrix * matrix_inverse, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_constant_times_matrix_inverse_equals_constant_inverse_times_matrix_inverse() {
    let matrix = Matrix4x4::new(
        36.84_f64,  427.468_f64, 882.198_f64, 89.504_f64,
        7.042_f64,  61.891_f64,  56.31_f64,   89_f64,
        72_f64,     936.5_f64,   413.80_f64,  50.311_f64,
        37.698_f64, 311.8_f64,   60.81_f64,   73.839_f64,
    );
    let constant: f64 = 4_f64;
    let constant_times_matrix_inverse = (constant * matrix).try_inverse().unwrap();
    let constant_inverse_times_matrix_inverse = (1_f64 / constant) * matrix.try_inverse().unwrap();

    assert_eq!(constant_times_matrix_inverse, constant_inverse_times_matrix_inverse);
}

#[rustfmt::skip]
#[test]
fn test_matrix_transpose_inverse_equals_matrix_inverse_transpose() {
    let matrix = Matrix4x4::new(
        36.84_f64,  427.468_f64, 882.198_f64, 89.504_f64,
        7.042_f64,  61.891_f64,  56.31_f64,   89_f64,
        72_f64,     936.5_f64,   413.80_f64,  50.311_f64,
        37.698_f64, 311.8_f64,   60.81_f64,   73.839_f64,
    );
    let matrix_transpose_inverse = matrix.transpose().try_inverse().unwrap();
    let matrix_inverse_transpose = matrix.try_inverse().unwrap().transpose();

    assert_relative_eq!(matrix_transpose_inverse, matrix_inverse_transpose, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_inverse_times_matrix_is_identity() {
    let matrix = Matrix4x4::new(
        36.84_f64,  427.468_f64, 882.198_f64, 89.504_f64,
        7.042_f64,  61.891_f64,  56.31_f64,   89_f64,
        72_f64,     936.5_f64,   413.80_f64,  50.311_f64,
        37.698_f64, 311.8_f64,   60.81_f64,   73.839_f64,
    );
    let matrix_inverse = matrix.try_inverse().unwrap();
    let identity = Matrix4x4::identity();

    assert_relative_eq!(matrix_inverse * matrix, identity, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_inverse_inverse_equals_matrix() {
    let matrix = Matrix4x4::new(
        36.84_f64,  427.468_f64, 882.198_f64, 89.504_f64,
        7.042_f64,  61.891_f64,  56.31_f64,   89_f64,
        72_f64,     936.5_f64,   413.80_f64,  50.311_f64,
        37.698_f64, 311.8_f64,   60.81_f64,   73.839_f64,
    );
    let result = matrix.try_inverse().unwrap().try_inverse().unwrap();
    let expected = matrix;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_matrix_elements_should_be_column_major_order() {
    let matrix = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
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
    assert_eq!(matrix.c3r0, matrix[3][0]);
    assert_eq!(matrix.c3r1, matrix[3][1]);
    assert_eq!(matrix.c3r2, matrix[3][2]);
    assert_eq!(matrix.c3r3, matrix[3][3]);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_columns() {
    let mut result = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,   4_i32,
        5_i32,  6_i32,  7_i32,   8_i32,
        9_i32,  10_i32, 11_i32,  12_i32,
        13_i32, 14_i32, 15_i32,  16_i32,
    );
    result.swap_columns(3, 1);
    let expected = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_rows() {
    let mut result = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );
    result.swap_rows(3, 1);
    let expected = Matrix4x4::new(
        1_i32,  4_i32,  3_i32,  2_i32,
        5_i32,  8_i32,  7_i32,  6_i32,
        9_i32,  12_i32, 11_i32, 10_i32,
        13_i32, 16_i32, 15_i32, 14_i32,
    );

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_matrix_swap_elements() {
    let mut result = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  8_i32,
        9_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );
    result.swap((2, 0), (1, 3));
    let expected = Matrix4x4::new(
        1_i32,  2_i32,  3_i32,  4_i32,
        5_i32,  6_i32,  7_i32,  9_i32,
        8_i32,  10_i32, 11_i32, 12_i32,
        13_i32, 14_i32, 15_i32, 16_i32,
    );

    assert_eq!(result, expected);
}

#[test]
fn test_from_affine_scale() {
    let matrix = Matrix4x4::from_affine_scale(5_i32);
    let unit_w = Vector4::unit_w();
    let expected = Vector4::new(5_i32, 5_i32, 5_i32, 1_i32);
    let result = matrix * Vector4::new(1_i32, 1_i32, 1_i32, 1_i32);

    assert_eq!(result, expected);
    assert_eq!(matrix * unit_w, unit_w);
}

#[test]
fn test_from_affine_nonuniform_scale() {
    let matrix = Matrix4x4::from_affine_nonuniform_scale(&Vector3::new(5_i32, 7_i32, 11_i32));
    let unit_w = Vector4::unit_w();
    let expected = Vector4::new(5_i32, 7_i32, 11_i32, 1_i32);
    let result = matrix * Vector4::new(1_i32, 1_i32, 1_i32, 1_i32);

    assert_eq!(result, expected);
    assert_eq!(matrix * unit_w, unit_w);
}

/// An affine translation should only displace points and not vectors. We
/// distinguish points by using a `1` in the last coordinate, and vectors
/// by using a `0` in the last coordinate.
#[test]
fn test_from_affine_translation_point() {
    let distance = Vector3::new(3_i32, 7_i32, 11_i32);
    let matrix = Matrix4x4::from_affine_translation(&distance);
    let point = Vector4::new(0_i32, 0_i32, 0_i32, 1_i32);
    let expected = Vector4::new(3_i32, 7_i32, 11_i32, 1_i32);
    let result = matrix * point;

    assert_eq!(result, expected);
}

/// An affine translation should only displace points and not vectors. We
/// distinguish points by using a `1` in the last coordinate, and vectors
/// by using a `0` in the last coordinate.
#[test]
fn test_from_affine_translation_vector() {
    let distance = Vector3::new(3_i32, 7_i32, 11_i32);
    let matrix = Matrix4x4::from_affine_translation(&distance);
    let vector = Vector4::new(0_i32, 0_i32, 0_i32, 0_i32);
    let expected = vector;
    let result = matrix * vector;

    assert_eq!(result, expected);
}
