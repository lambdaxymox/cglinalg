use approx_cmp::assert_relative_eq;
use cglinalg_core::Vector3;
use cglinalg_transform::Scale3;

#[test]
fn test_scale_multiplication_nonuniform() {
    let scale_vector1 = Vector3::new(1_f64, 2_f64, 10_f64);
    let scale_vector2 = Vector3::new(3_f64, 4_f64, 32_f64);
    let expected_scale_vector = Vector3::new(3_f64, 8_f64, 320_f64);
    let scale1 = Scale3::from_nonuniform_scale(&scale_vector1);
    let scale2 = Scale3::from_nonuniform_scale(&scale_vector2);
    let expected = Scale3::from_nonuniform_scale(&expected_scale_vector);
    let result = scale1 * scale2;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}
