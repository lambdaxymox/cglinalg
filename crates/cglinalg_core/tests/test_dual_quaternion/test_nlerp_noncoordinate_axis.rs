use approx_cmp::{assert_relative_eq, assert_relative_ne, assert_ulps_eq};
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::Radians;

use core::f64;

fn cos_pi_over_8() -> f64 { f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64 }
fn sin_pi_over_8() -> f64 { f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64 }

fn qq0() -> DualQuaternion<f64> {
    let one_over_sqrt_2 = 1_f64 / f64::sqrt(2_f64);

    DualQuaternion::from_parts(
        Quaternion::from_parts(
            cos_pi_over_8(),
            Vector3::new(-one_over_sqrt_2 * sin_pi_over_8(), -one_over_sqrt_2 * sin_pi_over_8(), 0_f64),
        ),
        Quaternion::from_parts(
            0_f64,
            Vector3::new(0_f64, 0_f64, 0_f64),
        ),
    )
}

fn qq1() -> DualQuaternion<f64> {
    let one_over_sqrt_2 = 1_f64 / f64::sqrt(2_f64);
    let one_half = 1_f64 / 2_f64;

    DualQuaternion::from_parts(
        Quaternion::from_parts(
            cos_pi_over_8(),
            Vector3::new(one_over_sqrt_2 * sin_pi_over_8(), one_over_sqrt_2 * sin_pi_over_8(), 0_f64),
        ),
        Quaternion::from_parts(
            -one_over_sqrt_2 * sin_pi_over_8(),
            Vector3::new(one_half * cos_pi_over_8(), one_half * cos_pi_over_8(), 0_f64),
        ),
    )
}

fn expected_0_50() -> DualQuaternion<f64> {
    let qq_0_50_rs =  1_f64;
    let qq_0_50_rx =  0_f64;
    let qq_0_50_ry =  0_f64;
    let qq_0_50_rz =  0_f64;
    let qq_0_50_ds = -sin_pi_over_8() * sin_pi_over_8();
    let qq_0_50_dx =  1_f64 / 4_f64;
    let qq_0_50_dy =  1_f64 / 4_f64;
    let qq_0_50_dz =  0_f64;

    DualQuaternion::from_parts(
        Quaternion::new(qq_0_50_rs, qq_0_50_rx, qq_0_50_ry, qq_0_50_rz),
        Quaternion::new(qq_0_50_ds, qq_0_50_dx, qq_0_50_dy, qq_0_50_dz),
    )
}

fn expected_0_25() -> DualQuaternion<f64> {
    let a = 7_f64 + 2_f64 * f64::sqrt(2_f64);
    let b = 13_f64 - 8_f64 * f64::sqrt(2_f64);
    let c = 20_f64 + 6_f64 * f64::sqrt(2_f64);

    let qq_0_25_rs =  2_f64 * f64::sqrt(a / 41_f64);
    let qq_0_25_rx = -f64::sqrt(b / 82_f64);
    let qq_0_25_ry = -f64::sqrt(b / 82_f64);
    let qq_0_25_rz =  0_f64;
    let qq_0_25_ds = -sin_pi_over_8() / f64::sqrt(c);
    let qq_0_25_dx =  f64::sqrt(a / 41_f64) / 4_f64;
    let qq_0_25_dy =  f64::sqrt(a / 41_f64) / 4_f64;
    let qq_0_25_dz =  0_f64;

    DualQuaternion::from_parts(
        Quaternion::new(qq_0_25_rs, qq_0_25_rx, qq_0_25_ry, qq_0_25_rz),
        Quaternion::new(qq_0_25_ds, qq_0_25_dx, qq_0_25_dy, qq_0_25_dz),
    )
}

fn expected_0_75() -> DualQuaternion<f64> {
    let a = 7_f64 + 2_f64 * f64::sqrt(2_f64);
    let b = 13_f64 - 8_f64 * f64::sqrt(2_f64);
    let c = 20_f64 + 6_f64 * f64::sqrt(2_f64);

    let qq_0_75_rs =  2_f64 * f64::sqrt(a / 41_f64);
    let qq_0_75_rx =  f64::sqrt(b / 82_f64);
    let qq_0_75_ry =  f64::sqrt(b / 82_f64);
    let qq_0_75_rz =  0_f64;
    let qq_0_75_ds = -3_f64 * sin_pi_over_8() / f64::sqrt(c);
    let qq_0_75_dx =  3_f64 * f64::sqrt(a / 41_f64) / 4_f64;
    let qq_0_75_dy =  3_f64 * f64::sqrt(a / 41_f64) / 4_f64;
    let qq_0_75_dz =  0_f64;

    DualQuaternion::from_parts(
        Quaternion::new(qq_0_75_rs, qq_0_75_rx, qq_0_75_ry, qq_0_75_rz),
        Quaternion::new(qq_0_75_ds, qq_0_75_dx, qq_0_75_dy, qq_0_75_dz),
    )
}

#[track_caller]
fn check_apply(dual_quaternion: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
    let dual_point = DualQuaternion::from_parts(
        Quaternion::unit_s(),
        Quaternion::from_pure(vector),
    );
    let applied_dual_point = dual_quaternion * dual_point * dual_quaternion.conjugate_cross();
    let result = applied_dual_point.dual.vector();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_coefficients() {
    let eps = <f64>::EPSILON;

    assert_relative_eq!(f64::cos(f64::consts::PI / 8_f64), cos_pi_over_8(), abs_diff_all <= eps, relative_all <= eps);
    assert_relative_eq!(f64::sin(f64::consts::PI / 8_f64), sin_pi_over_8(), abs_diff_all <= eps, relative_all <= eps);

    assert_relative_eq!(cos_pi_over_8(), 0.9238795325112868_f64, abs_diff_all <= eps, relative_all <= eps);
    assert_relative_eq!(sin_pi_over_8(), 0.3826834323650898_f64, abs_diff_all <= eps, relative_all <= eps);
}

#[test]
fn test_nlerp_qq0() {
    let expected = qq0();
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(-f64::consts::FRAC_PI_4);
    let translation = Vector3::zero();
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_eq!(expected.real_norm(), 1_f64);
    assert_eq!(expected.real.dot(&expected.dual), 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_qq1() {
    let expected = qq1();
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(f64::consts::FRAC_PI_4);
    let translation = Vector3::new(1_f64, 1_f64, 0_f64);
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_eq!(expected.real_norm(), 1_f64);
    assert_eq!(expected.real.dot(&expected.dual), 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_expected_0_50() {
    let expected = expected_0_50();
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(0_f64);
    let translation = Vector3::new(1_f64, 1_f64, 0_f64) / 2_f64;
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_eq!(expected.real_norm(), 1_f64);
    assert!(expected.real.dot(&expected.dual) < 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_ne!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_expected_0_25() {
    let expected = expected_0_25();
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(0_f64);
    let translation = Vector3::new(1_f64, 1_f64, 0_f64) / 2_f64;
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_ulps_eq!(expected.real_norm(), 1_f64, abs_diff_all <= <f64>::EPSILON, ulps_all <= 1_u64);
    assert!(expected.real.dot(&expected.dual) < 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_ne!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_expected_0_75() {
    let expected = expected_0_75();
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(0_f64);
    let translation = Vector3::new(1_f64, 1_f64, 0_f64) / 2_f64;
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_ulps_eq!(expected.real_norm(), 1_f64, abs_diff_all <= <f64>::EPSILON, ulps_all <= 1_u64);
    assert!(expected.real.dot(&expected.dual) < 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_ne!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_qq0_interpolated() {
    let expected = qq0().nlerp(&qq1(), 0.0_f64);
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(-f64::consts::FRAC_PI_4);
    let translation = Vector3::zero();
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_eq!(expected.real_norm(), 1_f64);
    assert_eq!(expected.real.dot(&expected.dual), 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_qq1_interpolated() {
    let expected = qq0().nlerp(&qq1(), 1.0_f64);
    let axis = Unit::from_value(Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64));
    let angle = Radians(f64::consts::FRAC_PI_4);
    let translation = Vector3::new(1_f64, 1_f64, 0_f64);
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_eq!(expected.real_norm(), 1_f64);
    assert_eq!(expected.real.dot(&expected.dual), 0_f64);

    assert_eq!(result.real_norm(), 1_f64);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-15);
}

#[test]
fn test_nlerp_screw_interpolation() {
    let qq0 = qq0();
    let qq1 = qq1();
    let expected_0_50 = expected_0_50();
    let expected_0_25 = expected_0_25();
    let expected_0_75 = expected_0_75();

    assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64),  qq0,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64),  qq1,           abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_relative_eq!(qq0.nlerp(&qq1, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_nlerp_screw_interpolation_apply_qq0() {
    let dual_quaternion = qq0();
    /*
    let scale = 2_f64;
    let point = Vector3::new(1_f64, -1_f64, 0_f64) / f64::sqrt(2_f64);
    let expected = Vector3::new(1_f64, -1_f64, -1_f64) / f64::sqrt(3_f64);
    */
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64                   ),
        Vector3::new(1_f64 / 2_f64,            -1_f64 / 2_f64,            1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new(0_f64,          0_f64,         1_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new( 0_f64,          0_f64,         1_f64                   ),
        Vector3::new(-1_f64 / 2_f64,  1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64,            1_f64 / 2_f64,            1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64),  0_f64),
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),

    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,         0_f64,         -1_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(0_f64,          0_f64,         -1_f64                   ),
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64,            -1_f64 / 2_f64,            -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64                   ),
    );
}

#[test]
fn test_nlerp_screw_interpolation_apply_qq0_interpolated() {
    let dual_quaternion = qq0().nlerp(&qq1(), 0.0_f64);
    /*
    let scale = 2_f64;
    let point = scale * Vector3::new(1_f64, -1_f64, 0_f64) / f64::sqrt(2_f64);
    let expected = scale * Vector3::new(1_f64, -1_f64, -1_f64) / f64::sqrt(3_f64);
    */
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64                   ),
        Vector3::new(1_f64 / 2_f64,            -1_f64 / 2_f64,            1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new(0_f64,          0_f64,         1_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new( 0_f64,          0_f64,         1_f64                   ),
        Vector3::new(-1_f64 / 2_f64,  1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64,            1_f64 / 2_f64,            1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64),  0_f64),
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),

    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,         0_f64,         -1_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(0_f64,          0_f64,         -1_f64                   ),
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64,            -1_f64 / 2_f64,            -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64                   ),
    );
}

#[test]
fn test_nlerp_screw_interpolation_apply_qq1_rotation_only() {
    let one_over_sqrt_2 = 1_f64 / f64::sqrt(2_f64);
    let qq1_rotation = DualQuaternion::from_parts(
        Quaternion::from_parts(
            cos_pi_over_8(),
            Vector3::new(one_over_sqrt_2 * sin_pi_over_8(), one_over_sqrt_2 * sin_pi_over_8(), 0_f64),
        ),
        Quaternion::zero(),
    );
    /*
    let scale = 2_f64;
    let point = Vector3::new(1_f64, -1_f64, 0_f64) / f64::sqrt(2_f64);
    let expected = Vector3::new(1_f64, -1_f64, -1_f64) / f64::sqrt(3_f64);
    */
    check_apply(
        qq1_rotation,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64                   ),
        Vector3::new(1_f64 / 2_f64,            -1_f64 / 2_f64        ,    -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        qq1_rotation,
        Vector3::new(1_f64 / 2_f64,            -1_f64 / 2_f64,            1_f64 / f64::sqrt(2_f64)),
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64                   ),
    );
    check_apply(
        qq1_rotation,
        Vector3::new(0_f64,          0_f64,         1_f64                   ),
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        qq1_rotation,
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,         0_f64,         1_f64                   ),
    );
    check_apply(
        qq1_rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64), 0_f64                   ),
        Vector3::new(-1_f64 / 2_f64,            1_f64 / 2_f64,            1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        qq1_rotation,
        Vector3::new(-1_f64 / 2_f64,            1_f64 / 2_f64,            -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64),  0_f64                   ),
    );
    check_apply(
        qq1_rotation,
        Vector3::new( 0_f64,         0_f64,         -1_f64                   ),
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        qq1_rotation,
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(0_f64,          0_f64,         -1_f64                   ),
    );
}

#[test]
fn test_nlerp_screw_interpolation_apply_qq1() {
    let dual_quaternion = qq1();
    /*
    let scale = 2_f64;
    let point = scale * Vector3::new(1_f64, -1_f64, 0_f64) / f64::sqrt(2_f64);
    let expected = {
        let rotated = scale * Vector3::new(1_f64, -1_f64, 1_f64) / f64::sqrt(3_f64);
        let translated = Vector3::new(1_f64, 1_f64, 0_f64);
        rotated + translated
    };
    */
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64                   ),
        Vector3::new(1_f64 / 2_f64 + 1_f64,    -1_f64 / 2_f64 + 1_f64,    -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64,                    -1_f64 / 2_f64,                    1_f64 / f64::sqrt(2_f64)),
        Vector3::new(1_f64 / f64::sqrt(2_f64) + 1_f64, -1_f64 / f64::sqrt(2_f64) + 1_f64, 0_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(0_f64,                   0_f64,                 1_f64                   ),
        Vector3::new(1_f64 / 2_f64 + 1_f64,  -1_f64 / 2_f64 + 1_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64 + 1_f64, 0_f64 + 1_f64, 1_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64),  0_f64                   ),
        Vector3::new(-1_f64 / 2_f64 + 1_f64,    1_f64 / 2_f64 + 1_f64,     1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64,                     1_f64 / 2_f64,                    -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64) + 1_f64,  1_f64 / f64::sqrt(2_f64) + 1_f64,  0_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new( 0_f64,                 0_f64,                 -1_f64                   ),
        Vector3::new(-1_f64 / 2_f64 + 1_f64, 1_f64 / 2_f64 + 1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(0_f64 + 1_f64,  0_f64 + 1_f64, -1_f64                   ),
    );
}

#[test]
fn test_nlerp_screw_interpolation_apply_qq1_interpolated() {
    let dual_quaternion = qq0().nlerp(&qq1(), 1.0_f64);
    /*
    let scale = 2_f64;
    let point = scale * Vector3::new(1_f64, -1_f64, 0_f64) / f64::sqrt(2_f64);
    let expected = {
        let rotated = scale * Vector3::new(1_f64, -1_f64, 1_f64) / f64::sqrt(3_f64);
        let translated = Vector3::new(1_f64, 1_f64, 0_f64);
        rotated + translated
    };
    */
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64                   ),
        Vector3::new(1_f64 / 2_f64 + 1_f64,    -1_f64 / 2_f64 + 1_f64,    -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64,                    -1_f64 / 2_f64,                    1_f64 / f64::sqrt(2_f64)),
        Vector3::new(1_f64 / f64::sqrt(2_f64) + 1_f64, -1_f64 / f64::sqrt(2_f64) + 1_f64, 0_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(0_f64,                   0_f64,                 1_f64                   ),
        Vector3::new(1_f64 / 2_f64 + 1_f64,  -1_f64 / 2_f64 + 1_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64, 1_f64 / 2_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64 + 1_f64, 0_f64 + 1_f64, 1_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64 / f64::sqrt(2_f64),  0_f64                   ),
        Vector3::new(-1_f64 / 2_f64 + 1_f64,    1_f64 / 2_f64 + 1_f64,     1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(-1_f64 / 2_f64,                     1_f64 / 2_f64,                    -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64) + 1_f64,  1_f64 / f64::sqrt(2_f64) + 1_f64,  0_f64                   ),
    );
    check_apply(
        dual_quaternion,
        Vector3::new( 0_f64,                 0_f64,                 -1_f64                   ),
        Vector3::new(-1_f64 / 2_f64 + 1_f64, 1_f64 / 2_f64 + 1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        dual_quaternion,
        Vector3::new(1_f64 / 2_f64, -1_f64 / 2_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(0_f64 + 1_f64,  0_f64 + 1_f64, -1_f64                   ),
    );
}
