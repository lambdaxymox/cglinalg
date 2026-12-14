use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

use approx_cmp::assert_relative_eq;

#[rustfmt::skip]
#[test]
fn test_rotation1() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64, 0_f64, 0_f64                   )),
    );
    let result = DualQuaternion::from_axis_angle(&axis, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation2() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64, 0_f64,  0_f64                   )),
    );
    let result = DualQuaternion::from_axis_angle(&axis, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation3() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64, 0_f64,                    0_f64)),
    );
    let result = DualQuaternion::from_axis_angle(&axis, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation4() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64,  0_f64,                    0_f64)),
    );
    let result = DualQuaternion::from_axis_angle(&axis, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation5() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64,                    0_f64, 0_f64)),
    );
    let result = DualQuaternion::from_axis_angle(&axis, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation6() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64,                     0_f64, 0_f64)),
    );
    let result = DualQuaternion::from_axis_angle(&axis, angle);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[test]
fn test_translation1() {
    let axis: Vector3<f64> = Vector3::unit_z();
    let distance = 17_f64;
    let translation = axis * distance;
    let dual_quaternion = DualQuaternion::from_translation(&translation);

    assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);

    assert_eq!(dual_quaternion.real.scalar(), 1_f64);
    assert_eq!(dual_quaternion.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(dual_quaternion.dual.scalar(), 0_f64);
    assert_eq!(dual_quaternion.dual.vector(), Vector3::new(0_f64, 0_f64, 17_f64 / 2_f64));
}

#[test]
fn test_translation2() {
    let axis: Vector3<f64> = Vector3::unit_y();
    let distance = 17_f64;
    let translation = axis * distance;
    let dual_quaternion = DualQuaternion::from_translation(&translation);

    assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);

    assert_eq!(dual_quaternion.real.scalar(), 1_f64);
    assert_eq!(dual_quaternion.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(dual_quaternion.dual.scalar(), 0_f64);
    assert_eq!(dual_quaternion.dual.vector(), Vector3::new(0_f64, 17_f64 / 2_f64, 0_f64));
}

#[test]
fn test_translation3() {
    let axis: Vector3<f64> = Vector3::unit_x();
    let distance = 17_f64;
    let translation = axis * distance;
    let dual_quaternion = DualQuaternion::from_translation(&translation);

    assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);

    assert_eq!(dual_quaternion.real.scalar(), 1_f64);
    assert_eq!(dual_quaternion.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(dual_quaternion.dual.scalar(), 0_f64);
    assert_eq!(dual_quaternion.dual.vector(), Vector3::new(17_f64 / 2_f64, 0_f64, 0_f64));
}

#[test]
fn test_translation4() {
    let axis: Vector3<f64> = -Vector3::unit_z();
    let distance = 17_f64;
    let translation = axis * distance;
    let dual_quaternion = DualQuaternion::from_translation(&translation);

    assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);

    assert_eq!(dual_quaternion.real.scalar(), 1_f64);
    assert_eq!(dual_quaternion.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(dual_quaternion.dual.scalar(), 0_f64);
    assert_eq!(dual_quaternion.dual.vector(), Vector3::new(0_f64, 0_f64, -17_f64 / 2_f64));
}

#[test]
fn test_translation5() {
    let axis: Vector3<f64> = -Vector3::unit_y();
    let distance = 17_f64;
    let translation = axis * distance;
    let dual_quaternion = DualQuaternion::from_translation(&translation);

    assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);

    assert_eq!(dual_quaternion.real.scalar(), 1_f64);
    assert_eq!(dual_quaternion.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(dual_quaternion.dual.scalar(), 0_f64);
    assert_eq!(dual_quaternion.dual.vector(), Vector3::new(0_f64, -17_f64 / 2_f64, 0_f64));
}

#[test]
fn test_translation6() {
    let axis: Vector3<f64> = -Vector3::unit_x();
    let distance = 17_f64;
    let translation = axis * distance;
    let dual_quaternion = DualQuaternion::from_translation(&translation);

    assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);

    assert_eq!(dual_quaternion.real.scalar(), 1_f64);
    assert_eq!(dual_quaternion.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(dual_quaternion.dual.scalar(), 0_f64);
    assert_eq!(dual_quaternion.dual.vector(), Vector3::new(-17_f64 / 2_f64, 0_f64, 0_f64));
}

#[rustfmt::skip]
#[test]
fn test_rotation_translation1() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let distance = 3_f64;
    let direction = Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64);
    let translation = direction * distance;
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64,         0_f64, 1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(0_f64,                    Vector3::new(3_f64 / 2_f64, 0_f64, 0_f64                   )),
    );
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation_translation2() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let distance = 3_f64;
    let direction = Vector3::new(1_f64, 1_f64, 0_f64) / f64::sqrt(2_f64);
    let translation = direction * distance;
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 0_f64,         -1_f64 / f64::sqrt(2_f64))),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64, 3_f64 / 2_f64,  0_f64                   )),
    );
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation_translation3() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let distance = 3_f64;
    let direction = Vector3::new(1_f64, 0_f64, 1_f64) / f64::sqrt(2_f64);
    let translation = direction * distance;
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64         )),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64, 0_f64,                    3_f64 / 2_f64 )),
    );
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation_translation4() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let distance = 3_f64;
    let direction = Vector3::new(1_f64, 0_f64, 1_f64) / f64::sqrt(2_f64);
    let translation = direction * distance;
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(0_f64,         -1_f64 / f64::sqrt(2_f64), 0_f64)),
        Quaternion::from_parts(0_f64,                    Vector3::new(3_f64 / 2_f64,  0_f64,                    0_f64)),
    );
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation_translation5() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let distance = 3_f64;
    let direction = Vector3::new(0_f64, 1_f64, 1_f64) / f64::sqrt(2_f64);
    let translation = direction * distance;
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64,         0_f64)),
        Quaternion::from_parts(0_f64,                    Vector3::new(0_f64,                    3_f64 / 2_f64, 0_f64)),
    );
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[rustfmt::skip]
#[test]
fn test_rotation_translation6() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let distance = 3_f64;
    let direction = Vector3::new(0_f64, 1_f64, 1_f64) / f64::sqrt(2_f64);
    let translation = direction * distance;
    let expected = DualQuaternion::from_parts(
        Quaternion::from_parts(1_f64 / f64::sqrt(2_f64), Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64        )),
        Quaternion::from_parts(0_f64,                    Vector3::new( 0_f64,                    0_f64, 3_f64 / 2_f64)),
    );
    let result = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    assert_eq!(result.real.dot(&result.dual), 0_f64);
}

#[test]
fn test_inverse_rotation1() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = DualQuaternion::from_axis_angle(&axis, -angle);
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(
        result.real.scalar(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        result.real.vector(),
        Vector3::new(0_f64, 0_f64, -1_f64 / f64::sqrt(2_f64)),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_rotation2() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = DualQuaternion::from_axis_angle(&axis, -angle);
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(
        result.real.scalar(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        result.real.vector(),
        Vector3::new(0_f64, -1_f64 / f64::sqrt(2_f64), 0_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_rotation3() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = DualQuaternion::from_axis_angle(&axis, -angle);
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(
        result.real.scalar(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        result.real.vector(),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_rotation4() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = DualQuaternion::from_axis_angle(&axis, -angle);
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(
        result.real.scalar(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        result.real.vector(),
        Vector3::new(0_f64, 0_f64, 1_f64 / f64::sqrt(2_f64)),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_rotation5() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = DualQuaternion::from_axis_angle(&axis, -angle);
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(
        result.real.scalar(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        result.real.vector(),
        Vector3::new(0_f64, 1_f64 / f64::sqrt(2_f64), 0_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_rotation6() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    let expected = DualQuaternion::from_axis_angle(&axis, -angle);
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_relative_eq!(
        result.real.scalar(),
        1_f64 / f64::sqrt(2_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_relative_eq!(
        result.real.vector(),
        Vector3::new(1_f64 / f64::sqrt(2_f64), 0_f64, 0_f64),
        abs_diff_all <= 1e-10,
        relative_all <= <f64>::EPSILON,
    );
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_translation1() {
    let axis: Vector3<f64> = Vector3::unit_z();
    let distance = 17_f64;
    let dual_quaternion = DualQuaternion::from_translation(&(axis * distance));
    let expected = DualQuaternion::from_translation(&((-axis) * distance));
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_eq!(result.real.scalar(), 1_f64);
    assert_eq!(result.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, -17_f64 / 2_f64));
}

#[test]
fn test_inverse_translation2() {
    let axis: Vector3<f64> = Vector3::unit_y();
    let distance = 17_f64;
    let dual_quaternion = DualQuaternion::from_translation(&(axis * distance));
    let expected = DualQuaternion::from_translation(&((-axis) * distance));
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_eq!(result.real.scalar(), 1_f64);
    assert_eq!(result.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, -17_f64 / 2_f64, 0_f64));
}

#[test]
fn test_inverse_translation3() {
    let axis: Vector3<f64> = Vector3::unit_x();
    let distance = 17_f64;
    let dual_quaternion = DualQuaternion::from_translation(&(axis * distance));
    let expected = DualQuaternion::from_translation(&((-axis) * distance));
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_eq!(result.real.scalar(), 1_f64);
    assert_eq!(result.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(-17_f64 / 2_f64, 0_f64, 0_f64));
}

#[test]
fn test_inverse_translation4() {
    let axis: Vector3<f64> = -Vector3::unit_z();
    let distance = 17_f64;
    let dual_quaternion = DualQuaternion::from_translation(&(axis * distance));
    let expected = DualQuaternion::from_translation(&((-axis) * distance));
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_eq!(result.real.scalar(), 1_f64);
    assert_eq!(result.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 0_f64, 17_f64 / 2_f64));
}

#[test]
fn test_inverse_translation5() {
    let axis: Vector3<f64> = -Vector3::unit_y();
    let distance = 17_f64;
    let dual_quaternion = DualQuaternion::from_translation(&(axis * distance));
    let expected = DualQuaternion::from_translation(&((-axis) * distance));
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_eq!(result.real.scalar(), 1_f64);
    assert_eq!(result.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(0_f64, 17_f64 / 2_f64, 0_f64));
}

#[test]
fn test_inverse_translation6() {
    let axis: Vector3<f64> = -Vector3::unit_x();
    let distance = 17_f64;
    let dual_quaternion = DualQuaternion::from_translation(&(axis * distance));
    let expected = DualQuaternion::from_translation(&((-axis) * distance));
    let result = dual_quaternion.inverse();

    assert_eq!(result, expected);
    assert_eq!(result.real.dot(&result.dual), 0_f64);

    assert_eq!(result.real.scalar(), 1_f64);
    assert_eq!(result.real.vector(), Vector3::new(0_f64, 0_f64, 0_f64));
    assert_eq!(result.dual.scalar(), 0_f64);
    assert_eq!(result.dual.vector(), Vector3::new(17_f64 / 2_f64, 0_f64, 0_f64));
}
