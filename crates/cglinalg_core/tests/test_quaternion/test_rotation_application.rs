use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::{
    Angle,
    Radians,
};

#[track_caller]
fn check_apply(rotation: Quaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
    let point = Quaternion::from_pure(vector);
    let rotated_point = rotation * point * rotation.conjugate();
    let result = rotated_point.vector();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
}

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points1() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = Quaternion::from_axis_angle(&axis, angle);

    check_apply(rotation, Vector3::new( 1_f64,  0_f64, 0_f64), Vector3::new( 0_f64,  1_f64, 0_f64));
    check_apply(rotation, Vector3::new( 0_f64,  1_f64, 0_f64), Vector3::new(-1_f64,  0_f64, 0_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, 0_f64), Vector3::new( 0_f64, -1_f64, 0_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, 0_f64), Vector3::new( 1_f64,  0_f64, 0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
    );

    check_apply(rotation, Vector3::new( 1_f64,  0_f64, -1_f64), Vector3::new( 0_f64,  1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64,  1_f64, -1_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new( 1_f64,  0_f64, -1_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
    );

    check_apply(rotation, Vector3::new( 1_f64,  0_f64, 1_f64), Vector3::new( 0_f64,  1_f64, 1_f64));
    check_apply(rotation, Vector3::new( 0_f64,  1_f64, 1_f64), Vector3::new(-1_f64,  0_f64, 1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, 1_f64), Vector3::new( 0_f64, -1_f64, 1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, 1_f64), Vector3::new( 1_f64,  0_f64, 1_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
    );
}

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points2() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = Quaternion::from_axis_angle(&axis, angle);

    check_apply(rotation, Vector3::new( 1_f64,  0_f64, 0_f64), Vector3::new( 0_f64, -1_f64, 0_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, 0_f64), Vector3::new(-1_f64,  0_f64, 0_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, 0_f64), Vector3::new( 0_f64,  1_f64, 0_f64));
    check_apply(rotation, Vector3::new( 0_f64,  1_f64, 0_f64), Vector3::new( 1_f64,  0_f64, 0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
    );

    check_apply(rotation, Vector3::new( 1_f64,  0_f64, -1_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new( 0_f64,  1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64,  1_f64, -1_f64), Vector3::new( 1_f64,  0_f64, -1_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
    );

    check_apply(rotation, Vector3::new( 1_f64,  0_f64, 1_f64), Vector3::new( 0_f64, -1_f64, 1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, 1_f64), Vector3::new(-1_f64,  0_f64, 1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, 1_f64), Vector3::new( 0_f64,  1_f64, 1_f64));
    check_apply(rotation, Vector3::new( 0_f64,  1_f64, 1_f64), Vector3::new( 1_f64,  0_f64, 1_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
    );
}

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points3() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = Quaternion::from_axis_angle(&axis, angle);

    check_apply(rotation, Vector3::new( 1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, 0_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 0_f64, -1_f64), Vector3::new(-1_f64, 0_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, 0_f64,  1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 0_f64,  1_f64), Vector3::new( 1_f64, 0_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
        Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
        Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new( 1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64,  1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64,  1_f64), Vector3::new( 1_f64, -1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
        Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
        Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new( 1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 1_f64, -1_f64), Vector3::new(-1_f64, 1_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64,  1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 1_f64,  1_f64), Vector3::new( 1_f64, 1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
        Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
        Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
    );
}

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points4() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = Quaternion::from_axis_angle(&axis, angle);

    check_apply(rotation, Vector3::new( 1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, 0_f64,  1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 0_f64,  1_f64), Vector3::new(-1_f64, 0_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, 0_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 0_f64, -1_f64), Vector3::new( 1_f64, 0_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
        Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
        Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new( 1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64,  1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64,  1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new( 1_f64, -1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, 1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, 1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
        Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
        Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new( 1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64,  1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 1_f64,  1_f64), Vector3::new(-1_f64, 1_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64, -1_f64));
    check_apply(rotation, Vector3::new( 0_f64, 1_f64, -1_f64), Vector3::new( 1_f64, 1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
        Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
        Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
    );
}

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points5() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = Quaternion::from_axis_angle(&axis, angle);

    check_apply(rotation, Vector3::new(0_f64,  1_f64,  0_f64), Vector3::new(0_f64,  0_f64,  1_f64));
    check_apply(rotation, Vector3::new(0_f64,  0_f64,  1_f64), Vector3::new(0_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(0_f64, -1_f64,  0_f64), Vector3::new(0_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(0_f64,  0_f64, -1_f64), Vector3::new(0_f64,  1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new(-1_f64,  1_f64,  0_f64), Vector3::new(-1_f64,  0_f64,  1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64,  1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new(-1_f64,  1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new(1_f64,  1_f64,  0_f64), Vector3::new(1_f64,  0_f64,  1_f64));
    check_apply(rotation, Vector3::new(1_f64,  0_f64,  1_f64), Vector3::new(1_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(1_f64, -1_f64,  0_f64), Vector3::new(1_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(1_f64,  0_f64, -1_f64), Vector3::new(1_f64,  1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
    );
}

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points6() {
    let axis: Unit<Vector3<f64>> = Unit::from_value(-Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = Quaternion::from_axis_angle(&axis, angle);

    check_apply(rotation, Vector3::new(0_f64,  1_f64,  0_f64), Vector3::new(0_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(0_f64,  0_f64, -1_f64), Vector3::new(0_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(0_f64, -1_f64,  0_f64), Vector3::new(0_f64,  0_f64,  1_f64));
    check_apply(rotation, Vector3::new(0_f64,  0_f64,  1_f64), Vector3::new(0_f64,  1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,   1_f64 / 2_f64           ),
        Vector3::new( 0_f64,  1_f64 / 2_f64,             -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new(-1_f64,  1_f64,  0_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new(-1_f64,  0_f64,  1_f64));
    check_apply(rotation, Vector3::new(-1_f64,  0_f64,  1_f64), Vector3::new(-1_f64,  1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
    );

    check_apply(rotation, Vector3::new(1_f64,  1_f64,  0_f64), Vector3::new(1_f64,  0_f64, -1_f64));
    check_apply(rotation, Vector3::new(1_f64,  0_f64, -1_f64), Vector3::new(1_f64, -1_f64,  0_f64));
    check_apply(rotation, Vector3::new(1_f64, -1_f64,  0_f64), Vector3::new(1_f64,  0_f64,  1_f64));
    check_apply(rotation, Vector3::new(1_f64,  0_f64,  1_f64), Vector3::new(1_f64,  1_f64,  0_f64));

    check_apply(
        rotation,
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
    );

    check_apply(
        rotation,
        Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
    );
    check_apply(
        rotation,
        Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
    );
}
