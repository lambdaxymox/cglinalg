use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::{Angle, Radians};

use approx_cmp::assert_relative_eq;

#[rustfmt::skip]
#[test]
fn test_rotation_applied_to_points1() {
    #[track_caller]
    fn check_apply(rotation: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
        let dual_point = DualQuaternion::from_parts(
            Quaternion::unit_s(),
            Quaternion::from_pure(vector),
        );
        let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
        let result = rotated_dual_point.dual.vector();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = DualQuaternion::from_axis_angle(&axis, angle);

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
    #[track_caller]
    fn check_apply(rotation: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
        let dual_point = DualQuaternion::from_parts(
            Quaternion::unit_s(),
            Quaternion::from_pure(vector),
        );
        let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
        let result = rotated_dual_point.dual.vector();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_z());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = DualQuaternion::from_axis_angle(&axis, angle);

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
    #[track_caller]
    fn check_apply(rotation: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
        let dual_point = DualQuaternion::from_parts(
            Quaternion::unit_s(),
            Quaternion::from_pure(vector),
        );
        let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
        let result = rotated_dual_point.dual.vector();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = DualQuaternion::from_axis_angle(&axis, angle);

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
    #[track_caller]
    fn check_apply(rotation: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
        let dual_point = DualQuaternion::from_parts(
            Quaternion::unit_s(),
            Quaternion::from_pure(vector),
        );
        let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
        let result = rotated_dual_point.dual.vector();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_y());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = DualQuaternion::from_axis_angle(&axis, angle);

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
    #[track_caller]
    fn check_apply(rotation: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
        let dual_point = DualQuaternion::from_parts(
            Quaternion::unit_s(),
            Quaternion::from_pure(vector),
        );
        let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
        let result = rotated_dual_point.dual.vector();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = DualQuaternion::from_axis_angle(&axis, angle);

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
    #[track_caller]
    fn check_apply(rotation: DualQuaternion<f64>, vector: Vector3<f64>, expected: Vector3<f64>) {
        let dual_point = DualQuaternion::from_parts(
            Quaternion::unit_s(),
            Quaternion::from_pure(vector),
        );
        let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
        let result = rotated_dual_point.dual.vector();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    }

    let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_x());
    let angle: Radians<f64> = Radians::full_turn_div_4();
    let rotation = DualQuaternion::from_axis_angle(&axis, angle);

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
