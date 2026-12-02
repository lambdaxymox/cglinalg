use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

const SQRT_2: f64 = 1.41421356237309505_f64;
const SQRT_3: f64 = 1.73205080756887729_f64;
const COS_1: f64 = 0.54030230586813972_f64;
const SIN_1: f64 = 0.84147098480789651_f64;
// const TAN_1: f64 = 1.55740772465490223_f64;
const COSH_1: f64 = 1.54308063481524378_f64;
const SINH_1: f64 = 1.17520119364380146_f64;
// const TANH_1: f64 = 0.7615941559557647_f64;
// const COS_SQRT_2: f64 = 0.15594369476537447_f64;
// const SIN_SQRT_2: f64 = 0.98776594599273553_f64;
// const TAN_SQRT_2: f64 = 6.33411916704219155_f64;
const COSH_SQRT_3: f64 = 2.9145774401759282_f64;
const SINH_SQRT_3: f64 = 2.7376562338581640_f64;
// const COS_SQRT_3: f64 = -0.16055653857469063_f64;
// const SIN_SQRT_3: f64 = 0.98702664499035378_f64;
// const COSH_SQRT_2: f64 = 2.17818355660857086_f64;
const SINH_SQRT_2: f64 = 1.93506682217435665_f64;
// const TANH_SQRT_2: f64 = 0.88838556158566054_f64;

#[test]
fn test_quaternion_sin_real() {
    let base_angle = 0_f64;
    let angle_multiple = f64::consts::FRAC_PI_8;
    for i in 0..400 {
        let angle = base_angle + angle_multiple * (i as f64);
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(angle.sin());
        let result = quaternion.sin();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_sin_n_times_pi() {
    for i in 0..400 {
        let angle = (i as f64) * f64::consts::PI;
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::zero();
        let result = quaternion.sin();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-12, relative_all <= <f64>::EPSILON);
    }

    for i in 0..400 {
        let angle = -(i as f64) * f64::consts::PI;
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::zero();
        let result = quaternion.sin();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-12, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_sin_pi_over_two_plus_n_times_two_pi() {
    for i in 0..400 {
        let angle = f64::consts::FRAC_PI_2 + (i as f64) * (2_f64 * f64::consts::PI);
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(1_f64);
        let result = quaternion.sin();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-12, relative_all <= <f64>::EPSILON);
    }

    for i in 0..400 {
        let angle = -(f64::consts::FRAC_PI_2 + (i as f64) * (2_f64 * f64::consts::PI));
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(-1_f64);
        let result = quaternion.sin();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-12, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_cos_n_times_two_pi() {
    for i in 0..400 {
        let angle = (i as f64) * (2_f64 * f64::consts::PI);
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(1_f64);
        let result = quaternion.cos();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-12, relative_all <= <f64>::EPSILON);
    }

    for i in 0..400 {
        let angle = -(i as f64) * (2_f64 * f64::consts::PI);
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(1_f64);
        let result = quaternion.cos();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-12, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_sin1() {
    // quaternion := 0 + 0i + 0k + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin2() {
    // quaternion := 1 + 1i + 1j + 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_SQRT_3;
        let vector = Vector3::new(1_f64, 1_f64, 1_f64) * (COS_1 * SINH_SQRT_3 / SQRT_3);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin3() {
    // quaternion := 1 - 1i - 1j - 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_SQRT_3;
        let vector = Vector3::new(-1_f64, -1_f64, -1_f64) * (COS_1 * SINH_SQRT_3 / SQRT_3);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin4() {
    // quaternion := 1 + 0i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin5() {
    // quaternion := 0 + 1i + 0j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * SINH_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin6() {
    // quaternion := 0 + 0i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * SINH_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin7() {
    // quaternion := 0 + 0i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * SINH_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin8() {
    // quaternion := 1 + 1i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_1;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * (COS_1 * SINH_1);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin9() {
    // quaternion := 1 - 1i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_1;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64) * (COS_1 * SINH_1);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin10() {
    // quaternion := 1 + 0i + 1j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_1;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * (COS_1 * SINH_1);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin11() {
    // quaternion := 1 + 0i - 1j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_1;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64) * (COS_1 * SINH_1);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin12() {
    // quaternion := 1 + 0i + 0j + 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_1;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * (COS_1 * SINH_1);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin13() {
    // quaternion := 1 + 0i + 0j - 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = SIN_1 * COSH_1;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64) * (COS_1 * SINH_1);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin14() {
    // quaternion := 0 + 1i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin15() {
    // quaternion := 0 + 1i - 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin16() {
    // quaternion := 0 + 0i + 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin17() {
    // quaternion := 0 + 0i + 1j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin18() {
    // quaternion := 0 + 1i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin19() {
    // quaternion := 0 + 1i + 0j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin20() {
    // quaternion := 0 - 1i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin21() {
    // quaternion := 0 - 1i - 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin22() {
    // quaternion := 0 + 0i - 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin23() {
    // quaternion := 0 + 0i - 1j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin24() {
    // quaternion := 0 - 1i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_sin25() {
    // quaternion := 0 - 1i + 0j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64) * (SINH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.sin();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}
