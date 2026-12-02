use approx_cmp::assert_relative_eq;
use cglinalg_core::{
    Quaternion,
    Vector3,
};

use core::f64;

const SQRT_2: f64 = 1.41421356237309505_f64;
// const SQRT_3: f64 = 1.73205080756887729_f64;
const COS_1: f64 = 0.54030230586813972_f64;
const SIN_1: f64 = 0.84147098480789651_f64;
// const TAN_1: f64 = 1.55740772465490223_f64;
const COSH_1: f64 = 1.54308063481524378_f64;
const SINH_1: f64 = 1.17520119364380146_f64;
// const TANH_1: f64 = 0.7615941559557647_f64;
// const COS_SQRT_2: f64 = 0.15594369476537447_f64;
const SIN_SQRT_2: f64 = 0.98776594599273553_f64;
// const TAN_SQRT_2: f64 = 6.33411916704219155_f64;
// const COSH_SQRT_3: f64 = 2.9145774401759282_f64;
// const SINH_SQRT_3: f64 = 2.7376562338581640_f64;
// const COS_SQRT_3: f64 = -0.16055653857469063_f64;
// const SIN_SQRT_3: f64 = 0.98702664499035378_f64;
// const COSH_SQRT_2: f64 = 2.17818355660857086_f64;
// const SINH_SQRT_2: f64 = 1.93506682217435665_f64;
// const TANH_SQRT_2: f64 = 0.88838556158566054_f64;

#[test]
fn test_quaternion_asinh1() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 0k + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh2() {
    let quaternion = {
        let scalar = SINH_1;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 0j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh3() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * SIN_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh4() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * SIN_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh5() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * SIN_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh6() {
    let quaternion = {
        let scalar = SINH_1 * COS_1;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * (COSH_1 * SIN_1);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 1i + 0j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh7() {
    let quaternion = {
        let scalar = SINH_1 * COS_1;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64) * (COSH_1 * SIN_1);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 - 1i + 0j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh8() {
    let quaternion = {
        let scalar = SINH_1 * COS_1;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * (COSH_1 * SIN_1);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 1j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh9() {
    let quaternion = {
        let scalar = SINH_1 * COS_1;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64) * (COSH_1 * SIN_1);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i - 1j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh10() {
    let quaternion = {
        let scalar = SINH_1 * COS_1;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * (COSH_1 * SIN_1);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 0j + 1k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh11() {
    let quaternion = {
        let scalar = SINH_1 * COS_1;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64) * (COSH_1 * SIN_1);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 0j - 1k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh12() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh13() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i - 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh14() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh15() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh16() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh17() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh18() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh19() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i - 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh20() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i - 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh21() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i - 1j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh22() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_asinh23() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64) * (SIN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 0j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.asinh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}
