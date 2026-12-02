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
const TAN_1: f64 = 1.55740772465490223_f64;
const COSH_1: f64 = 1.54308063481524378_f64;
const SINH_1: f64 = 1.17520119364380146_f64;
const TANH_1: f64 = 0.7615941559557647_f64;
// const COS_SQRT_2: f64 = 0.15594369476537447_f64;
// const SIN_SQRT_2: f64 = 0.98776594599273553_f64;
const TAN_SQRT_2: f64 = 6.33411916704219155_f64;
// const COSH_SQRT_3: f64 = 2.9145774401759282_f64;
// const SINH_SQRT_3: f64 = 2.7376562338581640_f64;
// const COS_SQRT_3: f64 = -0.16055653857469063_f64;
// const SIN_SQRT_3: f64 = 0.98702664499035378_f64;
// const COSH_SQRT_2: f64 = 2.17818355660857086_f64;
// const SINH_SQRT_2: f64 = 1.93506682217435665_f64;
// const TANH_SQRT_2: f64 = 0.88838556158566054_f64;

#[test]
fn test_quaternion_atanh1() {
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
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh4() {
    let quaternion = {
        let scalar = TANH_1;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 0j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh5() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * TAN_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh6() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * TAN_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh7() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * TAN_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh8() {
    let quaternion = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_1 * SIN_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            let scale = numerator / denominator;
            Vector3::new(1_f64, 0_f64, 0_f64) * scale
        };
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 1i + 0j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh9() {
    let quaternion = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_1 * SIN_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            let scale = numerator / denominator;
            Vector3::new(-1_f64, 0_f64, 0_f64) * scale
        };
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 - 1i + 0j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh10() {
    let quaternion = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_1 * SIN_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            let scale = numerator / denominator;
            Vector3::new(0_f64, 1_f64, 0_f64) * scale
        };
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 1j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh11() {
    let quaternion = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_1 * SIN_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            let scale = numerator / denominator;
            Vector3::new(0_f64, -1_f64, 0_f64) * scale
        };
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i - 1j + 0k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh12() {
    let quaternion = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_1 * SIN_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            let scale = numerator / denominator;
            Vector3::new(0_f64, 0_f64, 1_f64) * scale
        };
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 0j + 1k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh13() {
    let quaternion = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_1 * SIN_1;
            let denominator = COSH_1 * COSH_1 - SIN_1 * SIN_1;
            let scale = numerator / denominator;
            Vector3::new(0_f64, 0_f64, -1_f64) * scale
        };
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 0i + 0j - 1k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh14() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh15() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i - 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh16() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh17() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh18() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh19() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh20() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh21() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i - 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh22() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i - 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh23() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i - 1j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh24() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atanh25() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 0j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}
