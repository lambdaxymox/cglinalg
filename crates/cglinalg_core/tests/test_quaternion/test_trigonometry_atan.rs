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
const TANH_1: f64 = 0.7615941559557647_f64;
// const COS_SQRT_2: f64 = 0.15594369476537447_f64;
// const SIN_SQRT_2: f64 = 0.98776594599273553_f64;
// const TAN_SQRT_2: f64 = 6.33411916704219155_f64;
const COSH_SQRT_3: f64 = 2.9145774401759282_f64;
const SINH_SQRT_3: f64 = 2.7376562338581640_f64;
// const COS_SQRT_3: f64 = -0.16055653857469063_f64;
// const SIN_SQRT_3: f64 = 0.98702664499035378_f64;
// const COSH_SQRT_2: f64 = 2.17818355660857086_f64;
// const SINH_SQRT_2: f64 = 1.93506682217435665_f64;
const TANH_SQRT_2: f64 = 0.88838556158566054_f64;

#[test]
fn test_quaternion_atan1() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_SQRT_3 * SINH_SQRT_3;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_SQRT_3 * SINH_SQRT_3;
            let denominator = (COS_1 * COS_1 + SINH_SQRT_3 * SINH_SQRT_3) * SQRT_3;
            let scale = numerator / denominator;
            Vector3::new(1_f64, 1_f64, 1_f64) * scale
        };

        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 + 1i + 1j + 1k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan2() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_SQRT_3 * SINH_SQRT_3;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_SQRT_3 * SINH_SQRT_3;
            let denominator = (COS_1 * COS_1 + SINH_SQRT_3 * SINH_SQRT_3) * SQRT_3;
            let scale = numerator / denominator;
            Vector3::new(-1_f64, -1_f64, -1_f64) * scale
        };

        Quaternion::from_parts(scalar, vector)
    };
    // expected := 1 - 1i - 1j - 1k
    let expected = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan3() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * TANH_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan4() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * TANH_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan5() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * TANH_1;
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan6() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_1 * SINH_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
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
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan7() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_1 * SINH_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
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
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan8() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_1 * SINH_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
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
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan9() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_1 * SINH_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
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
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan10() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_1 * SINH_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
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
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan11() {
    let quaternion = {
        let scalar = {
            let numerator = SIN_1 * COS_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
            numerator / denominator
        };
        let vector = {
            let numerator = COSH_1 * SINH_1;
            let denominator = COS_1 * COS_1 + SINH_1 * SINH_1;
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
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan12() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan13() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i - 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan14() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan15() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i + 1j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan16() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan17() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 1i + 0j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan18() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan19() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i - 1j + 0k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan20() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i - 1j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan21() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 + 0i - 1j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan22() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 0j + 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_atan23() {
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    // expected := 0 - 1i + 0j - 1k
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.atan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}
