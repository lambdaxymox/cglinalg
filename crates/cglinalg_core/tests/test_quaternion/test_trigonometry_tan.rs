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
const TAN_1: f64 = 1.55740772465490223_f64;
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
fn test_quaternion_tan_real() {
    let base_angle = 0_f64;
    let angle_multiple = f64::consts::FRAC_PI_8;
    for i in 0..400 {
        let angle = base_angle + angle_multiple * (i as f64);
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(angle.tan());
        let result = quaternion.tan();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_tan1() {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan2() {
    // quaternion := 1 + 1i + 1j + 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan3() {
    // quaternion := 1 - 1i - 1j - 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan4() {
    // quaternion := 1 + 0i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = TAN_1;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan5() {
    // quaternion := 0 + 1i + 0j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * TANH_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan6() {
    // quaternion := 0 + 0i + 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * TANH_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan7() {
    // quaternion := 0 + 0i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * TANH_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan8() {
    // quaternion := 1 + 1i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan9() {
    // quaternion := 1 - 1i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan10() {
    // quaternion := 1 + 0i + 1j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan11() {
    // quaternion := 1 + 0i - 1j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan12() {
    // quaternion := 1 + 0i + 0j + 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan13() {
    // quaternion := 1 + 0i + 0j - 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan14() {
    // quaternion := 0 + 1i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan15() {
    // quaternion := 0 + 1i - 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan16() {
    // quaternion := 0 + 0i + 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan17() {
    // quaternion := 0 + 0i + 1j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan18() {
    // quaternion := 0 + 1i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan19() {
    // quaternion := 0 + 1i + 0j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan20() {
    // quaternion := 0 - 1i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan21() {
    // quaternion := 0 - 1i - 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan22() {
    // quaternion := 0 + 0i - 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan23() {
    // quaternion := 0 + 0i - 1j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan24() {
    // quaternion := 0 - 1i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tan25() {
    // quaternion := 0 - 1i + 0j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64) * (TANH_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tan();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
}
