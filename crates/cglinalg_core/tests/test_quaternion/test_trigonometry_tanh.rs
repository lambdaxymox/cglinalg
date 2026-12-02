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
const TAN_SQRT_2: f64 = 6.33411916704219155_f64;
// const COSH_SQRT_3: f64 = 2.9145774401759282_f64;
// const SINH_SQRT_3: f64 = 2.7376562338581640_f64;
const COS_SQRT_3: f64 = -0.16055653857469063_f64;
const SIN_SQRT_3: f64 = 0.98702664499035378_f64;
// const COSH_SQRT_2: f64 = 2.17818355660857086_f64;
// const SINH_SQRT_2: f64 = 1.93506682217435665_f64;
// const TANH_SQRT_2: f64 = 0.88838556158566054_f64;

#[test]
fn test_quaternion_tanh_real() {
    let base_angle = 0_f64;
    let angle_multiple = f64::consts::FRAC_PI_8;
    for i in 0..400 {
        let angle = base_angle + angle_multiple * (i as f64);
        let quaternion = Quaternion::from_real(angle);
        let expected = Quaternion::from_real(angle.tanh());
        let result = quaternion.tanh();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-15, relative_all <= <f64>::EPSILON);
    }
}

#[test]
fn test_quaternion_tanh1() {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh2() {
    // quaternion := 1 + 1i + 1j + 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_SQRT_3 * SIN_SQRT_3;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_SQRT_3 * SIN_SQRT_3;
            let denominator = (COSH_1 * COSH_1 - SIN_SQRT_3 * SIN_SQRT_3) * SQRT_3;
            let scale = numerator / denominator;
            Vector3::new(1_f64, 1_f64, 1_f64) * scale
        };

        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh3() {
    // quaternion := 1 - 1i - 1j - 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = {
            let numerator = SINH_1 * COSH_1;
            let denominator = COSH_1 * COSH_1 - SIN_SQRT_3 * SIN_SQRT_3;
            numerator / denominator
        };
        let vector = {
            let numerator = COS_SQRT_3 * SIN_SQRT_3;
            let denominator = (COSH_1 * COSH_1 - SIN_SQRT_3 * SIN_SQRT_3) * SQRT_3;
            let scale = numerator / denominator;
            Vector3::new(-1_f64, -1_f64, -1_f64) * scale
        };

        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh4() {
    // quaternion := 1 + 0i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = TANH_1;
        let vector = Vector3::new(0_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh5() {
    // quaternion := 0 + 1i + 0j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64) * TAN_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh6() {
    // quaternion := 0 + 0i + 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64) * TAN_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh7() {
    // quaternion := 0 + 0i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64) * TAN_1;
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh8() {
    // quaternion := 1 + 1i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh9() {
    // quaternion := 1 - 1i + 0j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh10() {
    // quaternion := 1 + 0i + 1j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh11() {
    // quaternion := 1 + 0i - 1j + 0k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh12() {
    // quaternion := 1 + 0i + 0j + 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh13() {
    // quaternion := 1 + 0i + 0j - 1k
    let quaternion = {
        let scalar = 1_f64;
        let vector = Vector3::new(0_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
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
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh14() {
    // quaternion := 0 + 1i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh15() {
    // quaternion := 0 + 1i - 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, -1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh16() {
    // quaternion := 0 + 0i + 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh17() {
    // quaternion := 0 + 0i + 1j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, 1_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh18() {
    // quaternion := 0 + 1i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh19() {
    // quaternion := 0 + 1i + 0j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(1_f64, 0_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh20() {
    // quaternion := 0 - 1i + 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh21() {
    // quaternion := 0 - 1i - 1j + 0k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, -1_f64, 0_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh22() {
    // quaternion := 0 + 0i - 1j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh23() {
    // quaternion := 0 + 0i - 1j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(0_f64, -1_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh24() {
    // quaternion := 0 - 1i + 0j + 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, 1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}

#[test]
fn test_quaternion_tanh25() {
    // quaternion := 0 - 1i + 0j - 1k
    let quaternion = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64);
        Quaternion::from_parts(scalar, vector)
    };
    let expected = {
        let scalar = 0_f64;
        let vector = Vector3::new(-1_f64, 0_f64, -1_f64) * (TAN_SQRT_2 / SQRT_2);
        Quaternion::from_parts(scalar, vector)
    };
    let result = quaternion.tanh();

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-13, relative_all <= <f64>::EPSILON);
}
