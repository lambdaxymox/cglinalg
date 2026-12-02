use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};

use approx_cmp::assert_relative_eq;

#[test]
fn test_dual_quaternion_addition1() {
    let qq1 = DualQuaternion::from_real(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    let qq2 = DualQuaternion::from_real(Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32));
    let expected = DualQuaternion::from_real(Quaternion::new(6_i32, 8_i32, 10_i32, 12_i32));
    let result = qq1 + qq2;

    assert_eq!(result, expected);
}

#[test]
fn test_dual_quaternion_addition2() {
    let qq1 = DualQuaternion::from_dual(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    let qq2 = DualQuaternion::from_dual(Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32));
    let expected = DualQuaternion::from_dual(Quaternion::new(6_i32, 8_i32, 10_i32, 12_i32));
    let result = qq1 + qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_addition3() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(9_i32,  10_i32, 11_i32, 12_i32),
        Quaternion::new(13_i32, 14_i32, 15_i32, 16_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(10_i32, 12_i32, 14_i32, 16_i32),
        Quaternion::new(18_i32, 20_i32, 22_i32, 24_i32),
    );
    let result = qq1 + qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_addition4() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 0_i32, 3_i32, 0_i32),
        Quaternion::new(0_i32, 6_i32, 0_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(9_i32, 0_i32,  11_i32, 0_i32),
        Quaternion::new(0_i32, 14_i32, 0_i32,  16_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(10_i32, 0_i32,  14_i32, 0_i32),
        Quaternion::new(0_i32,  20_i32, 0_i32,  24_i32),
    );
    let result = qq1 + qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_addition5() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(0_i32, 2_i32, 0_i32, 4_i32),
        Quaternion::new(5_i32, 0_i32, 7_i32, 0_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_i32,  10_i32, 0_i32,  12_i32),
        Quaternion::new(13_i32, 0_i32,  15_i32, 0_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(0_i32,  12_i32, 0_i32,  16_i32),
        Quaternion::new(18_i32, 0_i32,  22_i32, 0_i32),
    );
    let result = qq1 + qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_addition6() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1.5_f64,  -2_f64, 3.99_f64, 57_f64),
        Quaternion::new(9.02_f64,  0_f64, 17_f64,   2983_f64),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_f64,  10.383_f64,  9.083_f64,  12.09238_f64),
        Quaternion::new(13_f64, 2938420_f64, 15_f64,    -95_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(1.5_f64,   8.383_f64,   13.073_f64, 69.09238_f64),
        Quaternion::new(22.02_f64, 2938420_f64, 32_f64,     2888_f64),
    );
    let result = qq1 + qq2;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
}

#[test]
fn test_dual_quaternion_subtraction1() {
    let qq1 = DualQuaternion::from_real(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    let qq2 = DualQuaternion::from_real(Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32));
    let expected = DualQuaternion::from_real(Quaternion::new(-4_i32, -4_i32, -4_i32, -4_i32));
    let result = qq1 - qq2;

    assert_eq!(result, expected);
}

#[test]
fn test_dual_quaternion_subtraction2() {
    let qq1 = DualQuaternion::from_dual(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    let qq2 = DualQuaternion::from_dual(Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32));
    let expected = DualQuaternion::from_dual(Quaternion::new(-4_i32, -4_i32, -4_i32, -4_i32));
    let result = qq1 - qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_subtraction3() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(9_i32,  10_i32, 11_i32, 12_i32),
        Quaternion::new(13_i32, 14_i32, 15_i32, 16_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-8_i32, -8_i32, -8_i32, -8_i32),
        Quaternion::new(-8_i32, -8_i32, -8_i32, -8_i32),
    );
    let result = qq1 - qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_subtraction4() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 0_i32, 3_i32, 0_i32),
        Quaternion::new(0_i32, 6_i32, 0_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(9_i32,  0_i32,  11_i32, 0_i32),
        Quaternion::new(0_i32, 14_i32, 0_i32, 16_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-8_i32,  0_i32, -8_i32,  0_i32),
        Quaternion::new( 0_i32, -8_i32,  0_i32, -8_i32),
    );
    let result = qq1 - qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_subtraction5() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(0_i32, 2_i32, 0_i32, 4_i32),
        Quaternion::new(5_i32, 0_i32, 7_i32, 0_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_i32,  10_i32, 0_i32,  12_i32),
        Quaternion::new(13_i32, 0_i32,  15_i32, 0_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new( 0_i32, -8_i32,  0_i32, -8_i32),
        Quaternion::new(-8_i32,  0_i32, -8_i32,  0_i32),
    );
    let result = qq1 - qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_subtraction6() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1.5_f64,  -2_f64, 3.99_f64, 57_f64),
        Quaternion::new(9.02_f64,  0_f64, 17_f64,   2983_f64),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_f64,  10.383_f64,  9.083_f64,  12.09238_f64),
        Quaternion::new(13_f64, 2938420_f64, 15_f64,    -95_f64),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(1.5_f64,   -12.383_f64,   -5.093_f64, 44.90762_f64),
        Quaternion::new(-3.98_f64,  -2938420_f64, 2_f64,     3078_f64),
    );
    let result = qq1 - qq2;

    assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_rs() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_rs_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(2_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_rs_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_rs_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );

    let result_rs_rs = unit_rs + unit_rs;
    let result_rs_rx = unit_rs + unit_rx;
    let result_rs_ry = unit_rs + unit_ry;
    let result_rs_rz = unit_rs + unit_rz;
    let result_rs_ds = unit_rs + unit_ds;
    let result_rs_dx = unit_rs + unit_dx;
    let result_rs_dy = unit_rs + unit_dy;
    let result_rs_dz = unit_rs + unit_dz;

    assert_eq!(result_rs_rs, expected_rs_rs);
    assert_eq!(result_rs_rx, expected_rs_rx);
    assert_eq!(result_rs_ry, expected_rs_ry);
    assert_eq!(result_rs_rz, expected_rs_rz);
    assert_eq!(result_rs_ds, expected_rs_ds);
    assert_eq!(result_rs_dx, expected_rs_dx);
    assert_eq!(result_rs_dy, expected_rs_dy);
    assert_eq!(result_rs_dz, expected_rs_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_rx() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_rx_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(2_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_rx_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_rx_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );

    let result_rx_rs = unit_rx + unit_rs;
    let result_rx_rx = unit_rx + unit_rx;
    let result_rx_ry = unit_rx + unit_ry;
    let result_rx_rz = unit_rx + unit_rz;
    let result_rx_ds = unit_rx + unit_ds;
    let result_rx_dx = unit_rx + unit_dx;
    let result_rx_dy = unit_rx + unit_dy;
    let result_rx_dz = unit_rx + unit_dz;

    assert_eq!(result_rx_rs, expected_rx_rs);
    assert_eq!(result_rx_rx, expected_rx_rx);
    assert_eq!(result_rx_ry, expected_rx_ry);
    assert_eq!(result_rx_rz, expected_rx_rz);
    assert_eq!(result_rx_ds, expected_rx_ds);
    assert_eq!(result_rx_dx, expected_rx_dx);
    assert_eq!(result_rx_dy, expected_rx_dy);
    assert_eq!(result_rx_dz, expected_rx_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_ry() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_ry_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 2_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_ry_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_ry_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );

    let result_ry_rs = unit_ry + unit_rs;
    let result_ry_rx = unit_ry + unit_rx;
    let result_ry_ry = unit_ry + unit_ry;
    let result_ry_rz = unit_ry + unit_rz;
    let result_ry_ds = unit_ry + unit_ds;
    let result_ry_dx = unit_ry + unit_dx;
    let result_ry_dy = unit_ry + unit_dy;
    let result_ry_dz = unit_ry + unit_dz;

    assert_eq!(result_ry_rs, expected_ry_rs);
    assert_eq!(result_ry_rx, expected_ry_rx);
    assert_eq!(result_ry_ry, expected_ry_ry);
    assert_eq!(result_ry_rz, expected_ry_rz);
    assert_eq!(result_ry_ds, expected_ry_ds);
    assert_eq!(result_ry_dx, expected_ry_dx);
    assert_eq!(result_ry_dy, expected_ry_dy);
    assert_eq!(result_ry_dz, expected_ry_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_rz() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_rz_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 2_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_rz_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_rz_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );

    let result_rz_rs = unit_rz + unit_rs;
    let result_rz_rx = unit_rz + unit_rx;
    let result_rz_ry = unit_rz + unit_ry;
    let result_rz_rz = unit_rz + unit_rz;
    let result_rz_ds = unit_rz + unit_ds;
    let result_rz_dx = unit_rz + unit_dx;
    let result_rz_dy = unit_rz + unit_dy;
    let result_rz_dz = unit_rz + unit_dz;

    assert_eq!(result_rz_rs, expected_rz_rs);
    assert_eq!(result_rz_rx, expected_rz_rx);
    assert_eq!(result_rz_ry, expected_rz_ry);
    assert_eq!(result_rz_rz, expected_rz_rz);
    assert_eq!(result_rz_ds, expected_rz_ds);
    assert_eq!(result_rz_dx, expected_rz_dx);
    assert_eq!(result_rz_dy, expected_rz_dy);
    assert_eq!(result_rz_dz, expected_rz_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_ds() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_ds_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(2_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_ds_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_ds_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );

    let result_ds_rs = unit_ds + unit_rs;
    let result_ds_rx = unit_ds + unit_rx;
    let result_ds_ry = unit_ds + unit_ry;
    let result_ds_rz = unit_ds + unit_rz;
    let result_ds_ds = unit_ds + unit_ds;
    let result_ds_dx = unit_ds + unit_dx;
    let result_ds_dy = unit_ds + unit_dy;
    let result_ds_dz = unit_ds + unit_dz;

    assert_eq!(result_ds_rs, expected_ds_rs);
    assert_eq!(result_ds_rx, expected_ds_rx);
    assert_eq!(result_ds_ry, expected_ds_ry);
    assert_eq!(result_ds_rz, expected_ds_rz);
    assert_eq!(result_ds_ds, expected_ds_ds);
    assert_eq!(result_ds_dx, expected_ds_dx);
    assert_eq!(result_ds_dy, expected_ds_dy);
    assert_eq!(result_ds_dz, expected_ds_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_dx() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_dx_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(2_i32, 0_i32, 0_i32)),
    );
    let expected_dx_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 1_i32, 0_i32)),
    );
    let expected_dx_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 1_i32)),
    );

    let result_dx_rs = unit_dx + unit_rs;
    let result_dx_rx = unit_dx + unit_rx;
    let result_dx_ry = unit_dx + unit_ry;
    let result_dx_rz = unit_dx + unit_rz;
    let result_dx_ds = unit_dx + unit_ds;
    let result_dx_dx = unit_dx + unit_dx;
    let result_dx_dy = unit_dx + unit_dy;
    let result_dx_dz = unit_dx + unit_dz;

    assert_eq!(result_dx_rs, expected_dx_rs);
    assert_eq!(result_dx_rx, expected_dx_rx);
    assert_eq!(result_dx_ry, expected_dx_ry);
    assert_eq!(result_dx_rz, expected_dx_rz);
    assert_eq!(result_dx_ds, expected_dx_ds);
    assert_eq!(result_dx_dx, expected_dx_dx);
    assert_eq!(result_dx_dy, expected_dx_dy);
    assert_eq!(result_dx_dz, expected_dx_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_dy() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_dy_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 1_i32, 0_i32)),
    );
    let expected_dy_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 2_i32, 0_i32)),
    );
    let expected_dy_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 1_i32)),
    );

    let result_dy_rs = unit_dy + unit_rs;
    let result_dy_rx = unit_dy + unit_rx;
    let result_dy_ry = unit_dy + unit_ry;
    let result_dy_rz = unit_dy + unit_rz;
    let result_dy_ds = unit_dy + unit_ds;
    let result_dy_dx = unit_dy + unit_dx;
    let result_dy_dy = unit_dy + unit_dy;
    let result_dy_dz = unit_dy + unit_dz;

    assert_eq!(result_dy_rs, expected_dy_rs);
    assert_eq!(result_dy_rx, expected_dy_rx);
    assert_eq!(result_dy_ry, expected_dy_ry);
    assert_eq!(result_dy_rz, expected_dy_rz);
    assert_eq!(result_dy_ds, expected_dy_ds);
    assert_eq!(result_dy_dx, expected_dy_dx);
    assert_eq!(result_dy_dy, expected_dy_dy);
    assert_eq!(result_dy_dz, expected_dy_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_addition_dz() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_dz_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, 1_i32)),
    );
    let expected_dz_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, 1_i32)),
    );
    let expected_dz_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 2_i32)),
    );

    let result_dz_rs = unit_dz + unit_rs;
    let result_dz_rx = unit_dz + unit_rx;
    let result_dz_ry = unit_dz + unit_ry;
    let result_dz_rz = unit_dz + unit_rz;
    let result_dz_ds = unit_dz + unit_ds;
    let result_dz_dx = unit_dz + unit_dx;
    let result_dz_dy = unit_dz + unit_dy;
    let result_dz_dz = unit_dz + unit_dz;

    assert_eq!(result_dz_rs, expected_dz_rs);
    assert_eq!(result_dz_rx, expected_dz_rx);
    assert_eq!(result_dz_ry, expected_dz_ry);
    assert_eq!(result_dz_rz, expected_dz_rz);
    assert_eq!(result_dz_ds, expected_dz_ds);
    assert_eq!(result_dz_dx, expected_dz_dx);
    assert_eq!(result_dz_dy, expected_dz_dy);
    assert_eq!(result_dz_dz, expected_dz_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_rs() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_rs_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
    );
    let expected_rs_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
    );
    let expected_rs_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rs_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
    );
    let expected_rs_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
    );
    let expected_rs_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
    );

    let result_rs_rs = unit_rs - unit_rs;
    let result_rs_rx = unit_rs - unit_rx;
    let result_rs_ry = unit_rs - unit_ry;
    let result_rs_rz = unit_rs - unit_rz;
    let result_rs_ds = unit_rs - unit_ds;
    let result_rs_dx = unit_rs - unit_dx;
    let result_rs_dy = unit_rs - unit_dy;
    let result_rs_dz = unit_rs - unit_dz;

    assert_eq!(result_rs_rs, expected_rs_rs);
    assert_eq!(result_rs_rx, expected_rs_rx);
    assert_eq!(result_rs_ry, expected_rs_ry);
    assert_eq!(result_rs_rz, expected_rs_rz);
    assert_eq!(result_rs_ds, expected_rs_ds);
    assert_eq!(result_rs_dx, expected_rs_dx);
    assert_eq!(result_rs_dy, expected_rs_dy);
    assert_eq!(result_rs_dz, expected_rs_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_rx() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_rx_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, -1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
    );
    let expected_rx_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, -1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
    );
    let expected_rx_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rx_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new( 1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
    );
    let expected_rx_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32,  0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
    );
    let expected_rx_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32,  0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
    );

    let result_rx_rs = unit_rx - unit_rs;
    let result_rx_rx = unit_rx - unit_rx;
    let result_rx_ry = unit_rx - unit_ry;
    let result_rx_rz = unit_rx - unit_rz;
    let result_rx_ds = unit_rx - unit_ds;
    let result_rx_dx = unit_rx - unit_dx;
    let result_rx_dy = unit_rx - unit_dy;
    let result_rx_dz = unit_rx - unit_dz;

    assert_eq!(result_rx_rs, expected_rx_rs);
    assert_eq!(result_rx_rx, expected_rx_rx);
    assert_eq!(result_rx_ry, expected_rx_ry);
    assert_eq!(result_rx_rz, expected_rx_rz);
    assert_eq!(result_rx_ds, expected_rx_ds);
    assert_eq!(result_rx_dx, expected_rx_dx);
    assert_eq!(result_rx_dy, expected_rx_dy);
    assert_eq!(result_rx_dz, expected_rx_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_ry() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_ry_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, -1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
    );
    let expected_ry_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ry_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
    );
    let expected_ry_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
    );
    let expected_ry_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32,  0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
    );

    let result_ry_rs = unit_ry - unit_rs;
    let result_ry_rx = unit_ry - unit_rx;
    let result_ry_ry = unit_ry - unit_ry;
    let result_ry_rz = unit_ry - unit_rz;
    let result_ry_ds = unit_ry - unit_ds;
    let result_ry_dx = unit_ry - unit_dx;
    let result_ry_dy = unit_ry - unit_dy;
    let result_ry_dz = unit_ry - unit_dz;

    assert_eq!(result_ry_rs, expected_ry_rs);
    assert_eq!(result_ry_rx, expected_ry_rx);
    assert_eq!(result_ry_ry, expected_ry_ry);
    assert_eq!(result_ry_rz, expected_ry_rz);
    assert_eq!(result_ry_ds, expected_ry_ds);
    assert_eq!(result_ry_dx, expected_ry_dx);
    assert_eq!(result_ry_dy, expected_ry_dy);
    assert_eq!(result_ry_dz, expected_ry_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_rz() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_rz_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
    );
    let expected_rz_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_rz_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
    );
    let expected_rz_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
    );
    let expected_rz_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
    );

    let result_rz_rs = unit_rz - unit_rs;
    let result_rz_rx = unit_rz - unit_rx;
    let result_rz_ry = unit_rz - unit_ry;
    let result_rz_rz = unit_rz - unit_rz;
    let result_rz_ds = unit_rz - unit_ds;
    let result_rz_dx = unit_rz - unit_dx;
    let result_rz_dy = unit_rz - unit_dy;
    let result_rz_dz = unit_rz - unit_dz;

    assert_eq!(result_rz_rs, expected_rz_rs);
    assert_eq!(result_rz_rx, expected_rz_rx);
    assert_eq!(result_rz_ry, expected_rz_ry);
    assert_eq!(result_rz_rz, expected_rz_rz);
    assert_eq!(result_rz_ds, expected_rz_ds);
    assert_eq!(result_rz_dx, expected_rz_dx);
    assert_eq!(result_rz_dy, expected_rz_dy);
    assert_eq!(result_rz_dz, expected_rz_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_ds() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_ds_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts( 1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
    );
    let expected_ds_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
    );
    let expected_ds_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_ds_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
    );
    let expected_ds_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
    );
    let expected_ds_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
        Quaternion::from_parts(1_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
    );

    let result_ds_rs = unit_ds - unit_rs;
    let result_ds_rx = unit_ds - unit_rx;
    let result_ds_ry = unit_ds - unit_ry;
    let result_ds_rz = unit_ds - unit_rz;
    let result_ds_ds = unit_ds - unit_ds;
    let result_ds_dx = unit_ds - unit_dx;
    let result_ds_dy = unit_ds - unit_dy;
    let result_ds_dz = unit_ds - unit_dz;

    assert_eq!(result_ds_rs, expected_ds_rs);
    assert_eq!(result_ds_rx, expected_ds_rx);
    assert_eq!(result_ds_ry, expected_ds_ry);
    assert_eq!(result_ds_rz, expected_ds_rz);
    assert_eq!(result_ds_ds, expected_ds_ds);
    assert_eq!(result_ds_dx, expected_ds_dx);
    assert_eq!(result_ds_dy, expected_ds_dy);
    assert_eq!(result_ds_dz, expected_ds_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_dx() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_dx_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts( 0_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new( 1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32,  0_i32, 0_i32)),
    );
    let expected_dx_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32,  0_i32)),
    );
    let expected_dx_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(1_i32, 0_i32, 0_i32)),
    );
    let expected_dx_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_dx_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, -1_i32, 0_i32)),
    );
    let expected_dx_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(1_i32, 0_i32, -1_i32)),
    );

    let result_dx_rs = unit_dx - unit_rs;
    let result_dx_rx = unit_dx - unit_rx;
    let result_dx_ry = unit_dx - unit_ry;
    let result_dx_rz = unit_dx - unit_rz;
    let result_dx_ds = unit_dx - unit_ds;
    let result_dx_dx = unit_dx - unit_dx;
    let result_dx_dy = unit_dx - unit_dy;
    let result_dx_dz = unit_dx - unit_dz;

    assert_eq!(result_dx_rs, expected_dx_rs);
    assert_eq!(result_dx_rx, expected_dx_rx);
    assert_eq!(result_dx_ry, expected_dx_ry);
    assert_eq!(result_dx_rz, expected_dx_rz);
    assert_eq!(result_dx_ds, expected_dx_ds);
    assert_eq!(result_dx_dx, expected_dx_dx);
    assert_eq!(result_dx_dy, expected_dx_dy);
    assert_eq!(result_dx_dz, expected_dx_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_dy() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_dy_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  1_i32, 0_i32)),
    );
    let expected_dy_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32,  0_i32)),
    );
    let expected_dy_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 1_i32, 0_i32)),
    );
    let expected_dy_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 1_i32, 0_i32)),
    );
    let expected_dy_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );
    let expected_dy_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 1_i32, -1_i32)),
    );

    let result_dy_rs = unit_dy - unit_rs;
    let result_dy_rx = unit_dy - unit_rx;
    let result_dy_ry = unit_dy - unit_ry;
    let result_dy_rz = unit_dy - unit_rz;
    let result_dy_ds = unit_dy - unit_ds;
    let result_dy_dx = unit_dy - unit_dx;
    let result_dy_dy = unit_dy - unit_dy;
    let result_dy_dz = unit_dy - unit_dz;

    assert_eq!(result_dy_rs, expected_dy_rs);
    assert_eq!(result_dy_rx, expected_dy_rx);
    assert_eq!(result_dy_ry, expected_dy_ry);
    assert_eq!(result_dy_rz, expected_dy_rz);
    assert_eq!(result_dy_ds, expected_dy_ds);
    assert_eq!(result_dy_dx, expected_dy_dx);
    assert_eq!(result_dy_dy, expected_dy_dy);
    assert_eq!(result_dy_dz, expected_dy_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_subtraction_dz() {
    let unit_rs: DualQuaternion<i32> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<i32> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<i32> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<i32> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<i32> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<i32> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<i32> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<i32> = DualQuaternion::unit_dz();

    let expected_dz_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 1_i32)),
    );
    let expected_dz_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, -1_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32,  1_i32)),
    );
    let expected_dz_ds = DualQuaternion::from_parts(
        Quaternion::from_parts( 0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(-1_i32, Vector3::new(0_i32, 0_i32, 1_i32)),
    );
    let expected_dz_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new( 0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(-1_i32, 0_i32, 1_i32)),
    );
    let expected_dz_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32,  0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, -1_i32, 1_i32)),
    );
    let expected_dz_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
        Quaternion::from_parts(0_i32, Vector3::new(0_i32, 0_i32, 0_i32)),
    );

    let result_dz_rs = unit_dz - unit_rs;
    let result_dz_rx = unit_dz - unit_rx;
    let result_dz_ry = unit_dz - unit_ry;
    let result_dz_rz = unit_dz - unit_rz;
    let result_dz_ds = unit_dz - unit_ds;
    let result_dz_dx = unit_dz - unit_dx;
    let result_dz_dy = unit_dz - unit_dy;
    let result_dz_dz = unit_dz - unit_dz;

    assert_eq!(result_dz_rs, expected_dz_rs);
    assert_eq!(result_dz_rx, expected_dz_rx);
    assert_eq!(result_dz_ry, expected_dz_ry);
    assert_eq!(result_dz_rz, expected_dz_rz);
    assert_eq!(result_dz_ds, expected_dz_ds);
    assert_eq!(result_dz_dx, expected_dz_dx);
    assert_eq!(result_dz_dy, expected_dz_dy);
    assert_eq!(result_dz_dz, expected_dz_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_real_only_dual_quaternions() {
    let unit_rs = DualQuaternion::unit_rs();
    let unit_rx = DualQuaternion::unit_rx();
    let unit_ry = DualQuaternion::unit_ry();
    let unit_rz = DualQuaternion::unit_rz();

    let result_rs = 4_f64 * unit_rs;
    let expected_rs = DualQuaternion::from_parts(
        Quaternion::from_parts(4_f64, Vector3::zero()),
        Quaternion::from_parts(0_f64, Vector3::zero()),
    );

    let result_rx = 4_f64 * unit_rx;
    let expected_rx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::new(4_f64, 0_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::zero()),
    );
    let result_ry = 4_f64 * unit_ry;
    let expected_ry = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 4_f64, 0_f64)),
        Quaternion::from_parts(0_f64, Vector3::zero()),
    );
    let result_rz = 4_f64 * unit_rz;
    let expected_rz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 4_f64)),
        Quaternion::from_parts(0_f64, Vector3::zero()),
    );

    assert_eq!(result_rs, expected_rs);
    assert_eq!(result_rx, expected_rx);
    assert_eq!(result_ry, expected_ry);
    assert_eq!(result_rz, expected_rz);
}

#[rustfmt::skip]
#[test]
fn test_unit_dual_only_dual_quaternions() {
    let unit_ds = DualQuaternion::unit_ds();
    let unit_dx = DualQuaternion::unit_dx();
    let unit_dy = DualQuaternion::unit_dy();
    let unit_dz = DualQuaternion::unit_dz();

    let result_ds = 4_f64 * unit_ds;
    let expected_ds = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::zero()),
        Quaternion::from_parts(4_f64, Vector3::zero()),
    );

    let result_dx = 4_f64 * unit_dx;
    let expected_dx = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::zero()),
        Quaternion::from_parts(0_f64, Vector3::new(4_f64, 0_f64, 0_f64)),
    );
    let result_dy = 4_f64 * unit_dy;
    let expected_dy = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::zero()),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 4_f64, 0_f64)),
    );
    let result_dz = 4_f64 * unit_dz;
    let expected_dz = DualQuaternion::from_parts(
        Quaternion::from_parts(0_f64, Vector3::zero()),
        Quaternion::from_parts(0_f64, Vector3::new(0_f64, 0_f64, 4_f64)),
    );

    assert_eq!(result_ds, expected_ds);
    assert_eq!(result_dx, expected_dx);
    assert_eq!(result_dy, expected_dy);
    assert_eq!(result_dz, expected_dz);
}

#[rustfmt::skip]
#[test]
fn test_unit_products() {
    let zero: DualQuaternion<f64> = DualQuaternion::zero();
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!(unit_rs * unit_rs,  unit_rs);
    assert_eq!(unit_rs * unit_rx,  unit_rx);
    assert_eq!(unit_rs * unit_ry,  unit_ry);
    assert_eq!(unit_rs * unit_rz,  unit_rz);
    assert_eq!(unit_rs * unit_ds,  unit_ds);
    assert_eq!(unit_rs * unit_dx,  unit_dx);
    assert_eq!(unit_rs * unit_dy,  unit_dy);
    assert_eq!(unit_rs * unit_dz,  unit_dz);

    assert_eq!(unit_rx * unit_rs,  unit_rx);
    assert_eq!(unit_rx * unit_rx, -unit_rs);
    assert_eq!(unit_rx * unit_ry,  unit_rz);
    assert_eq!(unit_rx * unit_rz, -unit_ry);
    assert_eq!(unit_rx * unit_ds,  unit_dx);
    assert_eq!(unit_rx * unit_dx, -unit_ds);
    assert_eq!(unit_rx * unit_dy,  unit_dz);
    assert_eq!(unit_rx * unit_dz, -unit_dy);

    assert_eq!(unit_ry * unit_rs,  unit_ry);
    assert_eq!(unit_ry * unit_rx, -unit_rz);
    assert_eq!(unit_ry * unit_ry, -unit_rs);
    assert_eq!(unit_ry * unit_rz,  unit_rx);
    assert_eq!(unit_ry * unit_ds,  unit_dy);
    assert_eq!(unit_ry * unit_dx, -unit_dz);
    assert_eq!(unit_ry * unit_dy, -unit_ds);
    assert_eq!(unit_ry * unit_dz,  unit_dx);

    assert_eq!(unit_rz * unit_rs,  unit_rz);
    assert_eq!(unit_rz * unit_rx,  unit_ry);
    assert_eq!(unit_rz * unit_ry, -unit_rx);
    assert_eq!(unit_rz * unit_rz, -unit_rs);
    assert_eq!(unit_rz * unit_ds,  unit_dz);
    assert_eq!(unit_rz * unit_dx,  unit_dy);
    assert_eq!(unit_rz * unit_dy, -unit_dx);
    assert_eq!(unit_rz * unit_dz, -unit_ds);

    assert_eq!(unit_ds * unit_rs,  unit_ds);
    assert_eq!(unit_ds * unit_rx,  unit_dx);
    assert_eq!(unit_ds * unit_ry,  unit_dy);
    assert_eq!(unit_ds * unit_rz,  unit_dz);
    assert_eq!(unit_ds * unit_ds,  zero);
    assert_eq!(unit_ds * unit_dx,  zero);
    assert_eq!(unit_ds * unit_dy,  zero);
    assert_eq!(unit_ds * unit_dz,  zero);

    assert_eq!(unit_dx * unit_rs,  unit_dx);
    assert_eq!(unit_dx * unit_rx, -unit_ds);
    assert_eq!(unit_dx * unit_ry,  unit_dz);
    assert_eq!(unit_dx * unit_rz, -unit_dy);
    assert_eq!(unit_dx * unit_ds,  zero);
    assert_eq!(unit_dx * unit_dx,  zero);
    assert_eq!(unit_dx * unit_dy,  zero);
    assert_eq!(unit_dx * unit_dz,  zero);

    assert_eq!(unit_dy * unit_rs,  unit_dy);
    assert_eq!(unit_dy * unit_rx, -unit_dz);
    assert_eq!(unit_dy * unit_ry, -unit_ds);
    assert_eq!(unit_dy * unit_rz,  unit_dx);
    assert_eq!(unit_dy * unit_ds,  zero);
    assert_eq!(unit_dy * unit_dx,  zero);
    assert_eq!(unit_dy * unit_dy,  zero);
    assert_eq!(unit_dy * unit_dz,  zero);

    assert_eq!(unit_dz * unit_rs,  unit_dz);
    assert_eq!(unit_dz * unit_rx,  unit_dy);
    assert_eq!(unit_dz * unit_ry, -unit_dx);
    assert_eq!(unit_dz * unit_rz, -unit_ds);
    assert_eq!(unit_dz * unit_ds,  zero);
    assert_eq!(unit_dz * unit_dx,  zero);
    assert_eq!(unit_dz * unit_dy,  zero);
    assert_eq!(unit_dz * unit_dz,  zero);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication1() {
    let qq1 = DualQuaternion::from_real(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    let qq2 = DualQuaternion::from_real(Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32));
    let expected_12 = DualQuaternion::from_parts(
        Quaternion::new(-60_i32, 12_i32, 30_i32, 24_i32),
        Quaternion::new( 0_i32,  0_i32,  0_i32,  0_i32),
    );
    let expected_21 = DualQuaternion::from_parts(
        Quaternion::new(-60_i32, 20_i32, 14_i32, 32_i32),
        Quaternion::new( 0_i32,  0_i32,  0_i32,  0_i32),
    );
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_eq!(result_12, expected_12);
    assert_eq!(result_21, expected_21);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication2() {
    let qq1 = DualQuaternion::from_dual(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    let qq2 = DualQuaternion::from_dual(Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32));
    let expected = DualQuaternion::zero();
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_eq!(result_12, expected);
    assert_eq!(result_21, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication3() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );
    let expected = DualQuaternion::from_parts(
        Quaternion::new(-28_i32,  4_i32,  6_i32,  8_i32),
        Quaternion::new(-120_i32, 32_i32, 44_i32, 56_i32),
    );

    let result = qq1 * qq2;

    assert_eq!(result, expected);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication4() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
        Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(9_i32,  10_i32, 11_i32, 12_i32),
        Quaternion::new(13_i32, 14_i32, 15_i32, 16_i32),
    );
    let expected_12 = DualQuaternion::from_parts(
        Quaternion::new(-92_i32,  20_i32,  54_i32,  40_i32),
        Quaternion::new(-312_i32, 128_i32, 204_i32, 184_i32),
    );
    let expected_21 = DualQuaternion::from_parts(
        Quaternion::new(-92_i32,  36_i32,  22_i32,  56_i32),
        Quaternion::new(-312_i32, 160_i32, 140_i32, 216_i32),
    );
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_eq!(result_12, expected_12);
    assert_eq!(result_21, expected_21);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication5() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1_i32, 0_i32, 3_i32, 0_i32),
        Quaternion::new(0_i32, 6_i32, 0_i32, 8_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(9_i32, 0_i32,  11_i32, 0_i32),
        Quaternion::new(0_i32, 14_i32, 0_i32,  16_i32),
    );
    let expected_12 = DualQuaternion::from_parts(
        Quaternion::new(-24_i32, 0_i32,  38_i32, 0_i32),
        Quaternion::new( 0_i32,  28_i32, 0_i32,  112_i32),
    );
    let expected_21 = DualQuaternion::from_parts(
        Quaternion::new(-24_i32, 0_i32,   38_i32, 0_i32),
        Quaternion::new( 0_i32,  108_i32, 0_i32,  64_i32),
    );
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_eq!(result_12, expected_12);
    assert_eq!(result_21, expected_21);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication6() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(0_i32, 2_i32, 0_i32, 4_i32),
        Quaternion::new(5_i32, 0_i32, 7_i32, 0_i32),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_i32,  10_i32, 0_i32,  12_i32),
        Quaternion::new(13_i32, 0_i32,  15_i32, 0_i32),
    );
    let expected_12 = DualQuaternion::from_parts(
        Quaternion::new(-68_i32, 0_i32,   16_i32, 0_i32),
        Quaternion::new( 0_i32,  100_i32, 0_i32,  72_i32),
    );
    let expected_21 = DualQuaternion::from_parts(
        Quaternion::new(-68_i32, 0_i32,  -16_i32, 0_i32),
        Quaternion::new( 0_i32,  52_i32,  0_i32,  152_i32),
    );
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_eq!(result_12, expected_12);
    assert_eq!(result_21, expected_21);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication7() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(1.5_f64,  -2_f64, 3.99_f64, 57_f64),
        Quaternion::new(9.02_f64,  0_f64, 17_f64,   2983_f64),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_f64,  10.383_f64,  9.083_f64,  12.09238_f64),
        Quaternion::new(13_f64, 2938420_f64, 15_f64,    -95_f64),
    );
    let expected_12 = DualQuaternion::from_parts(
        Quaternion::new(-704.7408300000001_f64,  -453.9079038_f64,   629.6402599999999_f64, -41.455600000000004_f64),
        Quaternion::new( 5845988.6694600005_f64,  4379574.58612_f64, 167520878.78766_f64,   -11723794.737732401_f64),
    );
    let expected_21 = DualQuaternion::from_parts(
        Quaternion::new(-704.7408300000001_f64,  485.05690379999993_f64, -602.3912599999999_f64, 77.73274_f64),
        Quaternion::new( 5845988.6694600005_f64, 4435820.7232_f64,       -167520566.19034_f64,   11725209.8842676_f64),
    );
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_relative_eq!(result_12, expected_12, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    assert_relative_eq!(result_21, expected_21, abs_diff_all <= 1e-10, relative_all <= 1e-10);
}

#[rustfmt::skip]
#[test]
fn test_dual_quaternion_multiplication8() {
    let qq1 = DualQuaternion::from_parts(
        Quaternion::new(15_f64, -2_f64, 4_f64, 57_f64),
        Quaternion::new(0_f64,   0_f64, 0_f64, 0_f64),
    );
    let qq2 = DualQuaternion::from_parts(
        Quaternion::new(0_f64, 0_f64,  0_f64, 0_f64),
        Quaternion::new(8_f64, 10_f64, 9_f64, 12_f64),
    );
    let expected_12 = DualQuaternion::from_parts(
        Quaternion::new( 0_f64,    0_f64,   0_f64,   0_f64),
        Quaternion::new(-580_f64, -331_f64, 761_f64, 578_f64),
    );
    let expected_21 = DualQuaternion::from_parts(
        Quaternion::new( 0_f64,    0_f64,   0_f64,   0_f64),
        Quaternion::new(-580_f64, 599_f64, -427_f64, 694_f64),
    );
    let result_12 = qq1 * qq2;
    let result_21 = qq2 * qq1;

    assert_eq!(result_12, expected_12);
    assert_eq!(result_21, expected_21);
}

#[test]
fn test_dual_quaternion_unit_real_real_norm() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!(unit_rs.real_norm(), 1_f64);
    assert_eq!(unit_rx.real_norm(), 1_f64);
    assert_eq!(unit_ry.real_norm(), 1_f64);
    assert_eq!(unit_rz.real_norm(), 1_f64);
}

#[test]
fn test_dual_quaternion_unit_dual_real_norm() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!(unit_ds.real_norm(), 0_f64);
    assert_eq!(unit_dx.real_norm(), 0_f64);
    assert_eq!(unit_dy.real_norm(), 0_f64);
    assert_eq!(unit_dz.real_norm(), 0_f64);
}

#[test]
fn test_dual_quaternion_unit_real_plus_unit_real_real_norm() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

    assert_eq!((unit_rs + unit_rs).real_norm(), 2_f64);
    assert_eq!((unit_rs + unit_rx).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rs + unit_ry).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rs + unit_rz).real_norm(), f64::sqrt(2_f64));

    assert_eq!((unit_rx + unit_rs).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rx + unit_rx).real_norm(), 2_f64);
    assert_eq!((unit_rx + unit_ry).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rx + unit_rz).real_norm(), f64::sqrt(2_f64));

    assert_eq!((unit_ry + unit_rs).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_ry + unit_rx).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_ry + unit_ry).real_norm(), 2_f64);
    assert_eq!((unit_ry + unit_rz).real_norm(), f64::sqrt(2_f64));

    assert_eq!((unit_rz + unit_rs).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rz + unit_rx).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rz + unit_ry).real_norm(), f64::sqrt(2_f64));
    assert_eq!((unit_rz + unit_rz).real_norm(), 2_f64);
}

#[test]
fn test_dual_quaternion_unit_real_plus_unit_dual_real_norm() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_rs + unit_ds).real_norm(), 1_f64);
    assert_eq!((unit_rs + unit_dx).real_norm(), 1_f64);
    assert_eq!((unit_rs + unit_dy).real_norm(), 1_f64);
    assert_eq!((unit_rs + unit_dz).real_norm(), 1_f64);

    assert_eq!((unit_rx + unit_ds).real_norm(), 1_f64);
    assert_eq!((unit_rx + unit_dx).real_norm(), 1_f64);
    assert_eq!((unit_rx + unit_dy).real_norm(), 1_f64);
    assert_eq!((unit_rx + unit_dz).real_norm(), 1_f64);

    assert_eq!((unit_ry + unit_ds).real_norm(), 1_f64);
    assert_eq!((unit_ry + unit_dx).real_norm(), 1_f64);
    assert_eq!((unit_ry + unit_dy).real_norm(), 1_f64);
    assert_eq!((unit_ry + unit_dz).real_norm(), 1_f64);

    assert_eq!((unit_rz + unit_ds).real_norm(), 1_f64);
    assert_eq!((unit_rz + unit_dx).real_norm(), 1_f64);
    assert_eq!((unit_rz + unit_dy).real_norm(), 1_f64);
    assert_eq!((unit_rz + unit_dz).real_norm(), 1_f64);
}

#[test]
fn test_dual_quaternion_unit_dual_plus_unit_real_real_norm() {
    let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_ds + unit_rs).real_norm(), 1_f64);
    assert_eq!((unit_ds + unit_rx).real_norm(), 1_f64);
    assert_eq!((unit_ds + unit_ry).real_norm(), 1_f64);
    assert_eq!((unit_ds + unit_rz).real_norm(), 1_f64);

    assert_eq!((unit_dx + unit_rs).real_norm(), 1_f64);
    assert_eq!((unit_dx + unit_rx).real_norm(), 1_f64);
    assert_eq!((unit_dx + unit_ry).real_norm(), 1_f64);
    assert_eq!((unit_dx + unit_rz).real_norm(), 1_f64);

    assert_eq!((unit_dy + unit_rs).real_norm(), 1_f64);
    assert_eq!((unit_dy + unit_rx).real_norm(), 1_f64);
    assert_eq!((unit_dy + unit_ry).real_norm(), 1_f64);
    assert_eq!((unit_dy + unit_rz).real_norm(), 1_f64);

    assert_eq!((unit_dz + unit_rs).real_norm(), 1_f64);
    assert_eq!((unit_dz + unit_rx).real_norm(), 1_f64);
    assert_eq!((unit_dz + unit_ry).real_norm(), 1_f64);
    assert_eq!((unit_dz + unit_rz).real_norm(), 1_f64);
}

#[test]
fn test_dual_quaternion_unit_dual_plus_unit_dual_real_norm() {
    let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

    assert_eq!((unit_ds + unit_ds).real_norm(), 0_f64);
    assert_eq!((unit_ds + unit_dx).real_norm(), 0_f64);
    assert_eq!((unit_ds + unit_dy).real_norm(), 0_f64);
    assert_eq!((unit_ds + unit_dz).real_norm(), 0_f64);

    assert_eq!((unit_dx + unit_ds).real_norm(), 0_f64);
    assert_eq!((unit_dx + unit_dx).real_norm(), 0_f64);
    assert_eq!((unit_dx + unit_dy).real_norm(), 0_f64);
    assert_eq!((unit_dx + unit_dz).real_norm(), 0_f64);

    assert_eq!((unit_dy + unit_ds).real_norm(), 0_f64);
    assert_eq!((unit_dy + unit_dx).real_norm(), 0_f64);
    assert_eq!((unit_dy + unit_dy).real_norm(), 0_f64);
    assert_eq!((unit_dy + unit_dz).real_norm(), 0_f64);

    assert_eq!((unit_dz + unit_ds).real_norm(), 0_f64);
    assert_eq!((unit_dz + unit_dx).real_norm(), 0_f64);
    assert_eq!((unit_dz + unit_dy).real_norm(), 0_f64);
    assert_eq!((unit_dz + unit_dz).real_norm(), 0_f64);
}
