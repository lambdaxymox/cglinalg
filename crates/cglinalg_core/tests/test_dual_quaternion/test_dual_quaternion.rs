use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Unit,
    Vector3,
};
use cglinalg_trigonometry::{Angle, Radians};

use approx_cmp::assert_relative_eq;

#[cfg(test)]
mod storage_tests {
    use super::*;

    #[test]
    fn test_dual_quaternion_index() {
        let qq = DualQuaternion::from_parts(
            Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
            Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
        );

        assert_eq!(qq[0], 1_i32);
        assert_eq!(qq[1], 2_i32);
        assert_eq!(qq[2], 3_i32);
        assert_eq!(qq[3], 4_i32);
        assert_eq!(qq[4], 5_i32);
        assert_eq!(qq[5], 6_i32);
        assert_eq!(qq[6], 7_i32);
        assert_eq!(qq[7], 8_i32);

        assert_eq!(&qq[0..0], &[]);
        assert_eq!(&qq[1..1], &[]);
        assert_eq!(&qq[2..2], &[]);
        assert_eq!(&qq[3..3], &[]);

        assert_eq!(&qq[0..1], &[1_i32]);
        assert_eq!(&qq[1..2], &[2_i32]);
        assert_eq!(&qq[2..3], &[3_i32]);
        assert_eq!(&qq[3..4], &[4_i32]);

        assert_eq!(&qq[0..2], &[1_i32, 2_i32]);
        assert_eq!(&qq[1..3], &[2_i32, 3_i32]);
        assert_eq!(&qq[2..4], &[3_i32, 4_i32]);
        assert_eq!(&qq[3..5], &[4_i32, 5_i32]);
        assert_eq!(&qq[4..6], &[5_i32, 6_i32]);
        assert_eq!(&qq[5..7], &[6_i32, 7_i32]);
        assert_eq!(&qq[6..8], &[7_i32, 8_i32]);

        assert_eq!(&qq[0..3], &[1_i32, 2_i32, 3_i32]);
        assert_eq!(&qq[1..4], &[2_i32, 3_i32, 4_i32]);
        assert_eq!(&qq[2..5], &[3_i32, 4_i32, 5_i32]);
        assert_eq!(&qq[3..6], &[4_i32, 5_i32, 6_i32]);
        assert_eq!(&qq[4..7], &[5_i32, 6_i32, 7_i32]);
        assert_eq!(&qq[5..8], &[6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[0..4], &[1_i32, 2_i32, 3_i32, 4_i32]);
        assert_eq!(&qq[1..5], &[2_i32, 3_i32, 4_i32, 5_i32]);
        assert_eq!(&qq[2..6], &[3_i32, 4_i32, 5_i32, 6_i32]);
        assert_eq!(&qq[3..7], &[4_i32, 5_i32, 6_i32, 7_i32]);
        assert_eq!(&qq[4..8], &[5_i32, 6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[0..5], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32]);
        assert_eq!(&qq[1..6], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32]);
        assert_eq!(&qq[2..7], &[3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
        assert_eq!(&qq[3..8], &[4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[0..6], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32]);
        assert_eq!(&qq[1..7], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
        assert_eq!(&qq[2..8], &[3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[0..7], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
        assert_eq!(&qq[1..8], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[0..8], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[0..], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
        assert_eq!(&qq[1..], &[2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
        assert_eq!(&qq[2..], &[3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
        assert_eq!(&qq[3..], &[4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
        assert_eq!(&qq[4..], &[5_i32, 6_i32, 7_i32, 8_i32]);
        assert_eq!(&qq[5..], &[6_i32, 7_i32, 8_i32]);
        assert_eq!(&qq[6..], &[7_i32, 8_i32]);
        assert_eq!(&qq[7..], &[8_i32]);
        assert_eq!(&qq[8..], &[]);

        assert_eq!(&qq[..0], &[]);
        assert_eq!(&qq[..1], &[1_i32]);
        assert_eq!(&qq[..2], &[1_i32, 2_i32]);
        assert_eq!(&qq[..3], &[1_i32, 2_i32, 3_i32]);
        assert_eq!(&qq[..4], &[1_i32, 2_i32, 3_i32, 4_i32]);
        assert_eq!(&qq[..5], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32]);
        assert_eq!(&qq[..6], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32]);
        assert_eq!(&qq[..7], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32]);
        assert_eq!(&qq[..8], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);

        assert_eq!(&qq[..], &[1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 7_i32, 8_i32]);
    }

    #[test]
    #[should_panic]
    fn test_dual_quaternion_index_out_of_bounds1() {
        let qq = DualQuaternion::from_parts(
            Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
            Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
        );

        assert_eq!(qq[8], qq[8]);
    }

    #[test]
    #[should_panic]
    fn test_dual_quaternion_index_out_of_bounds2() {
        let qq = DualQuaternion::from_parts(
            Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
            Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
        );

        assert_eq!(qq[usize::MAX], qq[usize::MAX]);
    }

    #[test]
    #[should_panic]
    fn test_dual_quaternion_index_out_of_bounds3() {
        let qq = DualQuaternion::from_parts(
            Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32),
            Quaternion::new(5_i32, 6_i32, 7_i32, 8_i32),
        );

        assert_eq!(&qq[9..], &qq[9..]);
    }
}

#[cfg(test)]
mod arithmetic_tests {
    use super::*;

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
            Quaternion::new(0_i32,   100_i32, 0_i32,  72_i32),
        );
        let expected_21 = DualQuaternion::from_parts(
            Quaternion::new(-68_i32, 0_i32,  -16_i32, 0_i32),
            Quaternion::new(0_i32,   52_i32,  0_i32,  152_i32),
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
}

#[cfg(test)]
mod real_norm_tests {
    use super::*;

    #[test]
    fn test_dual_quaternion_real_norm1() {
        let qq = DualQuaternion::from_parts(
            Quaternion::new(-8_f64, -27_f64, 59_f64, 51_f64),
            Quaternion::new(51_f64, 98_f64, -71_f64, 99_f64),
        );
        let expected = 82.91561976_f64;
        let result = qq.real_norm();

        assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

    #[test]
    fn test_dual_quaternion_real_norm2() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_rs * c).real_norm(), c);
        assert_eq!((unit_rx * c).real_norm(), c);
        assert_eq!((unit_ry * c).real_norm(), c);
        assert_eq!((unit_rz * c).real_norm(), c);

        assert_eq!((unit_ds * c).real_norm(), 0_f64);
        assert_eq!((unit_dx * c).real_norm(), 0_f64);
        assert_eq!((unit_dy * c).real_norm(), 0_f64);
        assert_eq!((unit_dz * c).real_norm(), 0_f64);

        assert_eq!((c * unit_rs).real_norm(), c);
        assert_eq!((c * unit_rx).real_norm(), c);
        assert_eq!((c * unit_ry).real_norm(), c);
        assert_eq!((c * unit_rz).real_norm(), c);

        assert_eq!((c * unit_ds).real_norm(), 0_f64);
        assert_eq!((c * unit_dx).real_norm(), 0_f64);
        assert_eq!((c * unit_dy).real_norm(), 0_f64);
        assert_eq!((c * unit_dz).real_norm(), 0_f64);
    }

    #[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm3() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_rs) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rx) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_ry) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rz) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_rs) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rx) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_ry) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rz) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_rs) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rx) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_ry) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rz) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_rs) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rx) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_ry) * c).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rz) * c).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_rs)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rx)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_ry)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rz)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_rs)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rx)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_ry)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rz)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_rs)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rx)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_ry)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rz)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_rs)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rx)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_ry)).real_norm(), f64::sqrt(2_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rz)).real_norm(), f64::sqrt(4_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

    #[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm4() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm(), f64::sqrt(1_f64 / 3_f64), abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

    #[test]
    fn test_dual_quaternion_real_norm5() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        // dual quaternion * constant
        assert_eq!(((unit_ds + unit_ds) * c).real_norm(), 0_f64);
        assert_eq!(((unit_ds + unit_dx) * c).real_norm(), 0_f64);
        assert_eq!(((unit_ds + unit_dy) * c).real_norm(), 0_f64);
        assert_eq!(((unit_ds + unit_dz) * c).real_norm(), 0_f64);

        assert_eq!(((unit_dx + unit_ds) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dx + unit_dx) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dx + unit_dy) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dx + unit_dz) * c).real_norm(), 0_f64);

        assert_eq!(((unit_dy + unit_ds) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dy + unit_dx) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dy + unit_dy) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dy + unit_dz) * c).real_norm(), 0_f64);

        assert_eq!(((unit_dz + unit_ds) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dz + unit_dx) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dz + unit_dy) * c).real_norm(), 0_f64);
        assert_eq!(((unit_dz + unit_dz) * c).real_norm(), 0_f64);

        // constant * dual quaternion
        assert_eq!((c * (unit_ds + unit_ds)).real_norm(), 0_f64);
        assert_eq!((c * (unit_ds + unit_dx)).real_norm(), 0_f64);
        assert_eq!((c * (unit_ds + unit_dy)).real_norm(), 0_f64);
        assert_eq!((c * (unit_ds + unit_dz)).real_norm(), 0_f64);

        assert_eq!((c * (unit_dx + unit_ds)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dx + unit_dx)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dx + unit_dy)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dx + unit_dz)).real_norm(), 0_f64);

        assert_eq!((c * (unit_dy + unit_ds)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dy + unit_dx)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dy + unit_dy)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dy + unit_dz)).real_norm(), 0_f64);

        assert_eq!((c * (unit_dz + unit_ds)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dz + unit_dx)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dz + unit_dy)).real_norm(), 0_f64);
        assert_eq!((c * (unit_dz + unit_dz)).real_norm(), 0_f64);
    }

    #[test]
    fn test_dual_quaternion_unit_real_real_norm_squared() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        assert_eq!(unit_rs.real_norm_squared(), 1_f64);
        assert_eq!(unit_rx.real_norm_squared(), 1_f64);
        assert_eq!(unit_ry.real_norm_squared(), 1_f64);
        assert_eq!(unit_rz.real_norm_squared(), 1_f64);
    }

    #[test]
    fn test_dual_quaternion_unit_dual_real_norm_squared() {
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!(unit_ds.real_norm_squared(), 0_f64);
        assert_eq!(unit_dx.real_norm_squared(), 0_f64);
        assert_eq!(unit_dy.real_norm_squared(), 0_f64);
        assert_eq!(unit_dz.real_norm_squared(), 0_f64);
    }

    #[test]
    fn test_dual_quaternion_unit_real_plus_unit_real_real_norm_squared() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        assert_eq!((unit_rs + unit_rs).real_norm_squared(), 4_f64);
        assert_eq!((unit_rs + unit_rx).real_norm_squared(), 2_f64);
        assert_eq!((unit_rs + unit_ry).real_norm_squared(), 2_f64);
        assert_eq!((unit_rs + unit_rz).real_norm_squared(), 2_f64);

        assert_eq!((unit_rx + unit_rs).real_norm_squared(), 2_f64);
        assert_eq!((unit_rx + unit_rx).real_norm_squared(), 4_f64);
        assert_eq!((unit_rx + unit_ry).real_norm_squared(), 2_f64);
        assert_eq!((unit_rx + unit_rz).real_norm_squared(), 2_f64);

        assert_eq!((unit_ry + unit_rs).real_norm_squared(), 2_f64);
        assert_eq!((unit_ry + unit_rx).real_norm_squared(), 2_f64);
        assert_eq!((unit_ry + unit_ry).real_norm_squared(), 4_f64);
        assert_eq!((unit_ry + unit_rz).real_norm_squared(), 2_f64);

        assert_eq!((unit_rz + unit_rs).real_norm_squared(), 2_f64);
        assert_eq!((unit_rz + unit_rx).real_norm_squared(), 2_f64);
        assert_eq!((unit_rz + unit_ry).real_norm_squared(), 2_f64);
        assert_eq!((unit_rz + unit_rz).real_norm_squared(), 4_f64);
    }

    #[test]
    fn test_dual_quaternion_unit_real_plus_unit_dual_real_norm_squared() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_rs + unit_ds).real_norm_squared(), 1_f64);
        assert_eq!((unit_rs + unit_dx).real_norm_squared(), 1_f64);
        assert_eq!((unit_rs + unit_dy).real_norm_squared(), 1_f64);
        assert_eq!((unit_rs + unit_dz).real_norm_squared(), 1_f64);

        assert_eq!((unit_rx + unit_ds).real_norm_squared(), 1_f64);
        assert_eq!((unit_rx + unit_dx).real_norm_squared(), 1_f64);
        assert_eq!((unit_rx + unit_dy).real_norm_squared(), 1_f64);
        assert_eq!((unit_rx + unit_dz).real_norm_squared(), 1_f64);

        assert_eq!((unit_ry + unit_ds).real_norm_squared(), 1_f64);
        assert_eq!((unit_ry + unit_dx).real_norm_squared(), 1_f64);
        assert_eq!((unit_ry + unit_dy).real_norm_squared(), 1_f64);
        assert_eq!((unit_ry + unit_dz).real_norm_squared(), 1_f64);

        assert_eq!((unit_rz + unit_ds).real_norm_squared(), 1_f64);
        assert_eq!((unit_rz + unit_dx).real_norm_squared(), 1_f64);
        assert_eq!((unit_rz + unit_dy).real_norm_squared(), 1_f64);
        assert_eq!((unit_rz + unit_dz).real_norm_squared(), 1_f64);
    }

    #[test]
    fn test_dual_quaternion_unit_dual_plus_unit_real_real_norm_squared() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_ds + unit_rs).real_norm_squared(), 1_f64);
        assert_eq!((unit_ds + unit_rx).real_norm_squared(), 1_f64);
        assert_eq!((unit_ds + unit_ry).real_norm_squared(), 1_f64);
        assert_eq!((unit_ds + unit_rz).real_norm_squared(), 1_f64);

        assert_eq!((unit_dx + unit_rs).real_norm_squared(), 1_f64);
        assert_eq!((unit_dx + unit_rx).real_norm_squared(), 1_f64);
        assert_eq!((unit_dx + unit_ry).real_norm_squared(), 1_f64);
        assert_eq!((unit_dx + unit_rz).real_norm_squared(), 1_f64);

        assert_eq!((unit_dy + unit_rs).real_norm_squared(), 1_f64);
        assert_eq!((unit_dy + unit_rx).real_norm_squared(), 1_f64);
        assert_eq!((unit_dy + unit_ry).real_norm_squared(), 1_f64);
        assert_eq!((unit_dy + unit_rz).real_norm_squared(), 1_f64);

        assert_eq!((unit_dz + unit_rs).real_norm_squared(), 1_f64);
        assert_eq!((unit_dz + unit_rx).real_norm_squared(), 1_f64);
        assert_eq!((unit_dz + unit_ry).real_norm_squared(), 1_f64);
        assert_eq!((unit_dz + unit_rz).real_norm_squared(), 1_f64);
    }

    #[test]
    fn test_dual_quaternion_unit_dual_plus_unit_dual_real_norm_squared() {
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_ds + unit_ds).real_norm_squared(), 0_f64);
        assert_eq!((unit_ds + unit_dx).real_norm_squared(), 0_f64);
        assert_eq!((unit_ds + unit_dy).real_norm_squared(), 0_f64);
        assert_eq!((unit_ds + unit_dz).real_norm_squared(), 0_f64);

        assert_eq!((unit_dx + unit_ds).real_norm_squared(), 0_f64);
        assert_eq!((unit_dx + unit_dx).real_norm_squared(), 0_f64);
        assert_eq!((unit_dx + unit_dy).real_norm_squared(), 0_f64);
        assert_eq!((unit_dx + unit_dz).real_norm_squared(), 0_f64);

        assert_eq!((unit_dy + unit_ds).real_norm_squared(), 0_f64);
        assert_eq!((unit_dy + unit_dx).real_norm_squared(), 0_f64);
        assert_eq!((unit_dy + unit_dy).real_norm_squared(), 0_f64);
        assert_eq!((unit_dy + unit_dz).real_norm_squared(), 0_f64);

        assert_eq!((unit_dz + unit_ds).real_norm_squared(), 0_f64);
        assert_eq!((unit_dz + unit_dx).real_norm_squared(), 0_f64);
        assert_eq!((unit_dz + unit_dy).real_norm_squared(), 0_f64);
        assert_eq!((unit_dz + unit_dz).real_norm_squared(), 0_f64);
    }

    #[test]
    fn test_dual_quaternion_real_norm_squared1() {
        let qq = DualQuaternion::from_parts(
            Quaternion::new(-8_i32, -27_i32, 59_i32, 51_i32),
            Quaternion::new(51_i32, 98_i32, -71_i32, 99_i32),
        );
        let expected = 6875_i32;
        let result = qq.real_norm_squared();

        assert_eq!(result, expected);
    }

    #[test]
    fn test_dual_quaternion_real_norm_squared2() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_rs * c).real_norm_squared(), c * c);
        assert_eq!((unit_rx * c).real_norm_squared(), c * c);
        assert_eq!((unit_ry * c).real_norm_squared(), c * c);
        assert_eq!((unit_rz * c).real_norm_squared(), c * c);

        assert_eq!((unit_ds * c).real_norm_squared(), 0_f64);
        assert_eq!((unit_dx * c).real_norm_squared(), 0_f64);
        assert_eq!((unit_dy * c).real_norm_squared(), 0_f64);
        assert_eq!((unit_dz * c).real_norm_squared(), 0_f64);

        assert_eq!((c * unit_rs).real_norm_squared(), c * c);
        assert_eq!((c * unit_rx).real_norm_squared(), c * c);
        assert_eq!((c * unit_ry).real_norm_squared(), c * c);
        assert_eq!((c * unit_rz).real_norm_squared(), c * c);

        assert_eq!((c * unit_ds).real_norm_squared(), 0_f64);
        assert_eq!((c * unit_dx).real_norm_squared(), 0_f64);
        assert_eq!((c * unit_dy).real_norm_squared(), 0_f64);
        assert_eq!((c * unit_dz).real_norm_squared(), 0_f64);
    }

    #[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm_squared3() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_rs) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rx) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_ry) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_rz) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_rs) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rx) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_ry) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_rz) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_rs) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rx) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_ry) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_rz) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_rs) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rx) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_ry) * c).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_rz) * c).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_rs)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rx)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_ry)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_rz)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_rs)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rx)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_ry)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_rz)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_rs)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rx)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_ry)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_rz)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_rs)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rx)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_ry)).real_norm_squared(), 2_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_rz)).real_norm_squared(), 4_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

    #[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_real_norm_squared4() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        // dual quaternion * constant
        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rs + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rs + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rx + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rx + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ry + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ry + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_rz + unit_ds) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dy) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_rz + unit_dz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_ds + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_ds + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dx + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dx + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dy + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dy + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!(((unit_dz + unit_rs) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rx) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_ry) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!(((unit_dz + unit_rz) * c).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        // constant * dual quaternion
        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rs + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rs + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rx + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rx + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ry + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ry + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_rz + unit_ds)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dy)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_rz + unit_dz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_ds + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_ds + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dx + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dx + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dy + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dy + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((c * (unit_dz + unit_rs)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rx)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_ry)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((c * (unit_dz + unit_rz)).real_norm_squared(), 1_f64 / 3_f64, abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

    #[test]
    fn test_dual_quaternion_real_norm_squared5() {
        let c = 1_f64 / f64::sqrt(3_f64);
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        // dual quaternion * constant
        assert_eq!(((unit_ds + unit_ds) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_ds + unit_dx) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_ds + unit_dy) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_ds + unit_dz) * c).real_norm_squared(), 0_f64);

        assert_eq!(((unit_dx + unit_ds) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dx + unit_dx) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dx + unit_dy) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dx + unit_dz) * c).real_norm_squared(), 0_f64);

        assert_eq!(((unit_dy + unit_ds) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dy + unit_dx) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dy + unit_dy) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dy + unit_dz) * c).real_norm_squared(), 0_f64);

        assert_eq!(((unit_dz + unit_ds) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dz + unit_dx) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dz + unit_dy) * c).real_norm_squared(), 0_f64);
        assert_eq!(((unit_dz + unit_dz) * c).real_norm_squared(), 0_f64);

        // constant * dual quaternion
        assert_eq!((c * (unit_ds + unit_ds)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_ds + unit_dx)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_ds + unit_dy)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_ds + unit_dz)).real_norm_squared(), 0_f64);

        assert_eq!((c * (unit_dx + unit_ds)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dx + unit_dx)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dx + unit_dy)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dx + unit_dz)).real_norm_squared(), 0_f64);

        assert_eq!((c * (unit_dy + unit_ds)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dy + unit_dx)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dy + unit_dy)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dy + unit_dz)).real_norm_squared(), 0_f64);

        assert_eq!((c * (unit_dz + unit_ds)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dz + unit_dx)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dz + unit_dy)).real_norm_squared(), 0_f64);
        assert_eq!((c * (unit_dz + unit_dz)).real_norm_squared(), 0_f64);
    }
}

#[cfg(test)]
mod normalization_tests {
    use super::*;

    #[test]
    fn test_dual_quaternion_normalize1() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        assert_eq!(unit_rs.normalize(), unit_rs);
        assert_eq!(unit_rx.normalize(), unit_rx);
        assert_eq!(unit_ry.normalize(), unit_ry);
        assert_eq!(unit_rz.normalize(), unit_rz);
    }

    #[rustfmt::skip]
    #[test]
        fn test_dual_quaternion_normalize2() {
        let c = f64::sqrt(1_f64 / 2_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        assert_relative_eq!((unit_rs + unit_rs).normalize(), unit_rs,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rs + unit_rx).normalize(), unit_rs * c + unit_rx * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rs + unit_ry).normalize(), unit_rs * c + unit_ry * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rs + unit_rz).normalize(), unit_rs * c + unit_rz * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((unit_rx + unit_rs).normalize(), unit_rx * c + unit_rs * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rx + unit_rx).normalize(), unit_rx,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rx + unit_ry).normalize(), unit_rx * c + unit_ry * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rx + unit_rz).normalize(), unit_rx * c + unit_rz * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((unit_ry + unit_rs).normalize(), unit_ry * c + unit_rs * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_ry + unit_rx).normalize(), unit_ry * c + unit_rx * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_ry + unit_ry).normalize(), unit_ry,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_ry + unit_rz).normalize(), unit_ry * c + unit_rz * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);

        assert_relative_eq!((unit_rz + unit_rs).normalize(), unit_rz * c + unit_rs * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rz + unit_rx).normalize(), unit_rz * c + unit_rx * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rz + unit_ry).normalize(), unit_rz * c + unit_ry * c, abs_diff_all <= 1e-10, relative_all <= 1e-10);
        assert_relative_eq!((unit_rz + unit_rz).normalize(), unit_rz,                   abs_diff_all <= 1e-10, relative_all <= 1e-10);
    }

    #[test]
    fn test_dual_quaternion_normalize3() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_rs + unit_ds).normalize(), unit_rs + unit_ds);
        assert_eq!((unit_rs + unit_dx).normalize(), unit_rs + unit_dx);
        assert_eq!((unit_rs + unit_dy).normalize(), unit_rs + unit_dy);
        assert_eq!((unit_rs + unit_dz).normalize(), unit_rs + unit_dz);

        assert_eq!((unit_rx + unit_ds).normalize(), unit_rx + unit_ds);
        assert_eq!((unit_rx + unit_dx).normalize(), unit_rx + unit_dx);
        assert_eq!((unit_rx + unit_dy).normalize(), unit_rx + unit_dy);
        assert_eq!((unit_rx + unit_dz).normalize(), unit_rx + unit_dz);

        assert_eq!((unit_ry + unit_ds).normalize(), unit_ry + unit_ds);
        assert_eq!((unit_ry + unit_dx).normalize(), unit_ry + unit_dx);
        assert_eq!((unit_ry + unit_dy).normalize(), unit_ry + unit_dy);
        assert_eq!((unit_ry + unit_dz).normalize(), unit_ry + unit_dz);

        assert_eq!((unit_rz + unit_ds).normalize(), unit_rz + unit_ds);
        assert_eq!((unit_rz + unit_dx).normalize(), unit_rz + unit_dx);
        assert_eq!((unit_rz + unit_dy).normalize(), unit_rz + unit_dy);
        assert_eq!((unit_rz + unit_dz).normalize(), unit_rz + unit_dz);

        assert_eq!((unit_ds + unit_rs).normalize(), unit_ds + unit_rs);
        assert_eq!((unit_ds + unit_rx).normalize(), unit_ds + unit_rx);
        assert_eq!((unit_ds + unit_ry).normalize(), unit_ds + unit_ry);
        assert_eq!((unit_ds + unit_rz).normalize(), unit_ds + unit_rz);

        assert_eq!((unit_dx + unit_rs).normalize(), unit_dx + unit_rs);
        assert_eq!((unit_dx + unit_rx).normalize(), unit_dx + unit_rx);
        assert_eq!((unit_dx + unit_ry).normalize(), unit_dx + unit_ry);
        assert_eq!((unit_dx + unit_rz).normalize(), unit_dx + unit_rz);

        assert_eq!((unit_dy + unit_rs).normalize(), unit_dy + unit_rs);
        assert_eq!((unit_dy + unit_rx).normalize(), unit_dy + unit_rx);
        assert_eq!((unit_dy + unit_ry).normalize(), unit_dy + unit_ry);
        assert_eq!((unit_dy + unit_rz).normalize(), unit_dy + unit_rz);

        assert_eq!((unit_dz + unit_rs).normalize(), unit_dz + unit_rs);
        assert_eq!((unit_dz + unit_rx).normalize(), unit_dz + unit_rx);
        assert_eq!((unit_dz + unit_ry).normalize(), unit_dz + unit_ry);
        assert_eq!((unit_dz + unit_rz).normalize(), unit_dz + unit_rz);
    }

    #[test]
    fn test_dual_quaternion_try_normalize1() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        assert_eq!(unit_rs.try_normalize(<f64>::EPSILON), Some(unit_rs));
        assert_eq!(unit_rx.try_normalize(<f64>::EPSILON), Some(unit_rx));
        assert_eq!(unit_ry.try_normalize(<f64>::EPSILON), Some(unit_ry));
        assert_eq!(unit_rz.try_normalize(<f64>::EPSILON), Some(unit_rz));
    }

    #[test]
    fn test_dual_quaternion_try_normalize2() {
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!(unit_ds.try_normalize(<f64>::EPSILON), None);
        assert_eq!(unit_dx.try_normalize(<f64>::EPSILON), None);
        assert_eq!(unit_dy.try_normalize(<f64>::EPSILON), None);
        assert_eq!(unit_dz.try_normalize(<f64>::EPSILON), None);
    }

    #[test]
    fn test_dual_quaternion_try_normalize3() {
        #[track_caller]
        fn check_apply(lhs: DualQuaternion<f64>, rhs: DualQuaternion<f64>) {
            assert_relative_eq!(lhs, rhs, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
        }

        let c = f64::sqrt(1_f64 / 2_f64);
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();

        check_apply((unit_rs + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_rs);
        check_apply((unit_rs + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_rs * c + unit_rx * c);
        check_apply((unit_rs + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_rs * c + unit_ry * c);
        check_apply((unit_rs + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_rs * c + unit_rz * c);

        check_apply((unit_rx + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_rx * c + unit_rs * c);
        check_apply((unit_rx + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_rx);
        check_apply((unit_rx + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_rx * c + unit_ry * c);
        check_apply((unit_rx + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_rx * c + unit_rz * c);

        check_apply((unit_ry + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_ry * c + unit_rs * c);
        check_apply((unit_ry + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_ry * c + unit_rx * c);
        check_apply((unit_ry + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_ry);
        check_apply((unit_ry + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_ry * c + unit_rz * c);

        check_apply((unit_rz + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_rz * c + unit_rs * c);
        check_apply((unit_rz + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_rz * c + unit_rx * c);
        check_apply((unit_rz + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_rz * c + unit_ry * c);
        check_apply((unit_rz + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_rz);
    }

    #[test]
    fn test_dual_quaternion_try_normalize4() {
        let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
        let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
        let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
        let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_rs + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_ds);
        assert_eq!((unit_rs + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_dx);
        assert_eq!((unit_rs + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_dy);
        assert_eq!((unit_rs + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_rs + unit_dz);

        assert_eq!((unit_rx + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_ds);
        assert_eq!((unit_rx + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_dx);
        assert_eq!((unit_rx + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_dy);
        assert_eq!((unit_rx + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_rx + unit_dz);

        assert_eq!((unit_ry + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_ds);
        assert_eq!((unit_ry + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_dx);
        assert_eq!((unit_ry + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_dy);
        assert_eq!((unit_ry + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_ry + unit_dz);

        assert_eq!((unit_rz + unit_ds).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_ds);
        assert_eq!((unit_rz + unit_dx).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_dx);
        assert_eq!((unit_rz + unit_dy).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_dy);
        assert_eq!((unit_rz + unit_dz).try_normalize(<f64>::EPSILON).unwrap(), unit_rz + unit_dz);

        assert_eq!((unit_ds + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_rs);
        assert_eq!((unit_ds + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_rx);
        assert_eq!((unit_ds + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_ry);
        assert_eq!((unit_ds + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_ds + unit_rz);

        assert_eq!((unit_dx + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_rs);
        assert_eq!((unit_dx + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_rx);
        assert_eq!((unit_dx + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_ry);
        assert_eq!((unit_dx + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_dx + unit_rz);

        assert_eq!((unit_dy + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_rs);
        assert_eq!((unit_dy + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_rx);
        assert_eq!((unit_dy + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_ry);
        assert_eq!((unit_dy + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_dy + unit_rz);

        assert_eq!((unit_dz + unit_rs).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_rs);
        assert_eq!((unit_dz + unit_rx).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_rx);
        assert_eq!((unit_dz + unit_ry).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_ry);
        assert_eq!((unit_dz + unit_rz).try_normalize(<f64>::EPSILON).unwrap(), unit_dz + unit_rz);
    }

    #[test]
    fn test_dual_quaternion_try_normalize5() {
        let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
        let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
        let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
        let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();

        assert_eq!((unit_ds + unit_ds).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_ds + unit_dx).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_ds + unit_dy).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_ds + unit_dz).try_normalize(<f64>::EPSILON), None);

        assert_eq!((unit_dx + unit_ds).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dx + unit_dx).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dx + unit_dy).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dx + unit_dz).try_normalize(<f64>::EPSILON), None);

        assert_eq!((unit_dy + unit_ds).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dy + unit_dx).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dy + unit_dy).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dy + unit_dz).try_normalize(<f64>::EPSILON), None);

        assert_eq!((unit_dz + unit_ds).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dz + unit_dx).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dz + unit_dy).try_normalize(<f64>::EPSILON), None);
        assert_eq!((unit_dz + unit_dz).try_normalize(<f64>::EPSILON), None);
    }
}

#[cfg(test)]
mod conjugation_tests {
    use super::*;

    #[test]
    fn test_conjugate_star() {
        let dual_quaternion = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
            Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
        );
        let expected = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(2_i32, -3_i32, -4_i32)),
            Quaternion::from_parts(-5_i32, Vector3::new(-6_i32, 7_i32, 8_i32)),
        );
        let result = dual_quaternion.conjugate_star();

        assert_eq!(result, expected);
    }

    #[test]
    fn test_conjugate_bar() {
        let dual_quaternion = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
            Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
        );
        let expected = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
            Quaternion::from_parts(5_i32, Vector3::new(-6_i32, 7_i32, 8_i32)),
        );
        let result = dual_quaternion.conjugate_bar();

        assert_eq!(result, expected);
    }

    #[test]
    fn test_conjugate_cross() {
        let dual_quaternion = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
            Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
        );
        let expected = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(2_i32, -3_i32, -4_i32)),
            Quaternion::from_parts(5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
        );
        let result = dual_quaternion.conjugate_cross();

        assert_eq!(result, expected);
    }

    #[test]
    fn test_conjugate_cross_equals_conjugate_bar_conjugate_star() {
        let dual_quaternion = DualQuaternion::from_parts(
            Quaternion::from_parts(1_i32, Vector3::new(-2_i32, 3_i32, 4_i32)),
            Quaternion::from_parts(-5_i32, Vector3::new(6_i32, -7_i32, -8_i32)),
        );
        let expected = dual_quaternion.conjugate_star().conjugate_bar();
        let result = dual_quaternion.conjugate_cross();

        assert_eq!(result, expected);
    }
}

#[cfg(test)]
mod representation_tests {
    use super::*;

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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_z());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_y());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_x());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_z());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_y());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_x());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_z());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_y());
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
        let axis: Unit<Vector3<f64>> = -Unit::from_value(Vector3::unit_x());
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
}

#[cfg(test)]
mod rotation_application_tests {
    use super::*;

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

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
        );

        check_apply(rotation, Vector3::new( 1_f64,  0_f64, -1_f64), Vector3::new( 0_f64,  1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64,  1_f64, -1_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new( 1_f64,  0_f64, -1_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
        );

        check_apply(rotation, Vector3::new( 1_f64,  0_f64, 1_f64), Vector3::new( 0_f64,  1_f64, 1_f64));
        check_apply(rotation, Vector3::new( 0_f64,  1_f64, 1_f64), Vector3::new(-1_f64,  0_f64, 1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64, 1_f64), Vector3::new( 0_f64, -1_f64, 1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64, 1_f64), Vector3::new( 1_f64,  0_f64, 1_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
        );
        check_apply(rotation,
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

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
        );

        check_apply(rotation, Vector3::new( 1_f64,  0_f64, -1_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new( 0_f64,  1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64,  1_f64, -1_f64), Vector3::new( 1_f64,  0_f64, -1_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
        );

        check_apply(rotation, Vector3::new( 1_f64,  0_f64, 1_f64), Vector3::new( 0_f64, -1_f64, 1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64, 1_f64), Vector3::new(-1_f64,  0_f64, 1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64, 1_f64), Vector3::new( 0_f64,  1_f64, 1_f64));
        check_apply(rotation, Vector3::new( 0_f64,  1_f64, 1_f64), Vector3::new( 1_f64,  0_f64, 1_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
        );
        check_apply(rotation,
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

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new( 1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
        check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64,  1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64,  1_f64), Vector3::new( 1_f64, -1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new( 1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64, 1_f64, -1_f64), Vector3::new(-1_f64, 1_f64,  0_f64));
        check_apply(rotation, Vector3::new(-1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64,  1_f64));
        check_apply(rotation, Vector3::new( 0_f64, 1_f64,  1_f64), Vector3::new( 1_f64, 1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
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

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, 1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new( 1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64,  1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64,  1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
        check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new( 1_f64, -1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, 1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, 1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new( 1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64,  1_f64));
        check_apply(rotation, Vector3::new( 0_f64, 1_f64,  1_f64), Vector3::new(-1_f64, 1_f64,  0_f64));
        check_apply(rotation, Vector3::new(-1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 1_f64, -1_f64));
        check_apply(rotation, Vector3::new( 0_f64, 1_f64, -1_f64), Vector3::new( 1_f64, 1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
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

        check_apply(rotation,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new(-1_f64,  1_f64,  0_f64), Vector3::new(-1_f64,  0_f64,  1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64,  1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
        check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new(-1_f64,  1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new(1_f64,  1_f64,  0_f64), Vector3::new(1_f64,  0_f64,  1_f64));
        check_apply(rotation, Vector3::new(1_f64,  0_f64,  1_f64), Vector3::new(1_f64, -1_f64,  0_f64));
        check_apply(rotation, Vector3::new(1_f64, -1_f64,  0_f64), Vector3::new(1_f64,  0_f64, -1_f64));
        check_apply(rotation, Vector3::new(1_f64,  0_f64, -1_f64), Vector3::new(1_f64,  1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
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

        check_apply(rotation,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,   1_f64 / 2_f64           ),
            Vector3::new( 0_f64,  1_f64 / 2_f64,             -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new(-1_f64,  1_f64,  0_f64), Vector3::new(-1_f64,  0_f64, -1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new(-1_f64, -1_f64,  0_f64));
        check_apply(rotation, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new(-1_f64,  0_f64,  1_f64));
        check_apply(rotation, Vector3::new(-1_f64,  0_f64,  1_f64), Vector3::new(-1_f64,  1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(rotation, Vector3::new(1_f64,  1_f64,  0_f64), Vector3::new(1_f64,  0_f64, -1_f64));
        check_apply(rotation, Vector3::new(1_f64,  0_f64, -1_f64), Vector3::new(1_f64, -1_f64,  0_f64));
        check_apply(rotation, Vector3::new(1_f64, -1_f64,  0_f64), Vector3::new(1_f64,  0_f64,  1_f64));
        check_apply(rotation, Vector3::new(1_f64,  0_f64,  1_f64), Vector3::new(1_f64,  1_f64,  0_f64));

        check_apply(rotation,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(rotation,
            Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(rotation,
            Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );
    }
}

#[cfg(test)]
mod rotation_translation_application_tests {
    use super::*;

    #[rustfmt::skip]
    #[test]
    fn test_rotation_translation_applied_to_points1() {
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
        let translation = 4_f64 * axis.into_inner();
        let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

        check_apply(screw, Vector3::new( 1_f64,  0_f64, 0_f64), Vector3::new( 0_f64,  1_f64, 4_f64));
        check_apply(screw, Vector3::new( 0_f64,  1_f64, 0_f64), Vector3::new(-1_f64,  0_f64, 4_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, 0_f64), Vector3::new( 0_f64, -1_f64, 4_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, 0_f64), Vector3::new( 1_f64,  0_f64, 4_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 4_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 4_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 4_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 4_f64),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            0_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 4_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 0_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            4_f64),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            0_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 4_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 0_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            4_f64),
        );

        check_apply(screw, Vector3::new( 1_f64,  0_f64, -1_f64), Vector3::new( 0_f64,  1_f64, 3_f64));
        check_apply(screw, Vector3::new( 0_f64,  1_f64, -1_f64), Vector3::new(-1_f64,  0_f64, 3_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new( 0_f64, -1_f64, 3_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new( 1_f64,  0_f64, 3_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64),  3_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  3_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  3_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64),  3_f64),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64,  3_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,             3_f64),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64,  3_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,             3_f64),
        );

        check_apply(screw, Vector3::new( 1_f64,  0_f64, 1_f64), Vector3::new( 0_f64,  1_f64, 5_f64));
        check_apply(screw, Vector3::new( 0_f64,  1_f64, 1_f64), Vector3::new(-1_f64,  0_f64, 5_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, 1_f64), Vector3::new( 0_f64, -1_f64, 5_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, 1_f64), Vector3::new( 1_f64,  0_f64, 5_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 5_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 5_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 5_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), 1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), 5_f64),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 5_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, 1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            5_f64),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 5_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, 1_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            5_f64),
        );
    }

    #[rustfmt::skip]
    #[test]
    fn test_rotation_translation_applied_to_points2() {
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
        let translation = 4_f64 * axis.into_inner();
        let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

        check_apply(screw, Vector3::new( 1_f64,  0_f64, 0_f64), Vector3::new( 0_f64, -1_f64, -4_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, 0_f64), Vector3::new(-1_f64,  0_f64, -4_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, 0_f64), Vector3::new( 0_f64,  1_f64, -4_f64));
        check_apply(screw, Vector3::new( 0_f64,  1_f64, 0_f64), Vector3::new( 1_f64,  0_f64, -4_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64),  0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -4_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -4_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  0_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -4_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64),  0_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -4_f64),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,             0_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -4_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64,  0_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -4_f64),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,             0_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -4_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64,  0_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -4_f64),
        );

        check_apply(screw, Vector3::new( 1_f64,  0_f64, -1_f64), Vector3::new( 0_f64, -1_f64, -5_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new(-1_f64,  0_f64, -5_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new( 0_f64,  1_f64, -5_f64));
        check_apply(screw, Vector3::new( 0_f64,  1_f64, -1_f64), Vector3::new( 1_f64,  0_f64, -5_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -5_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -5_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -5_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -5_f64),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -5_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -5_f64),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -5_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -1_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -5_f64),
        );

        check_apply(screw, Vector3::new( 1_f64,  0_f64, 1_f64), Vector3::new( 0_f64, -1_f64, -3_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, 1_f64), Vector3::new(-1_f64,  0_f64, -3_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, 1_f64), Vector3::new( 0_f64,  1_f64, -3_f64));
        check_apply(screw, Vector3::new( 0_f64,  1_f64, 1_f64), Vector3::new( 1_f64,  0_f64, -3_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64),  1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -3_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64), -3_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64),  1_f64),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -3_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64),  1_f64),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64), -3_f64),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,             1_f64),
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64, -3_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64,  1_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,            -3_f64),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64,             1_f64),
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64, -3_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64,  1_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64,            -3_f64),
        );
    }

    #[rustfmt::skip]
    #[test]
    fn test_rotation_translation_applied_to_points3() {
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
        let translation = 4_f64 * axis.into_inner();
        let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

        check_apply(screw, Vector3::new( 1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, 4_f64, -1_f64));
        check_apply(screw, Vector3::new( 0_f64, 0_f64, -1_f64), Vector3::new(-1_f64, 4_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, 4_f64,  1_f64));
        check_apply(screw, Vector3::new( 0_f64, 0_f64,  1_f64), Vector3::new( 1_f64, 4_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 4_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 4_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 4_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 0_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 4_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 0_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            4_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            0_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 4_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 0_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            4_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,            0_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 4_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new( 1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, 3_f64, -1_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new(-1_f64, 3_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, 3_f64,  1_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64,  1_f64), Vector3::new( 1_f64, 3_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  3_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  3_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  3_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  3_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,             3_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64,  3_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,             3_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  3_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new( 1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 5_f64, -1_f64));
        check_apply(screw, Vector3::new( 0_f64, 1_f64, -1_f64), Vector3::new(-1_f64, 5_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, 5_f64,  1_f64));
        check_apply(screw, Vector3::new( 0_f64, 1_f64,  1_f64), Vector3::new( 1_f64, 5_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 5_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 5_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 5_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), 1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), 5_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 1_f64,  1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            5_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 5_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, 1_f64, -1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            5_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,            1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, 5_f64,  1_f64 / 2_f64           ),
        );
    }

    #[rustfmt::skip]
    #[test]
    fn test_rotation_translation_applied_to_points4() {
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
        let translation = 4_f64 * axis.into_inner();
        let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

        check_apply(screw, Vector3::new( 1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, -4_f64,  1_f64));
        check_apply(screw, Vector3::new( 0_f64, 0_f64,  1_f64), Vector3::new(-1_f64, -4_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, 0_f64,  0_f64), Vector3::new( 0_f64, -4_f64, -1_f64));
        check_apply(screw, Vector3::new( 0_f64, 0_f64, -1_f64), Vector3::new( 1_f64, -4_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  0_f64, 1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -4_f64, 1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  0_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -4_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -4_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  0_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -4_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  0_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            -4_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             0_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -4_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64,  0_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            -4_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,             0_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -4_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new( 1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -5_f64,  1_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64,  1_f64), Vector3::new(-1_f64, -5_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new( 0_f64, -5_f64, -1_f64));
        check_apply(screw, Vector3::new( 0_f64, -1_f64, -1_f64), Vector3::new( 1_f64, -5_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, 1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -5_f64, 1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -5_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -5_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -5_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -1_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            -5_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,            -1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -5_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -1_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            -5_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,            -1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -5_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new( 1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, -3_f64,  1_f64));
        check_apply(screw, Vector3::new( 0_f64, 1_f64,  1_f64), Vector3::new(-1_f64, -3_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, 1_f64,  0_f64), Vector3::new( 0_f64, -3_f64, -1_f64));
        check_apply(screw, Vector3::new( 0_f64, 1_f64, -1_f64), Vector3::new( 1_f64, -3_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -3_f64,  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64,  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-1_f64 / f64::sqrt(2_f64), -3_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / f64::sqrt(2_f64),  1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -3_f64, -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / f64::sqrt(2_f64),  1_f64, -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 1_f64 / f64::sqrt(2_f64), -3_f64,  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( f64::sqrt(3_f64) / 2_f64,  1_f64,  1_f64 / 2_f64           ),
            Vector3::new(-1_f64 / 2_f64,            -3_f64,  f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64 / 2_f64,             1_f64,  f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-f64::sqrt(3_f64) / 2_f64, -3_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-f64::sqrt(3_f64) / 2_f64,  1_f64, -1_f64 / 2_f64           ),
            Vector3::new( 1_f64 / 2_f64,            -3_f64, -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64 / 2_f64,             1_f64, -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( f64::sqrt(3_f64) / 2_f64, -3_f64,  1_f64 / 2_f64           ),
        );
    }

    #[rustfmt::skip]
    #[test]
    fn test_rotation_translation_applied_to_points5() {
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
        let translation = 4_f64 * axis.into_inner();
        let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

        check_apply(screw, Vector3::new(0_f64,  1_f64,  0_f64), Vector3::new(4_f64,  0_f64,  1_f64));
        check_apply(screw, Vector3::new(0_f64,  0_f64,  1_f64), Vector3::new(4_f64, -1_f64,  0_f64));
        check_apply(screw, Vector3::new(0_f64, -1_f64,  0_f64), Vector3::new(4_f64,  0_f64, -1_f64));
        check_apply(screw, Vector3::new(0_f64,  0_f64, -1_f64), Vector3::new(4_f64,  1_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 4_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 4_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 4_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 4_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new( 4_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 4_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 4_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 4_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new(-1_f64,  1_f64,  0_f64), Vector3::new(3_f64,  0_f64,  1_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64,  1_f64), Vector3::new(3_f64, -1_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new(3_f64,  0_f64, -1_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new(3_f64,  1_f64,  0_f64));

        check_apply(screw,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 3_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 3_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 3_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 3_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new( 3_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 3_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 3_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 3_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new(1_f64,  1_f64,  0_f64), Vector3::new(5_f64,  0_f64,  1_f64));
        check_apply(screw, Vector3::new(1_f64,  0_f64,  1_f64), Vector3::new(5_f64, -1_f64,  0_f64));
        check_apply(screw, Vector3::new(1_f64, -1_f64,  0_f64), Vector3::new(5_f64,  0_f64, -1_f64));
        check_apply(screw, Vector3::new(1_f64,  0_f64, -1_f64), Vector3::new(5_f64,  1_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 5_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 5_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 5_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new( 5_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new( 5_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 5_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new( 5_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new( 5_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );
    }

    #[rustfmt::skip]
    #[test]
    fn test_rotation_translation_applied_to_points6() {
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
        let translation = 4_f64 * axis.into_inner();
        let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);

        check_apply(screw, Vector3::new(0_f64,  1_f64,  0_f64), Vector3::new(-4_f64,  0_f64, -1_f64));
        check_apply(screw, Vector3::new(0_f64,  0_f64, -1_f64), Vector3::new(-4_f64, -1_f64,  0_f64));
        check_apply(screw, Vector3::new(0_f64, -1_f64,  0_f64), Vector3::new(-4_f64,  0_f64,  1_f64));
        check_apply(screw, Vector3::new(0_f64,  0_f64,  1_f64), Vector3::new(-4_f64,  1_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-4_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 0_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-4_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-4_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-4_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( 0_f64,  f64::sqrt(3_f64) / 2_f64,   1_f64 / 2_f64           ),
            Vector3::new(-4_f64,  1_f64 / 2_f64,             -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 0_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-4_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new(-4_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 0_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-4_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new(-1_f64,  1_f64,  0_f64), Vector3::new(-5_f64,  0_f64, -1_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64, -1_f64), Vector3::new(-5_f64, -1_f64,  0_f64));
        check_apply(screw, Vector3::new(-1_f64, -1_f64,  0_f64), Vector3::new(-5_f64,  0_f64,  1_f64));
        check_apply(screw, Vector3::new(-1_f64,  0_f64,  1_f64), Vector3::new(-5_f64,  1_f64,  0_f64));

        check_apply(screw,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-5_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-5_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-5_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-5_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new(-1_f64,  f64::sqrt(3_f64) / 2_f64,   1_f64 / 2_f64           ),
            Vector3::new(-5_f64,  1_f64 / 2_f64,             -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-5_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new(-5_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new(-1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-5_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );

        check_apply(screw, Vector3::new(1_f64,  1_f64,  0_f64), Vector3::new(-3_f64,  0_f64, -1_f64));
        check_apply(screw, Vector3::new(1_f64,  0_f64, -1_f64), Vector3::new(-3_f64, -1_f64,  0_f64));
        check_apply(screw, Vector3::new(1_f64, -1_f64,  0_f64), Vector3::new(-3_f64,  0_f64,  1_f64));
        check_apply(screw, Vector3::new(1_f64,  0_f64,  1_f64), Vector3::new(-3_f64,  1_f64,  0_f64));

        check_apply(screw,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-3_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64,  1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-3_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64), -1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-3_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
            Vector3::new(-3_f64,  1_f64 / f64::sqrt(2_f64),  1_f64 / f64::sqrt(2_f64)),
        );

        check_apply(screw,
            Vector3::new( 1_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
            Vector3::new(-3_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64,  1_f64 / 2_f64,            -f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-3_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -f64::sqrt(3_f64) / 2_f64, -1_f64 / 2_f64           ),
            Vector3::new(-3_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
        );
        check_apply(screw,
            Vector3::new( 1_f64, -1_f64 / 2_f64,             f64::sqrt(3_f64) / 2_f64),
            Vector3::new(-3_f64,  f64::sqrt(3_f64) / 2_f64,  1_f64 / 2_f64           ),
        );
    }
}

#[cfg(test)]
mod lerp_tests {
    use super::*;

    #[test]
    fn test_dual_quaternion_lerp_interpolation1() {
        let qq1 = DualQuaternion::from_parts(
            Quaternion::new(1_f64, 1_f64, 1_f64, 1_f64),
            Quaternion::new(2_f64, 3_f64, 4_f64, 5_f64),
        );
        let qq2 = DualQuaternion::from_parts(
            Quaternion::new(2_f64, 2_f64, 2_f64, 2_f64),
            Quaternion::new(4_f64, 6_f64, 8_f64, 10_f64),
        );
        let expected_0_50 = DualQuaternion::from_parts(
            Quaternion::new(1.5_f64, 1.5_f64, 1.5_f64, 1.5_f64),
            Quaternion::new(3.0_f64, 4.5_f64, 6.0_f64, 7.5_f64),
        );
        let expected_0_25 = DualQuaternion::from_parts(
            Quaternion::new(1.25_f64, 1.25_f64, 1.25_f64, 1.25_f64),
            Quaternion::new(2.5_f64, 3.75_f64, 5.0_f64, 6.25_f64),
        );
        let expected_0_75 = DualQuaternion::from_parts(
            Quaternion::new(1.75_f64, 1.75_f64, 1.75_f64, 1.75_f64),
            Quaternion::new(3.5_f64, 5.25_f64, 7.0_f64, 8.75_f64),
        );

        assert_eq!(qq1.lerp(&qq2, 0.0_f64), qq1);
        assert_eq!(qq1.lerp(&qq2, 1.0_f64), qq2);
        assert_eq!(qq1.lerp(&qq2, 0.5_f64), expected_0_50);
        assert_eq!(qq1.lerp(&qq2, 0.25_f64), expected_0_25);
        assert_eq!(qq1.lerp(&qq2, 0.75_f64), expected_0_75);
    }

    #[test]
    fn test_dual_quaternion_lerp_interpolation2() {
        let qq1 = DualQuaternion::from_parts(
            Quaternion::from_parts(0_f64, Vector3::new(-1_f64, 1_f64, 0_f64)),
            Quaternion::from_parts(1_f64, Vector3::new(0_f64, -1_f64, 1_f64)),
        );
        let qq2 = DualQuaternion::from_parts(
            Quaternion::from_parts(-2_f64, Vector3::new(1_f64, -1_f64, 0_f64)),
            Quaternion::from_parts(3_f64, Vector3::new(0_f64, 1_f64, -1_f64)),
        );
        let expected_0_50 = DualQuaternion::from_parts(
            Quaternion::from_parts(-1.0_f64, Vector3::new(0.0_f64, 0.0_f64, 0.0_f64)),
            Quaternion::from_parts(2.0_f64, Vector3::new(0.0_f64, 0.0_f64, 0.0_f64)),
        );
        let expected_0_25 = DualQuaternion::from_parts(
            Quaternion::from_parts(-0.5_f64, Vector3::new(-0.5_f64, 0.5_f64, 0.0_f64)),
            Quaternion::from_parts(1.5_f64, Vector3::new(0.0_f64, -0.5_f64, 0.5_f64)),
        );
        let expected_0_75 = DualQuaternion::from_parts(
            Quaternion::from_parts(-1.5_f64, Vector3::new(0.5_f64, -0.5_f64, 0.0_f64)),
            Quaternion::from_parts(2.5_f64, Vector3::new(0.0_f64, 0.5_f64, -0.5_f64)),
        );

        assert_eq!(qq1.lerp(&qq2, 0.0_f64), qq1);
        assert_eq!(qq1.lerp(&qq2, 1.0_f64), qq2);
        assert_eq!(qq1.lerp(&qq2, 0.5_f64), expected_0_50);
        assert_eq!(qq1.lerp(&qq2, 0.25_f64), expected_0_25);
        assert_eq!(qq1.lerp(&qq2, 0.75_f64), expected_0_75);
    }
}
