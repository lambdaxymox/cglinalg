use approx_cmp::relative_eq;
use cglinalg_core::{
    DualQuaternion,
    Quaternion,
    Vector,
    Vector3,
};
use cglinalg_numeric::{
    SimdScalar,
    SimdScalarFloat,
    SimdScalarSigned,
};

use proptest::prelude::*;

fn strategy_dual_quaternion_rotation_translation<S>(
    min_value: S,
    max_value: S,
    min_angle: S,
    max_angle: S,
) -> impl Strategy<Value = DualQuaternion<S>>
where
    S: SimdScalarFloat + Arbitrary,
{
    use cglinalg_core::Unit;
    use cglinalg_trigonometry::Radians;

    fn rescale<S>(value: S, min_value: S, max_value: S) -> S
    where
        S: SimdScalarSigned,
    {
        min_value + (value % (max_value - min_value))
    }

    fn rescale_vector<S, const N: usize>(value: Vector<S, N>, min_value: S, max_value: S) -> Vector<S, N>
    where
        S: SimdScalarSigned,
    {
        value.map(|element| rescale(element, min_value, max_value))
    }

    let strategy_axis = any::<(S, S, S)>().prop_map(move |(_axis_x, _axis_y, _axis_z)| {
        let unnormalized_axis = {
            let axis_x = rescale(_axis_x, S::default_epsilon(), S::one());
            let axis_y = rescale(_axis_y, S::default_epsilon(), S::one());
            let axis_z = rescale(_axis_z, S::default_epsilon(), S::one());

            Vector3::new(axis_x, axis_y, axis_z)
        };

        Unit::from_value(unnormalized_axis)
    });
    let strategy_angle = any::<S>().prop_map(move |_angle| Radians(SimdScalarSigned::abs(rescale(_angle, min_angle, max_angle))));
    let strategy_translation = any::<[S; 3]>().prop_map(move |array| {
        let vector = Vector::from(array);

        rescale_vector(vector, min_value, max_value)
    });

    (strategy_axis, strategy_angle, strategy_translation)
        .prop_map(move |(axis, angle, translation)| DualQuaternion::from_axis_angle_translation(&axis, angle, &translation))
}

fn strategy_quaternion_unit_polar_from_range<S>(min_angle: S, max_angle: S) -> impl Strategy<Value = Quaternion<S>>
where
    S: SimdScalarFloat + Arbitrary,
{
    use cglinalg_core::Unit;
    use cglinalg_trigonometry::Radians;

    fn rescale<S>(value: S, min_value: S, max_value: S) -> S
    where
        S: SimdScalarFloat,
    {
        min_value + (value % (max_value - min_value))
    }

    any::<(S, S, S, S, S)>().prop_map(move |(_scale, _angle, _axis_x, _axis_y, _axis_z)| {
        let angle = Radians(SimdScalarSigned::abs(rescale(_angle, min_angle, max_angle)));
        let unnormalized_axis = {
            let axis_x = rescale(_axis_x, S::default_epsilon(), S::one());
            let axis_y = rescale(_axis_y, S::default_epsilon(), S::one());
            let axis_z = rescale(_axis_z, S::default_epsilon(), S::one());

            Vector3::new(axis_x, axis_y, axis_z)
        };
        let axis = Unit::from_value(unnormalized_axis);

        Quaternion::from_axis_angle(&axis, angle)
    })
}

fn strategy_quaternion_signed_from_abs_range<S>(min_value: S, max_value: S) -> impl Strategy<Value = Quaternion<S>>
where
    S: SimdScalarSigned + Arbitrary,
{
    fn rescale<S>(value: S, min_value: S, max_value: S) -> S
    where
        S: SimdScalarSigned,
    {
        min_value + (value % (max_value - min_value))
    }

    any::<(S, S, S, S)>().prop_map(move |(_qs, _qx, _qy, _qz)| {
        let sign_qs = _qs.signum();
        let sign_qx = _qx.signum();
        let sign_qy = _qy.signum();
        let sign_qz = _qz.signum();
        let abs_qs = _qs.abs();
        let abs_qx = _qx.abs();
        let abs_qy = _qy.abs();
        let abs_qz = _qz.abs();
        let qs = sign_qs * rescale(abs_qs, min_value, max_value);
        let qx = sign_qx * rescale(abs_qx, min_value, max_value);
        let qy = sign_qy * rescale(abs_qy, min_value, max_value);
        let qz = sign_qz * rescale(abs_qz, min_value, max_value);

        Quaternion::new(qs, qx, qy, qz)
    })
}

fn strategy_scalar_signed_from_abs_range<S>(min_value: S, max_value: S) -> impl Strategy<Value = S>
where
    S: SimdScalarSigned + Arbitrary,
{
    fn rescale<S>(value: S, min_value: S, max_value: S) -> S
    where
        S: SimdScalarSigned,
    {
        min_value + (value % (max_value - min_value))
    }

    any::<S>().prop_map(move |value| {
        let sign_value = value.signum();
        let abs_value = value.abs();

        sign_value * rescale(abs_value, min_value, max_value)
    })
}

fn strategy_scalar_f64_any() -> impl Strategy<Value = f64> {
    let min_value = f64::sqrt(<f64>::EPSILON) / 2_f64;
    let max_value = f64::sqrt(<f64>::MAX) / 2_f64;

    strategy_scalar_signed_from_abs_range(min_value, max_value)
}

fn strategy_scalar_i32_any() -> impl Strategy<Value = i32> {
    let min_value = 0_i32;
    // let max_value = f64::floor(f64::sqrt(i32::MAX as f64)) as i32;
    let max_value = 46340_i32;

    strategy_scalar_signed_from_abs_range(min_value, max_value)
}

fn strategy_quaternion_f64_any() -> impl Strategy<Value = Quaternion<f64>> {
    let min_value = f64::sqrt(<f64>::EPSILON) / 2_f64;
    let max_value = f64::sqrt(<f64>::MAX) / 2_f64;

    strategy_quaternion_signed_from_abs_range(min_value, max_value)
}

fn strategy_quaternion_i32_norm_squared() -> impl Strategy<Value = Quaternion<i32>> {
    let min_value = 0_i32;
    // let max_square_root = f64::floor(f64::sqrt(i32::MAX as f64)) as i32;
    let max_square_root = 46340_i32;
    let max_value = max_square_root / 4;

    strategy_quaternion_signed_from_abs_range(min_value, max_value)
}

fn strategy_dual_quaternion_i32_any() -> impl Strategy<Value = DualQuaternion<i32>> {
    let strategy1 = strategy_quaternion_i32_any();
    let strategy2 = strategy_quaternion_i32_any();

    (strategy1, strategy2).prop_map(move |(real, dual)| DualQuaternion::from_parts(real, dual))
}

fn strategy_dual_quaternion_f64_any() -> impl Strategy<Value = DualQuaternion<f64>> {
    let strategy1 = strategy_quaternion_f64_any();
    let strategy2 = strategy_quaternion_f64_any();

    (strategy1, strategy2).prop_map(move |(real, dual)| DualQuaternion::from_parts(real, dual))
}

fn strategy_quaternion_i32_any() -> impl Strategy<Value = Quaternion<i32>> {
    let min_value = 0_i32;
    // let max_square_root = f64::floor(f64::sqrt(i32::MAX as f64)) as i32;
    let max_square_root = 46340_i32;
    let max_value = max_square_root / 4;

    strategy_quaternion_signed_from_abs_range(min_value, max_value)
}

fn strategy_dual_quaternion_i32_real_norm_squared() -> impl Strategy<Value = DualQuaternion<i32>> {
    let strategy1 = strategy_quaternion_i32_norm_squared();
    let strategy2 = strategy_quaternion_i32_norm_squared();

    (strategy1, strategy2).prop_map(move |(real, dual)| DualQuaternion::from_parts(real, dual))
}

fn strategy_dual_quaternion_i32_real() -> impl Strategy<Value = DualQuaternion<i32>> {
    strategy_quaternion_i32_any().prop_map(move |q| DualQuaternion::from_real(q))
}

fn strategy_dual_quaternion_i32_dual() -> impl Strategy<Value = DualQuaternion<i32>> {
    strategy_quaternion_i32_any().prop_map(move |q| DualQuaternion::from_dual(q))
}

fn strategy_dual_quaternion_f64_dual() -> impl Strategy<Value = DualQuaternion<f64>> {
    strategy_quaternion_f64_any().prop_map(move |q| DualQuaternion::from_dual(q))
}

fn strategy_vector_any<S, const N: usize>() -> impl Strategy<Value = Vector<S, N>>
where
    S: SimdScalarSigned + Arbitrary,
{
    any::<[S; N]>().prop_map(|array| {
        let mut result = Vector::zero();
        for i in 0..N {
            let sign_value = array[i].signum();
            let abs_value = array[i].abs();
            result[i] = sign_value * abs_value;
        }

        result
    })
}

fn strategy_dual_quaternion_f64_translation() -> impl Strategy<Value = DualQuaternion<f64>> {
    strategy_vector_any::<f64, 3>().prop_map(|vector| DualQuaternion::from_translation(&vector))
}

fn strategy_dual_quaternion_f64_rotation() -> impl Strategy<Value = DualQuaternion<f64>> {
    let min_angle = 0_f64;
    let max_angle = f64::two_pi();

    strategy_quaternion_unit_polar_from_range(min_angle, max_angle).prop_map(|quaternion| DualQuaternion::from_real(quaternion))
}

fn strategy_dual_quaternion_f64_rotation_translation() -> impl Strategy<Value = DualQuaternion<f64>> {
    let min_value = 0_f64;
    let max_value = 10000_f64;
    let min_angle = 0_f64;
    let max_angle = f64::two_pi();

    strategy_dual_quaternion_rotation_translation(min_value, max_value, min_angle, max_angle)
}

/// A scalar `0` times a dual quaternion should be a zero dual quaternion.
///
/// Given a quaternion `qq`, it satisfies
///
/// ```text
/// 0 * qq == 0.
/// ```
fn prop_zero_times_dual_quaternion_equals_zero<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let zero_dual_quat = DualQuaternion::zero();

    prop_assert_eq!(zero_dual_quat * qq, zero_dual_quat);

    Ok(())
}

/// A scalar `0` times a dual quaternion should be zero.
///
/// Given a dual quaternion `qq`, it satisfies
///
/// ```text
/// qq * 0 == 0
/// ```
fn prop_dual_quaternion_times_zero_equals_zero<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let zero = S::zero();
    let zero_quat = DualQuaternion::zero();

    prop_assert_eq!(qq * zero, zero_quat);

    Ok(())
}

/// A zero dual quaternion should act as the additive unit element of a set
/// of dual quaternions.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// qq + 0 == qq
/// ```
fn prop_dual_quaternion_plus_zero_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let zero_quat = DualQuaternion::zero();

    prop_assert_eq!(qq + zero_quat, qq);

    Ok(())
}

/// A zero dual quaternion should act as the additive unit element of a set
/// of dual quaternions.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// 0 + qq == qq
/// ```
fn prop_zero_plus_dual_quaternion_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let zero_quat = DualQuaternion::zero();

    prop_assert_eq!(zero_quat + qq, qq);

    Ok(())
}

/// Multiplying a dual quaternion by a scalar `1` should give the original
/// dual quaternion.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// 1 * qq == qq
/// ```
fn prop_one_times_dual_quaternion_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let one_quat: DualQuaternion<S> = DualQuaternion::one();

    prop_assert_eq!(one_quat * qq, qq);

    Ok(())
}

/// Multiplying a dual quaternion by a scalar `1` should give the original
/// dual quaternion.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// qq * 1 == qq.
/// ```
fn prop_dual_quaternion_times_one_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let one_quat = DualQuaternion::one();

    prop_assert_eq!(qq * one_quat, qq);

    Ok(())
}

/// Given dual quaternions `qq1` and `qq2`, we should be able to use `qq1`
/// and `qq2` interchangeably with their references `&qq1` and `&qq2` in
/// arithmetic expressions involving dual quaternions.
///
/// Given dual quaternions `qq1` and `qq2`, and their references `&qq1`
/// and `&qq2`, they should satisfy
///
/// ```text
///  qq1 +  qq2 == &qq1 +  qq2
///  qq1 +  qq2 ==  qq1 + &qq2
///  qq1 +  qq2 == &qq1 + &qq2
///  qq1 + &qq2 == &qq1 +  qq2
/// &qq1 +  qq2 ==  qq1 + &qq2
/// &qq1 +  qq2 == &qq1 + &qq2
///  qq1 + &qq2 == &qq1 + &qq2
/// ```
#[rustfmt::skip]
fn prop_dual_quaternion1_plus_dual_quaternion2_equals_ref_dual_quaternion1_plus_ref_dual_quaternion2<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!( qq1 +  qq2, &qq1 +  qq2);
    prop_assert_eq!( qq1 +  qq2,  qq1 + &qq2);
    prop_assert_eq!( qq1 +  qq2, &qq1 + &qq2);
    prop_assert_eq!( qq1 + &qq2, &qq1 +  qq2);
    prop_assert_eq!(&qq1 +  qq2,  qq1 + &qq2);
    prop_assert_eq!(&qq1 +  qq2, &qq1 + &qq2);
    prop_assert_eq!( qq1 + &qq2, &qq1 + &qq2);

    Ok(())
}

/// Dual quaternion addition should be commutative.
///
/// Given dual quaternions `qq1` and `qq2`, we have
///
/// ```text
/// qq1 + qq2 == qq2 + qq1
/// ```
fn prop_dual_quaternion_addition_commutative<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!(qq1 + qq2, qq2 + qq1);

    Ok(())
}

/// Given three dual quaternions of integer scalars, dual quaternion addition
/// should be associative.
///
/// Given quaternions `qq1`, `qq2`, and `qq3`, we have
///
/// ```text
/// (q1 + qq2) + qq3 == qq1 + (qq2 + qq3)
/// ```
fn prop_dual_quaternion_addition_associative<S>(
    qq1: DualQuaternion<S>,
    qq2: DualQuaternion<S>,
    qq3: DualQuaternion<S>,
) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!((qq1 + qq2) + qq3, qq1 + (qq2 + qq3));

    Ok(())
}

/// The zero dual quaternion should act as an additive unit.
///
/// Given a dual quaternion `qq`, we have
///
/// ```text
/// qq - 0 == qq
/// ```
fn prop_dual_quaternion_minus_zero_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let zero_quat = DualQuaternion::zero();

    prop_assert_eq!(qq - zero_quat, qq);

    Ok(())
}

/// Every dual quaternion should have an additive inverse.
///
/// Given a dual quaternion `qq`, there is a dual quaternion `-qq` such that
///
/// ```text
/// qq - qq == qq + (-qq) = (-qq) + qq == 0
/// ```
fn prop_dual_quaternion_minus_dual_quaternion_equals_zero<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    let zero_quat = DualQuaternion::zero();

    prop_assert_eq!(qq - qq, zero_quat);
    prop_assert_eq!((-qq) + qq, zero_quat);
    prop_assert_eq!(qq + (-qq), zero_quat);

    Ok(())
}

/// Given dual quaternions `qq1` and `qq2`, we should be able to use `qq1` and
/// `qq2` interchangeably with their references `&qq1` and `&qq2` in
/// arithmetic expressions involving dual quaternions.
///
/// Given dual quaternions `qq1` and `qq2`, and their references `&qq1` and
/// `&qq2`, they should satisfy
///
/// ```text
///  qq1 -  qq2 == &qq1 -  qq2
///  qq1 -  qq2 ==  qq1 - &qq2
///  qq1 -  qq2 == &qq1 - &qq2
///  qq1 - &qq2 == &qq1 -  qq2
/// &qq1 -  qq2 ==  qq1 - &qq2
/// &qq1 -  qq2 == &qq1 - &qq2
///  qq1 - &qq2 == &qq1 - &qq2
/// ```
#[rustfmt::skip]
fn prop_dual_quaternion1_minus_dual_quaternion2_equals_ref_dual_quaternion1_minus_ref_dual_quaternion2<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!( qq1 -  qq2, &qq1 -  qq2);
    prop_assert_eq!( qq1 -  qq2,  qq1 - &qq2);
    prop_assert_eq!( qq1 -  qq2, &qq1 - &qq2);
    prop_assert_eq!( qq1 - &qq2, &qq1 -  qq2);
    prop_assert_eq!(&qq1 -  qq2,  qq1 - &qq2);
    prop_assert_eq!(&qq1 -  qq2, &qq1 - &qq2);
    prop_assert_eq!( qq1 - &qq2, &qq1 - &qq2);

    Ok(())
}

/// Multiplication of a scalar and a dual quaternion should be commutative.
///
/// Given a constant `c` and a dual quaternion `qq`
///
/// ```text
/// c * qq == qq * c
/// ```
fn prop_scalar_times_dual_quaternion_equals_dual_quaternion_times_scalar<S>(c: S, qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let c_quaternion = DualQuaternion::from_real(Quaternion::from_real(c));

    prop_assert_eq!(c_quaternion * qq, qq * c_quaternion);

    Ok(())
}

/// Dual quaternions have a multiplicative unit element.
///
/// Given a dual quaternion `qq`, and the unit quaternion `1`, we have
///
/// ```text
/// qq * 1 == 1 * qq == qq
/// ```
fn prop_dual_quaternion_multiplicative_unit<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let one = DualQuaternion::identity();

    prop_assert_eq!(qq * one, qq);
    prop_assert_eq!(one * qq, qq);
    prop_assert_eq!(qq * one, one * qq);

    Ok(())
}

/*
/// Every dual quaternion with nonzero real part over floating point scalars has an
/// approximate multiplicative inverse.
///
/// Given a dual quaternion `qq` with nonzero real part and its inverse `qq_inv`, we have
///
/// ```text
/// qq * qq_inv == qq_inv * qq == 1
/// ```
fn prop_approx_dual_quaternion_multiplicative_inverse<S>(qq: DualQuaternion<S>, tolerance: S) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assume!(qq.is_finite());
    prop_assume!(qq.is_invertible());

    let one = DualQuaternion::identity();
    let q_inv = qq.try_inverse().unwrap();

    prop_assert!(relative_eq!(
        qq * q_inv,
        one,
        abs_diff_all <= tolerance,
        relative_all <= S::default_epsilon()
    ));
    prop_assert!(relative_eq!(
        q_inv * qq,
        one,
        abs_diff_all <= tolerance,
        relative_all <= S::default_epsilon()
    ));

    Ok(())
}
*/

/// Exact multiplication of two scalars and a dual quaternion should be
/// compatible with multiplication of all scalars.
///
/// In other words, scalar multiplication of two scalars with a
/// dual quaternion should act associatively just like the multiplication
/// of three scalars.
///
/// Given scalars `a` and `b`, and a dual quaternion `qq`, we have
///
/// ```text
/// qq * (a * b) == (qq * a) * b
/// ```
fn prop_scalar_multiplication_compatibility<S>(a: S, b: S, qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let lhs = qq * (a * b);
    let rhs = (qq * a) * b;

    prop_assert_eq!(lhs, rhs);

    Ok(())
}

/// Dual quaternion multiplication over integer scalars is associative.
///
/// Given dual quaternions `qq1`, `qq2`, and `q3`, we have
///
/// ```text
/// (qq1 * qq2) * qq3 == qq1 * (qq2 * qq3)
/// ```
fn prop_dual_quaternion_multiplication_associative<S>(
    qq1: DualQuaternion<S>,
    qq2: DualQuaternion<S>,
    qq3: DualQuaternion<S>,
) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!(qq1 * (qq2 * qq3), (qq1 * qq2) * qq3);

    Ok(())
}

/// Scalar multiplication should distribute over dual quaternion addition.
///
/// Given a scalar `a` and dual quaternions `qq1` and `qq2`
///
/// ```text
/// (qq1 + qq2) * a == qq1 * a + qq2 * a
/// ```
fn prop_distribution_over_dual_quaternion_addition<S>(a: S, qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!((qq1 + qq2) * a, qq1 * a + qq2 * a);

    Ok(())
}

/// Multiplication of a sum of scalars should distribute over a dual quaternion.
///
/// Given scalars `a` and `b` and a dual quaternion `qq`, we have
///
/// ```text
/// qq * (a + b) == qq * a + qq * b
/// ```
fn prop_distribution_over_scalar_addition<S>(a: S, b: S, qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!(qq * (a + b), qq * a + qq * b);

    Ok(())
}

/// Multiplication of two dual quaternions by a scalar on the right
/// should distribute.
///
/// Given dual quaternions `qq1` and `qq2`, and a scalar `a`
///
/// ```text
/// (qq1 + qq2) * a == qq1 * a + qq2 * a
/// ```
fn prop_distribution_over_dual_quaternion_addition1<S>(a: S, qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!((qq1 + qq2) * a, qq1 * a + qq2 * a);

    Ok(())
}

/// Dual quaternion multiplication should be distributive on the right.
///
/// Given three dual quaternions `qq1`, `qq2`, and `qq3`
///
/// ```text
/// (qq1 + qq2) * qq3 == qq1 * qq3 + qq2 * qq3
/// ```
fn prop_dual_quaternion_multiplication_right_distributive<S>(
    qq1: DualQuaternion<S>,
    qq2: DualQuaternion<S>,
    qq3: DualQuaternion<S>,
) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!((qq1 + qq2) * qq3, qq1 * qq3 + qq2 * qq3);

    Ok(())
}

/// Dual quaternion multiplication should be distributive on the left.
///
/// Given three dual quaternions `qq1`, `qq2`, and `qq3`
///
/// ```text
/// qq1 * (qq2 + qq3) == qq1 * qq2 + qq1 * qq3
/// ```
fn prop_dual_quaternion_multiplication_left_distributive<S>(
    qq1: DualQuaternion<S>,
    qq2: DualQuaternion<S>,
    qq3: DualQuaternion<S>,
) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    prop_assert_eq!((qq1 + qq2) * qq3, qq1 * qq3 + qq2 * qq3);

    Ok(())
}

/// Star conjugating a dual quaternion twice should give the original dual quaternion.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// conjugate_star(conjugate_star(qq)) == qq
/// ```
fn prop_dual_quaternion_conjugate_star_conjugate_star_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!(qq.conjugate_star().conjugate_star(), qq);

    Ok(())
}

/// Dual quaternion star conjugation is linear.
///
/// Given dual quaternions `qq1` and `qq2`, dual quaternion star conjugation satisfies
///
/// ```text
/// conjugate_star(qq1 + qq2) == conjugate_star(qq1) + conjugate_star(qq2)
/// ```
fn prop_dual_quaternion_conjugate_star_linear<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!((qq1 + qq2).conjugate_star(), qq1.conjugate_star() + qq2.conjugate_star());

    Ok(())
}

/// Dual quaternion multiplication transposes under star conjugation.
///
/// Given dual quaternions `qq1` and `qq2`
///
/// ```text
/// conjugate_star(qq1 * qq2) == conjugate_star(qq2) * conjugate_star(qq1)
/// ```
fn prop_dual_quaternion_conjugate_star_transposes_products<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!((qq1 * qq2).conjugate_star(), qq2.conjugate_star() * qq1.conjugate_star());

    Ok(())
}

/// Bar conjugating a dual quaternion twice should give the original dual quaternion.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// conjugate_dual(conjugate_bar(qq)) == qq
/// ```
fn prop_dual_quaternion_conjugate_bar_conjugate_bar_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!(qq.conjugate_bar().conjugate_bar(), qq);

    Ok(())
}

/// Dual quaternion bar conjugation is linear.
///
/// Given dual quaternions `qq1` and `qq2`, bar conjugation satisfies
///
/// ```text
/// conjugate_bar(qq1 + qq2) == conjugate_bar(qq1) + conjugate_bar(qq2)
/// ```
fn prop_dual_quaternion_conjugate_bar_linear<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!((qq1 + qq2).conjugate_bar(), qq1.conjugate_bar() + qq2.conjugate_bar());

    Ok(())
}

/// Dual quaternion multiplication transposes under bar conjugation.
///
/// Given dual quaternions `qq1` and `qq2`
///
/// ```text
/// conjugate_bar(qq1 * qq2) == conjugate_bar(qq2) * conjugate_bar(qq1)
/// ```
fn prop_dual_quaternion_conjugate_bar_preserves_products<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!((qq1 * qq2).conjugate_bar(), qq1.conjugate_bar() * qq2.conjugate_bar());

    Ok(())
}

/// Cross conjugating a dual quaternion twice should give the original dual quaternion.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// conjugate_cross(conjugate_cross(qq)) == qq
/// ```
fn prop_dual_quaternion_conjugate_cross_conjugate_cross_equals_dual_quaternion<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!(qq.conjugate_cross().conjugate_cross(), qq);

    Ok(())
}

/// Dual quaternion cross conjugation is linear.
///
/// Given dual quaternions `qq1` and `qq2`, dual quaternion cross conjugation satisfies
///
/// ```text
/// conjugate_cross(qq1 + qq2) == conjugate_cross(qq1) + conjugate_cross(qq2)
/// ```
fn prop_dual_quaternion_conjugate_cross_linear<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!((qq1 + qq2).conjugate_cross(), qq1.conjugate_cross() + qq2.conjugate_cross());

    Ok(())
}

/// Dual quaternion multiplication transposes under cross conjugation.
///
/// Given dual quaternions `qq1` and `qq2`
///
/// ```text
/// conjugate_cross(qq1 * qq2) == conjugate_cross(qq2) * conjugate_cross(qq1)
/// ```
fn prop_dual_quaternion_conjugate_cross_transposes_products<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!((qq1 * qq2).conjugate_cross(), qq2.conjugate_cross() * qq1.conjugate_cross());

    Ok(())
}

/// The cross conjugate of a dual quaternion is the same as the bar conjugate of the star conjugate.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// conjugate_cross(qq) == conjugate_bar(conjugate_star(qq))
/// ```
fn prop_dual_quaternion_conjugate_bar_conjugate_star_equals_conjugate_cross<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!(qq.conjugate_star().conjugate_bar(), qq.conjugate_cross());

    Ok(())
}

/// The bar conjugate commutes with the star conjugate.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// conjugate_bar(conjugate_bar(qq)) == conjugate_bar(conjugate_star(qq))
/// ```
fn prop_dual_quaternion_conjugate_bar_conjugate_star_commutes<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!(qq.conjugate_star().conjugate_bar(), qq.conjugate_bar().conjugate_star());

    Ok(())
}

/// The squared real norm of a dual quaternion is nonnegative.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// real_norm_squared(qq) >= 0
/// ```
fn prop_real_norm_squared_nonnegative<S>(q: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalar,
{
    let zero = S::zero();

    prop_assert!(q.real_norm_squared() >= zero);

    Ok(())
}

/// The squared real norm function is homogeneous.
///
/// Given a dual quaternion `qq` and a scalar `c`
///
/// ```text
/// real_norm_squared(qq * c) == real_norm_squared(qq) * abs(c) * abs(c)
/// ```
fn prop_real_norm_squared_homogeneous_squared<S>(qq: DualQuaternion<S>, c: S) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    let lhs = (qq * c).real_norm_squared();
    let rhs = qq.real_norm_squared() * c.abs() * c.abs();

    prop_assert_eq!(lhs, rhs);

    Ok(())
}

/// The real semi-norm squared of a dual quaternion equals the norm squared of the real part.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// real_norm_squared(qq) == norm_squared(real(qq)).
/// ```
fn prop_real_norm_squared_equals_quaternion_norm_squared<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assert_eq!(qq.real_norm_squared(), qq.real.norm_squared());

    Ok(())
}

/// The real semi-norm of a dual quaternion is nonnegative.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// real_norm(qq) >= 0
/// ```
fn prop_real_norm_nonnegative<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    let zero = S::zero();

    prop_assert!(qq.real_norm() >= zero);

    Ok(())
}

/// The real semi-norm of a dual quaternion equals the norm of the real part.
///
/// Given a dual quaternion `qq`
///
/// ```text
/// real_norm(qq) == norm(real(qq)).
/// ```
fn prop_real_norm_equals_quaternion_norm<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assert_eq!(qq.real_norm(), qq.real.norm());

    Ok(())
}

/// A dual-only dual quaternion always squares to `0`.
///
/// A dual-only dual quaternion is a dual quaternion with real part `0`, dual-only dual quaternions
/// satisfy the following relationship.
///
/// ```text
/// forall qq :: DH. squared(qq) == 0
/// ```
fn prop_approx_dual_quaternion_pure_dual_squared_equals_zero<S>(qq: DualQuaternion<S>, tolerance: S) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    let zero = DualQuaternion::zero();
    prop_assume!(qq.is_dual());
    prop_assert!(relative_eq!(
        qq * qq,
        zero,
        abs_diff_all <= tolerance,
        relative_all <= S::default_epsilon()
    ));

    Ok(())
}

/// The product of a real-only dual quaternion and a dual-only dual quaternion is a dual-only
/// dual quaternion.
///
/// Let `qq := qr` be a real-only dual quaternion, `pp := pd * eps` be a dual-only dual quaternion,
/// `qr` be a quaternion, and `pd` be a quaternion. Then the product of `qq` and `pp` satisfies
///
/// ```text
/// qq * pp == (qr + 0 * eps) * (0 + pd * eps)
///         == qr * 0 + (qr * pd + 0 * 0) * eps
///         == (qr * pd) * eps
/// ```
///
/// so that the product is a dual-only dual quaternion.
fn prop_dual_quaternion_real_times_dual_is_dual<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assume!(qq1.is_real());
    prop_assume!(qq2.is_dual());
    prop_assert!((qq1 * qq2).is_dual());

    Ok(())
}

/// The product of a dual-only dual quaternion and a real-only dual quaternion is a dual-only
/// dual quaternion.
///
/// Let `qq := qd * eps` be a dual-only dual quaternion, `pp := pr` be a real-only dual quaternion,
/// `qd` be a quaternion, and `pr` be a quaternion. Then the product of `qq` and `pp` satisfies
///
/// ```text
/// qq * pp == (0 + qd * eps) * (pr + 0 * eps)
///         == 0 * pr + (0 * 0 + qd * pr) * eps
///         == (qd * pr) * eps
/// ```
///
/// so that the product is a dual-only dual quaternion.
fn prop_dual_quaternion_dual_times_real_is_dual<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assume!(qq1.is_dual());
    prop_assume!(qq2.is_real());
    prop_assert!((qq1 * qq2).is_dual());

    Ok(())
}

/// The product of a real-only dual quaternion and a real-only dual quaternion is a real-only
/// dual quaternion.
///
/// Let `qq := qr + 0 * eps` be a real-only dual quaternion, `pp := pr + 0 * eps` be a real-only
/// dual quaternion, `qr` be a quaternion, and `pr` be a quaternion. Then the product of `qq` and
/// `pp` satisfies
///
/// ```text
/// qq * pp == (qr + 0 * eps) * (pr + 0 * eps)
///         == qr * pr + (qr * 0 + 0 * pr) * eps
///         == (qr * pr) + 0 * eps
///         == qr * pr
/// ```
///
/// so that the product is a real-only dual quaternion.
fn prop_dual_quaternion_real_times_real_is_real<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assume!(qq1.is_real());
    prop_assume!(qq2.is_real());
    prop_assert!((qq1 * qq2).is_real());

    Ok(())
}

/// The product of a dual-only dual quaternion and a dual-only dual quaternion is zero.
///
/// Let `qq := 0 + qd * eps` be a dual-only dual quaternion, `pp := 0 + pd * eps` be a dual-only
/// dual quaternion, `qd` be a quaternion, and `pd` be a quaternion. Then the product of `qq` and
/// `pp` satisfies
///
/// ```text
/// qq * pp == (0 + qd * eps) * (0 + pd * eps)
///         == 0 * 0 + (0 * pd + qd * 0) * eps
///         == 0 + 0 * eps
///         == 0
/// ```
///
/// so that the product is the zero dual quaternion.
fn prop_dual_quaternion_dual_times_dual_is_zero<S>(qq1: DualQuaternion<S>, qq2: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarSigned,
{
    prop_assume!(qq1.is_dual());
    prop_assume!(qq2.is_dual());
    prop_assert!((qq1 * qq2).is_zero());

    Ok(())
}

fn prop_dual_quaternion_rotation_conjugate_cross_conjugate_star<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assert_eq!(qq.conjugate_cross(), qq.conjugate_star());

    Ok(())
}

fn prop_dual_quaternion_rotation_study_condition<S>(qq: DualQuaternion<S>, tolerance: S) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assert!(relative_eq!(
        qq.real.dot(&qq.dual),
        S::zero(),
        abs_diff_all <= tolerance,
        relative_all <= S::default_epsilon(),
    ));

    Ok(())
}

fn prop_dual_quaternion_translation_conjugate_cross<S>(qq: DualQuaternion<S>) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assert_eq!(qq.conjugate_cross(), qq);

    Ok(())
}

fn prop_dual_quaternion_translation_study_condition<S>(qq: DualQuaternion<S>, tolerance: S) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assert!(relative_eq!(
        qq.real.dot(&qq.dual),
        S::zero(),
        abs_diff_all <= tolerance,
        relative_all <= S::default_epsilon(),
    ));

    Ok(())
}

fn prop_dual_quaternion_rotation_translation_study_condition<S>(qq: DualQuaternion<S>, tolerance: S) -> Result<(), TestCaseError>
where
    S: SimdScalarFloat,
{
    prop_assert!(
        relative_eq!(
            qq.real.dot(&qq.dual),
            S::zero(),
            abs_diff_all <= tolerance,
            relative_all <= S::default_epsilon(),
        ),
        "qq.real.dot(&qq.dual) = {}",
        qq.real.dot(&qq.dual)
    );

    Ok(())
}

#[cfg(test)]
mod dual_quaternion_f64_arithmetic_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_zero_times_dual_quaternion_equals_zero(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_zero_times_dual_quaternion_equals_zero(qq)?
        }

        #[test]
        fn prop_dual_quaternion_times_zero_equals_zero(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_times_zero_equals_zero(qq)?
        }

        #[test]
        fn prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_one_times_dual_quaternion_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_one_times_dual_quaternion_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_times_one_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_times_one_equals_dual_quaternion(qq)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_arithmetic_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_zero_times_dual_quaternion_equals_zero(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_zero_times_dual_quaternion_equals_zero(qq)?
        }

        #[test]
        fn prop_dual_quaternion_times_zero_equals_zero(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_times_zero_equals_zero(qq)?
        }

        #[test]
        fn prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_one_times_dual_quaternion_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_one_times_dual_quaternion_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_times_one_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_times_one_equals_dual_quaternion(qq)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_add_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion1_plus_quaternion2_equals_ref_dual_quaternion1_plus_ref_dual_quaternion2(
            qq1 in super::strategy_dual_quaternion_f64_any(),
            qq2 in super::strategy_dual_quaternion_f64_any()
        ) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion1_plus_dual_quaternion2_equals_ref_dual_quaternion1_plus_ref_dual_quaternion2(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_addition_commutative(
            qq1 in super::strategy_dual_quaternion_f64_any(),
            qq2 in super::strategy_dual_quaternion_f64_any()
        ) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_addition_commutative(qq1, qq2)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_add_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_plus_zero_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_zero_plus_dual_quaternion_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion1_plus_dual_quaternion2_equals_ref_dual_quaternion1_plus_ref_dual_quaternion2(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion1_plus_dual_quaternion2_equals_ref_dual_quaternion1_plus_ref_dual_quaternion2(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_addition_commutative(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_addition_commutative(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_addition_associative(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any(),
            qq3 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            let qq3: super::DualQuaternion<i32> = qq3;
            super::prop_dual_quaternion_addition_associative(qq1, qq2, qq3)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_sub_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_minus_zero_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_minus_zero_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_minus_dual_quaternion_equals_zero(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_minus_dual_quaternion_equals_zero(qq)?
        }

        #[test]
        fn prop_dual_quaternion1_minus_dual_quaternion2_equals_ref_dual_quaternion1_minus_ref_dual_quaternion2(
            qq1 in super::strategy_dual_quaternion_f64_any(),
            qq2 in super::strategy_dual_quaternion_f64_any()
        ) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion1_minus_dual_quaternion2_equals_ref_dual_quaternion1_minus_ref_dual_quaternion2(qq1, qq2)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_sub_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_minus_zero_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_minus_zero_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_minus_dual_quaternion_equals_zero(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_minus_dual_quaternion_equals_zero(qq)?
        }

        #[test]
        fn prop_dual_quaternion1_minus_dual_quaternion2_equals_ref_dual_quaternion1_minus_ref_dual_quaternion2(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion1_minus_dual_quaternion2_equals_ref_dual_quaternion1_minus_ref_dual_quaternion2(qq1, qq2)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_mul_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_scalar_times_dual_quaternion_equals_dual_quaternion_times_scalar(
            c in super::strategy_scalar_f64_any(),
            qq in super::strategy_dual_quaternion_f64_any()
        ) {
            let c: f64 = c;
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_scalar_times_dual_quaternion_equals_dual_quaternion_times_scalar(c, qq)?
        }

        #[test]
        fn prop_dual_quaternion_multiplicative_unit(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_multiplicative_unit(qq)?
        }

        /*
        #[test]
        fn prop_approx_dual_quaternion_multiplicative_inverse(qq in super::strategy_dual_quaternion_f64_any_small()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_approx_dual_quaternion_multiplicative_inverse(qq, 1e-8)?
        }
        */
    }
}

#[cfg(test)]
mod dual_quaternion_i32_mul_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_scalar_times_dual_quaternion_equals_dual_quaternion_times_scalar(
            c in super::strategy_scalar_i32_any(),
            qq in super::strategy_dual_quaternion_i32_any()
        ) {
            let c: i32 = c;
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_scalar_times_dual_quaternion_equals_dual_quaternion_times_scalar(c, qq)?
        }

        #[test]
        fn prop_scalar_multiplication_compatibility(
            a in super::strategy_scalar_i32_any(),
            b in super::strategy_scalar_i32_any(),
            qq in super::strategy_dual_quaternion_i32_any()
        ) {
            let a: i32 = a;
            let b: i32 = b;
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_scalar_multiplication_compatibility(a, b, qq)?
        }

        #[test]
        fn prop_dual_quaternion_multiplication_associative(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any(),
            qq3 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            let qq3: super::DualQuaternion<i32> = qq3;
            super::prop_dual_quaternion_multiplication_associative(qq1, qq2, qq3)?
        }

        #[test]
        fn prop_dual_quaternion_multiplicative_unit(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_multiplicative_unit(qq)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_distributive_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_distribution_over_dual_quaternion_addition(
            a in super::strategy_scalar_i32_any(),
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any()
        ) {
            let a: i32 = a;
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_distribution_over_dual_quaternion_addition(a, qq1, qq2)?
        }

        #[test]
        fn prop_distribution_over_scalar_addition(
            a in super::strategy_scalar_i32_any(),
            b in super::strategy_scalar_i32_any(),
            qq in super::strategy_dual_quaternion_i32_any()
        ) {
            let a: i32 = a;
            let b: i32 = b;
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_distribution_over_scalar_addition(a, b, qq)?
        }

        #[test]
        fn prop_distribution_over_dual_quaternion_addition1(
            a in super::strategy_scalar_i32_any(),
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any()
        ) {
            let a: i32 = a;
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_distribution_over_dual_quaternion_addition1(a, qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_multiplication_right_distributive(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any(),
            qq3 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            let qq3: super::DualQuaternion<i32> = qq3;
            super::prop_dual_quaternion_multiplication_right_distributive(qq1, qq2, qq3)?
        }

        #[test]
        fn prop_dual_quaternion_multiplication_left_distributive(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any(),
            qq3 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            let qq3: super::DualQuaternion<i32> = qq3;
            super::prop_dual_quaternion_multiplication_left_distributive(qq1, qq2, qq3)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_conjugation_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_conjugate_star_conjugate_star_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_conjugate_star_conjugate_star_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_star_linear(qq1 in super::strategy_dual_quaternion_f64_any(), qq2 in super::strategy_dual_quaternion_f64_any()) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_conjugate_star_linear(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_star_transposes_products(
            qq1 in super::strategy_dual_quaternion_f64_any(),
            qq2 in super::strategy_dual_quaternion_f64_any()
        ) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_conjugate_star_transposes_products(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_bar_conjugate_bar_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_conjugate_bar_conjugate_bar_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_bar_linear(qq1 in super::strategy_dual_quaternion_f64_any(), qq2 in super::strategy_dual_quaternion_f64_any()) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_conjugate_bar_linear(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_bar_preserves_products(
            qq1 in super::strategy_dual_quaternion_f64_any(),
            qq2 in super::strategy_dual_quaternion_f64_any()
        ) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_conjugate_bar_preserves_products(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_cross_conjugate_cross_equals_dual_quaternion(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_conjugate_cross_conjugate_cross_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_cross_linear(qq1 in super::strategy_dual_quaternion_f64_any(), qq2 in super::strategy_dual_quaternion_f64_any()) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_conjugate_cross_linear(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_cross_transposes_products(
            qq1 in super::strategy_dual_quaternion_f64_any(),
            qq2 in super::strategy_dual_quaternion_f64_any()
        ) {
            let qq1: super::DualQuaternion<f64> = qq1;
            let qq2: super::DualQuaternion<f64> = qq2;
            super::prop_dual_quaternion_conjugate_cross_transposes_products(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_bar_conjugate_star_equals_conjugate_cross(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_conjugate_bar_conjugate_star_equals_conjugate_cross(qq)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_bar_conjugate_star_commutes(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_conjugate_bar_conjugate_star_commutes(qq)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_conjugation_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_conjugate_star_conjugate_star_equals_dual_quaternion(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_dual_quaternion_conjugate_star_conjugate_star_equals_dual_quaternion(qq)?
        }

        #[test]
        fn prop_dual_quaternion_conjugate_star_linear(qq1 in super::strategy_dual_quaternion_i32_any(), qq2 in super::strategy_dual_quaternion_i32_any()) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_conjugate_star_linear(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_conjugation_transposes_products(
            qq1 in super::strategy_dual_quaternion_i32_any(),
            qq2 in super::strategy_dual_quaternion_i32_any()
        ) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_conjugate_star_transposes_products(qq1, qq2)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_real_norm_squared_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_real_norm_squared_nonnegative(qq in super::strategy_dual_quaternion_i32_real_norm_squared()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_real_norm_squared_nonnegative(qq)?
        }

        #[test]
        fn prop_real_norm_squared_homogeneous_squared(
            qq in super::strategy_dual_quaternion_i32_real_norm_squared(),
            c in super::strategy_scalar_i32_any()
        ) {
            let qq: super::DualQuaternion<i32> = qq;
            let c: i32 = c;
            super::prop_real_norm_squared_homogeneous_squared(qq, c)?
        }

        #[test]
        fn prop_real_norm_squared_equals_quaternion_norm_squared(qq in super::strategy_dual_quaternion_i32_any()) {
            let qq: super::DualQuaternion<i32> = qq;
            super::prop_real_norm_squared_equals_quaternion_norm_squared(qq)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_real_norm_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_real_norm_nonnegative(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_real_norm_nonnegative(qq)?
        }

        #[test]
        fn prop_real_norm_equals_quaternion_norm(qq in super::strategy_dual_quaternion_f64_any()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_real_norm_equals_quaternion_norm(qq)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_dual_only_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_approx_dual_quaternion_pure_dual_squared_equals_zero(qq in super::strategy_dual_quaternion_f64_dual()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_approx_dual_quaternion_pure_dual_squared_equals_zero(qq, 1e-15)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_i32_real_only_dual_only_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_real_times_dual_is_dual(qq1 in super::strategy_dual_quaternion_i32_real(), qq2 in super::strategy_dual_quaternion_i32_dual()) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_real_times_dual_is_dual(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_dual_times_real_is_dual(qq1 in super::strategy_dual_quaternion_i32_dual(), qq2 in super::strategy_dual_quaternion_i32_real()) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_dual_times_real_is_dual(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_real_times_real_is_real(qq1 in super::strategy_dual_quaternion_i32_real(), qq2 in super::strategy_dual_quaternion_i32_real()) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_real_times_real_is_real(qq1, qq2)?
        }

        #[test]
        fn prop_dual_quaternion_dual_times_dual_is_zero(qq1 in super::strategy_dual_quaternion_i32_dual(), qq2 in super::strategy_dual_quaternion_i32_dual()) {
            let qq1: super::DualQuaternion<i32> = qq1;
            let qq2: super::DualQuaternion<i32> = qq2;
            super::prop_dual_quaternion_dual_times_dual_is_zero(qq1, qq2)?
        }
    }
}

#[cfg(test)]
mod dual_quaternion_f64_rigid_motion_props {
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn prop_dual_quaternion_rotation_conjugate_cross_conjugate_star(qq in super::strategy_dual_quaternion_f64_rotation()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_rotation_conjugate_cross_conjugate_star(qq)?
        }

        #[test]
        fn prop_dual_quaternion_rotation_study_condition(qq in super::strategy_dual_quaternion_f64_rotation()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_rotation_study_condition(qq, 1e-10)?
        }

        #[test]
        fn prop_dual_quaternion_translation_conjugate_cross(qq in super::strategy_dual_quaternion_f64_translation()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_translation_conjugate_cross(qq)?
        }

        #[test]
        fn prop_dual_quaternion_translation_study_condition(qq in super::strategy_dual_quaternion_f64_translation()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_translation_study_condition(qq, 1e-10)?
        }

        #[test]
        fn prop_dual_quaternion_rotation_translation_study_condition(qq in super::strategy_dual_quaternion_f64_rotation_translation()) {
            let qq: super::DualQuaternion<f64> = qq;
            super::prop_dual_quaternion_rotation_translation_study_condition(qq, 1e-10)?
        }
    }
}
