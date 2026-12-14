use crate::matrix::Matrix4x4;
use crate::normed::Normed;
use crate::point::Point3;
use crate::quaternion::Quaternion;
use crate::unit::Unit;
use crate::vector::{
    Vector,
    Vector3,
};
use cglinalg_numeric::{
    SimdCast,
    SimdScalar,
    SimdScalarFloat,
    SimdScalarSigned,
};
use cglinalg_trigonometry::Radians;

use core::fmt;
use core::ops;

/// A stack allocated dual quaternion.
///
/// This data type represents dual quaternions as a pair of quaternions in `[real, dual]` storage
/// order.
///
/// The primary use case for dual quaternions is the compact representation of screw motions.
/// A screw motion is a transformation that combines a translation along and a rotation about
/// the same axis. More precisely, dual quaternions is compactly represent the group `SE(3)` of
/// rigid body transformations (screw motions) using unit dual quaternions that satisfy Study's
/// condition. We say that a dual quaternion `qq` satisfies **Study's condition** provided that
/// `dot(real(qq), dual(qq)) == 0` where `real(qq)` denotes the **real part** of `qq` and
/// `dual(qq)` denotes the **dual part** of `qq`. In particular, the real and dual parts of `qq`
/// are orthogonal as quaternions.
///
/// Dual quaternions have two equivalent forms. They can either be seen as quaternions of
/// **dual numbers**, which are numbers of the form `a + b * eps` where `eps * eps == 0`, or they
/// can be seen as a sum of quaternions `qr + qd * eps` where `eps * eps == 0`. This data type
/// represents dual quaternions in the second form. The tradeoffs with the quaternion
/// representation are
///
/// (1) It cannot suppor transcendental functions of dual quaternions, such as `exp`, `ln`, or
///     `sqrt`, as these require dual numbers or dual vectors as arguments. This data type does
///     not provide those.
/// (2) It cannot support taking the dual quaternion norm, since that is a dual number not a real
///     number. This data type only provides the real semi-norm.
/// (3) Dual quaternion blending cannot normalize pure translations with zero rotational component
///     since the real semi-norm is zero.
///
/// This allows us to define dual quaternions using only machinery based on real-valued scalars
/// instead of having to introduce dual numbers.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DualQuaternion<S> {
    pub real: Quaternion<S>,
    pub dual: Quaternion<S>,
}

impl<S> DualQuaternion<S> {
    /// Construct a new dual quaternion from its real components and its dual components.
    #[inline]
    pub const fn new(qrs: S, qrx: S, qry: S, qrz: S, qds: S, qdx: S, qdy: S, qdz: S) -> Self {
        Self {
            real: Quaternion::new(qrs, qrx, qry, qrz),
            dual: Quaternion::new(qds, qdx, qdy, qdz),
        }
    }

    /// The length of the underlying array storing the dual quaternion components.
    #[inline]
    pub const fn len(&self) -> usize {
        2 * self.real.len()
    }

    /// Tests whether the number of elements in the dual quaternion is zero.
    ///
    /// This function always returns `false`, since a dual quaternion has eight scalar
    /// elements.
    pub const fn is_empty(&self) -> bool {
        self.real.is_empty()
    }

    /// The shape of the underlying array storing the dual quaternion components.
    ///
    /// The shape is the equivalent number of columns and rows of the
    /// array as though it represents a matrix. The order of the descriptions
    /// of the shape of the array is **(rows, columns)**.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (8, 1)
    }

    /// Get a pointer to the underlying array.
    #[inline]
    pub const fn as_ptr(&self) -> *const S {
        self.real.as_ptr()
    }

    /// Get a mutable pointer to the underlying array.
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut S {
        self.real.as_mut_ptr()
    }

    /// Get a slice of the underlying elements of the data type.
    #[inline]
    pub fn as_slice(&self) -> &[S] {
        AsRef::<[S; 8]>::as_ref(self)
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdCast + Copy,
{
    /// Cast a dual quaternion from one type of scalars to another type of scalars.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f32, 2_f32, 3_f32, 4_f32),
    ///     Quaternion::new(5_f32, 6_f32, 7_f32, 8_f32),
    /// );
    /// let expected: Option<DualQuaternion<f64>> = Some(DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::new(5_f64, 6_f64, 7_f64, 8_f64),
    /// ));
    /// let result = dual_quaternion.try_cast::<f64>();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn try_cast<T>(&self) -> Option<DualQuaternion<T>>
    where
        T: SimdCast,
    {
        let qr = self.real.try_cast()?;
        let qd = self.dual.try_cast()?;

        Some(DualQuaternion { real: qr, dual: qd })
    }
}

impl<S> DualQuaternion<S>
where
    S: Copy,
{
    /// Construct a new dual quaternion from its real and dual parts.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::new(5_f64, 6_f64, 7_f64, 8_f64),
    /// );
    ///
    /// assert_eq!(dual_quaternion.real.s,   1_f64);
    /// assert_eq!(dual_quaternion.real.v.x, 2_f64);
    /// assert_eq!(dual_quaternion.real.v.y, 3_f64);
    /// assert_eq!(dual_quaternion.real.v.z, 4_f64);
    /// assert_eq!(dual_quaternion.dual.s,   5_f64);
    /// assert_eq!(dual_quaternion.dual.v.x, 6_f64);
    /// assert_eq!(dual_quaternion.dual.v.y, 7_f64);
    /// assert_eq!(dual_quaternion.dual.v.z, 8_f64);
    /// ```
    #[inline]
    pub fn from_parts(real: Quaternion<S>, dual: Quaternion<S>) -> Self {
        Self { real, dual }
    }

    /// Construct a new dual quaternion from a fill value.
    ///
    /// Every component of the resulting vector will have the same value
    /// supplied by the `value` argument.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let result = DualQuaternion::from_fill(1_f64);
    /// let expected = DualQuaternion::new(1_f64, 1_f64, 1_f64, 1_f64, 1_f64, 1_f64, 1_f64, 1_f64);
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub const fn from_fill(value: S) -> Self {
        Self::new(value, value, value, value, value, value, value, value)
    }

    /// Map an operation on that acts on the components of a quaternion, returning
    /// a dual quaternion whose coordinates are of the new scalar type.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion: DualQuaternion<f32> = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f32, 2_f32, 3_f32, 4_f32),
    ///     Quaternion::new(5_f32, 6_f32, 7_f32, 8_f32),
    /// );
    /// let expected: DualQuaternion<f64> = DualQuaternion::from_parts(
    ///     Quaternion::new(-2_f64, -3_f64, -4_f64, -5_f64),
    ///     Quaternion::new(-6_f64, -7_f64, -8_f64, -9_f64),
    /// );
    /// let result: DualQuaternion<f64> = dual_quaternion.map(|comp| -(comp + 1_f32) as f64);
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn map<T, F>(&self, mut op: F) -> DualQuaternion<T>
    where
        F: FnMut(S) -> T,
    {
        let real = Quaternion::new(
            op(self.real.as_slice()[0]),
            op(self.real.as_slice()[1]),
            op(self.real.as_slice()[2]),
            op(self.real.as_slice()[3]),
        );
        let dual = Quaternion::new(
            op(self.dual.as_slice()[0]),
            op(self.dual.as_slice()[1]),
            op(self.dual.as_slice()[2]),
            op(self.dual.as_slice()[3]),
        );

        DualQuaternion { real, dual }
    }

    /// Get the real part of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let real = Quaternion::from_parts(1_i32, Vector3::new(2_i32, 3_i32, 4_i32));
    /// let dual = Quaternion::from_parts(5_i32, Vector3::new(6_i32, 7_i32, 8_i32));
    /// let dual_quaternion = DualQuaternion::from_parts(real, dual);
    ///
    /// assert_eq!(dual_quaternion.real(), real);
    /// ```
    #[inline]
    pub fn real(&self) -> Quaternion<S> {
        self.real
    }

    /// Get the dual part of a dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let real = Quaternion::from_parts(1_i32, Vector3::new(2_i32, 3_i32, 4_i32));
    /// let dual = Quaternion::from_parts(5_i32, Vector3::new(6_i32, 7_i32, 8_i32));
    /// let dual_quaternion = DualQuaternion::from_parts(real, dual);
    ///
    /// assert_eq!(dual_quaternion.dual(), dual);
    /// ```
    #[inline]
    pub fn dual(&self) -> Quaternion<S> {
        self.dual
    }

    #[inline]
    fn as_vector(&self) -> &Vector<S, 8> {
        unsafe { &*(self.as_ptr() as *const [S; 8] as *const Vector<S, 8>) }
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalar,
{
    /// Returns the unit scalar real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_rs: DualQuaternion<f64> = DualQuaternion::unit_rs();
    ///
    /// assert!(unit_rs.is_real());
    /// assert!(!unit_rs.is_dual());
    /// ```
    #[inline]
    pub fn unit_rs() -> Self {
        Self::from_parts(Quaternion::unit_s(), Quaternion::zero())
    }

    /// Return the **x-axis** unit real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_rx: DualQuaternion<f64> = DualQuaternion::unit_rx();
    ///
    /// assert!(unit_rx.is_real());
    /// assert!(!unit_rx.is_dual());
    /// ```
    #[inline]
    pub fn unit_rx() -> Self {
        Self::from_parts(Quaternion::unit_x(), Quaternion::zero())
    }

    /// Returns the **y-axis** unit real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_ry: DualQuaternion<f64> = DualQuaternion::unit_ry();
    ///
    /// assert!(unit_ry.is_real());
    /// assert!(!unit_ry.is_dual());
    /// ```
    #[inline]
    pub fn unit_ry() -> Self {
        Self::from_parts(Quaternion::unit_y(), Quaternion::zero())
    }

    /// Returns the **z-axis** unit real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_rz: DualQuaternion<f64> = DualQuaternion::unit_rz();
    ///
    /// assert!(unit_rz.is_real());
    /// assert!(!unit_rz.is_dual());
    /// ```
    #[inline]
    pub fn unit_rz() -> Self {
        Self::from_parts(Quaternion::unit_z(), Quaternion::zero())
    }

    /// Returns the unit scalar dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_ds: DualQuaternion<f64> = DualQuaternion::unit_ds();
    ///
    /// assert!(!unit_ds.is_real());
    /// assert!(unit_ds.is_dual());
    /// ```
    #[inline]
    pub fn unit_ds() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_s())
    }

    /// Return the **x-axis** unit dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_dx: DualQuaternion<f64> = DualQuaternion::unit_dx();
    ///
    /// assert!(!unit_dx.is_real());
    /// assert!(unit_dx.is_dual());
    /// ```
    #[inline]
    pub fn unit_dx() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_x())
    }

    /// Returns the **y-axis** unit dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_dy: DualQuaternion<f64> = DualQuaternion::unit_dy();
    ///
    /// assert!(!unit_dy.is_real());
    /// assert!(unit_dy.is_dual());
    /// ```
    #[inline]
    pub fn unit_dy() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_y())
    }

    /// Returns the **z-axis** unit dual-only dual quaternion.
    ///
    /// A dual-only dual quaternion is a dual quaternion with zero real part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let unit_dz: DualQuaternion<f64> = DualQuaternion::unit_dz();
    ///
    /// assert!(!unit_dz.is_real());
    /// assert!(unit_dz.is_dual());
    /// ```
    #[inline]
    pub fn unit_dz() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::unit_z())
    }

    /// Construct a zero dual quaternion.
    ///
    /// A zero dual quaternion is a dual quaternion `zero` such that given another
    /// dual quaternion `qq`
    ///
    /// ```text
    /// qq + zero == zero + qq = qq
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::DualQuaternion;
    /// #
    /// let zero_dual_quat = DualQuaternion::zero();
    /// let dual_quaternion = DualQuaternion::new(
    ///     1_f64, 2_f64, 3_f64, 4_f64,
    ///     1_f64, 2_f64, 3_f64, 4_f64,
    /// );
    ///
    /// assert_eq!(zero_dual_quat + dual_quaternion, dual_quaternion);
    /// assert_eq!(dual_quaternion + zero_dual_quat, dual_quaternion);
    /// ```
    #[inline]
    pub fn zero() -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::zero())
    }

    /// Determine whether a dual quaternion is the zero dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let zero_dual_quat: DualQuaternion<i32> = DualQuaternion::zero();
    /// let real_dual_quat = DualQuaternion::from_real(Quaternion::from_real(1_i32));
    /// let dual_dual_quat = DualQuaternion::from_dual(Quaternion::from_pure(Vector3::new(2_i32, 3_i32, 4_i32)));
    ///
    /// assert!(zero_dual_quat.is_zero());
    /// assert!(!real_dual_quat.is_zero());
    /// assert!(!dual_dual_quat.is_zero());
    ///
    /// let dual_quat = real_dual_quat + dual_dual_quat;
    ///
    /// assert!(!dual_quat.is_zero());
    /// ```
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.real.is_zero() && self.dual.is_zero()
    }

    /// Construct the multiplicative identity dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let identity = DualQuaternion::identity();
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    /// );
    ///
    /// assert_eq!(identity * dual_quaternion, dual_quaternion);
    /// assert_eq!(dual_quaternion * identity, dual_quaternion);
    /// ```
    #[inline]
    pub fn identity() -> Self {
        Self::from_parts(Quaternion::identity(), Quaternion::zero())
    }

    /// Construct the multiplicative identity dual quaternion.
    ///
    /// This is a synonym for [`DualQuaternion::identity`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let one = DualQuaternion::one();
    /// let dual_quaternion = DualQuaternion::from_real(Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64));
    ///
    /// assert_eq!(one * dual_quaternion, dual_quaternion);
    /// assert_eq!(dual_quaternion * one, dual_quaternion);
    /// ```
    #[inline]
    pub fn one() -> Self {
        Self::identity()
    }

    /// Determine whether a dual quaternion is equal to the identity dual quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let identity: DualQuaternion<f64> = DualQuaternion::identity();
    /// assert!(identity.is_identity());
    ///
    /// let real_unit_x: DualQuaternion<f64> = DualQuaternion::from_real(Quaternion::unit_x());
    /// assert!(!real_unit_x.is_identity());
    ///
    /// let real_unit_y: DualQuaternion<f64> = DualQuaternion::from_real(Quaternion::unit_y());
    /// assert!(!real_unit_y.is_identity());
    ///
    /// let real_unit_z: DualQuaternion<f64> = DualQuaternion::from_real(Quaternion::unit_z());
    /// assert!(!real_unit_z.is_identity());
    ///
    /// let dual_id: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::identity());
    /// assert!(!dual_id.is_identity());
    ///
    /// let dual_unit_x: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::unit_x());
    /// assert!(!dual_unit_x.is_identity());
    ///
    /// let dual_unit_y: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::unit_y());
    /// assert!(!dual_unit_y.is_identity());
    ///
    /// let dual_unit_z: DualQuaternion<f64> = DualQuaternion::from_dual(Quaternion::unit_z());
    /// assert!(!dual_unit_z.is_identity());
    /// ```
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.real.is_identity() && self.dual.is_zero()
    }

    /// Check whether a dual quaternion is a real-only dual quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let real_dual_quat = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(2_f64, 3_f64, 4_f64)),
    ///     Quaternion::zero(),
    /// );
    ///
    /// assert!(real_dual_quat.is_real());
    ///
    /// let not_real_dual_quat = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(2_f64, 3_f64, 4_f64)),
    ///     Quaternion::identity(),
    /// );
    ///
    /// assert!(!not_real_dual_quat.is_real());
    /// ```
    ///
    /// Rotating about the origin with a real-only dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{Angle, Radians};
    /// #
    /// let quaternion: Quaternion<f64> = Quaternion::from_axis_angle(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     Radians::full_turn_div_4(),
    /// );
    /// #
    /// # assert_eq!(quaternion.norm(), 1_f64);
    /// #
    /// let dual_quaternion = DualQuaternion::from_real(quaternion);
    /// #
    /// # assert!(dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// # assert_eq!(dual_quaternion.real_norm(), 1_f64);
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let point: Vector3<f64> = Vector3::unit_x();
    /// // p1_hat = 1 + p * eps
    /// let dual_point = DualQuaternion::from_parts(Quaternion::identity(), Quaternion::from_pure(point));
    /// #
    /// # assert!(!dual_point.is_real());
    /// # assert!(!dual_point.is_dual());
    /// # assert_eq!(dual_point.real_norm(), 1_f64);
    /// #
    /// // p2_hat = qq * p1 * conjugate_star(qq)
    /// let new_dual_point = dual_quaternion * dual_point * dual_quaternion.conjugate_star();
    /// #
    /// # assert!(!new_dual_point.is_real());
    /// # assert!(!new_dual_point.is_real());
    /// # assert_eq!(new_dual_point.real_norm(), 1_f64);
    /// #
    ///
    /// let expected = Vector3::unit_y();
    /// let result = new_dual_point.dual.vector();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn is_real(&self) -> bool {
        self.dual.is_zero()
    }

    /// Check whether a dual quaternion is a dual-only dual quaternion.
    ///
    /// A dual quaternion is a dual-only dual quaternion if it has zero real part.
    /// More formally, a **dual-only** dual quaternion is a dual quaternion `qq` of the form
    ///
    /// ```text
    /// qq := 0 + qd * eps
    /// ```
    ///
    /// where `qd` is a quaternion, `eps` is the unit dual-only dual quaternion that squares to
    /// zero, i.e. `eps * eps == 0`. Every dual-only dual quaternion has real semi-norm zero.
    ///
    /// # Examples
    ///
    /// Distinguishing a dual-only dual quaternion from another kind of dual quaternion.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let pure_dual = DualQuaternion::from_parts(
    ///     Quaternion::from_real(0_f64),
    ///     Quaternion::from_parts(0_f64, Vector3::unit_z()),
    /// );
    ///
    /// assert!(pure_dual.is_dual());
    ///
    /// let not_pure_dual = DualQuaternion::from_parts(
    ///     Quaternion::from_real(1_f64),
    ///     Quaternion::from_parts(0_f64, Vector3::unit_z()),
    /// );
    ///
    /// assert!(!not_pure_dual.is_dual());
    /// ```
    ///
    /// Dual-only dual quaternions have real semi-norm zero, and square to zero.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{Angle, Radians};
    /// #
    /// let quaternion = Quaternion::from_polar_decomposition(
    ///     2_f64,
    ///     Radians::full_turn_div_4(),
    ///     &Unit::from_value(Vector3::unit_z()),
    /// );
    /// #
    /// # assert_eq!(quaternion.norm(), 2_f64);
    /// #
    /// let real_only_dual_quaternion = DualQuaternion::from_real(quaternion);
    /// let dual_only_dual_quaternion = DualQuaternion::from_dual(quaternion);
    /// let zero_dual_quaternion = DualQuaternion::zero();
    ///
    /// assert!(dual_only_dual_quaternion.is_dual());
    /// assert!(!dual_only_dual_quaternion.is_real());
    /// assert!(!real_only_dual_quaternion.is_dual());
    /// assert!(real_only_dual_quaternion.is_real());
    ///
    /// assert_eq!(real_only_dual_quaternion.real_norm(), 2_f64);
    /// assert_eq!(dual_only_dual_quaternion.real_norm(), 0_f64);
    /// assert_eq!(dual_only_dual_quaternion * dual_only_dual_quaternion, zero_dual_quaternion);
    /// ```
    #[inline]
    pub fn is_dual(&self) -> bool {
        self.real.is_zero()
    }

    /// Construct a real-only dual quaternion from a quaternion.
    ///
    /// A real-only dual quaternion is a dual quaternion with zero dual part.
    /// More formally, a **real-only** dual quaternion is a dual quaternion `qq` of the form
    ///
    /// ```text
    /// qq := qr + 0 * eps
    /// ```
    ///
    /// where `qd` is a quaternion, `eps` is the unit dual-only dual quaternion that squares to
    /// zero, i.e. `eps * eps == 0`. Every dual-only dual quaternion has real semi-norm zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_real(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    ///
    /// assert!(dual_quaternion.is_real());
    /// assert!(!dual_quaternion.is_dual());
    /// ```
    ///
    /// Rotating about the origin with a real-only dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{Angle, Radians};
    /// #
    /// let quaternion: Quaternion<f64> = Quaternion::from_axis_angle(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     Radians::full_turn_div_4(),
    /// );
    /// #
    /// # assert_eq!(quaternion.norm(), 1_f64);
    /// #
    /// let dual_quaternion = DualQuaternion::from_real(quaternion);
    /// #
    /// # assert!(dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// # assert_eq!(dual_quaternion.real_norm(), 1_f64);
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let point: Vector3<f64> = Vector3::unit_x();
    /// // p1_hat = 1 + p * eps
    /// let dual_point = DualQuaternion::from_parts(Quaternion::identity(), Quaternion::from_pure(point));
    /// #
    /// # assert!(!dual_point.is_real());
    /// # assert!(!dual_point.is_dual());
    /// # assert_eq!(dual_point.real_norm(), 1_f64);
    /// #
    /// // p2_hat = qq * p1 * conjugate_star(qq)
    /// let new_dual_point = dual_quaternion * dual_point * dual_quaternion.conjugate_star();
    /// #
    /// # assert!(!new_dual_point.is_real());
    /// # assert!(!new_dual_point.is_real());
    /// # assert_eq!(new_dual_point.real_norm(), 1_f64);
    /// #
    ///
    /// let expected = Vector3::unit_y();
    /// let result = new_dual_point.dual.vector();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn from_real(real: Quaternion<S>) -> Self {
        Self::from_parts(real, Quaternion::zero())
    }

    /// Construct a dual-only dual quaternion from a quaternion.
    ///
    /// A dual quaternion is a dual-only dual quaternion if it has zero real part.
    /// More formally, a **dual-only** dual quaternion is a dual quaternion `qq` of the form
    ///
    /// ```text
    /// qq := 0 + qd * eps
    /// ```
    ///
    /// where `qd` is a quaternion, `eps` is the unit dual-only dual quaternion that squares to
    /// zero, i.e. `eps * eps == 0`. Every dual-only dual quaternion has real semi-norm zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_dual(Quaternion::new(1_i32, 2_i32, 3_i32, 4_i32));
    ///
    /// assert!(dual_quaternion.is_dual());
    /// assert!(!dual_quaternion.is_real());
    /// ```
    ///
    /// Dual-only dual quaternions have real semi-norm zero, and square to zero.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{Angle, Radians};
    /// #
    /// let quaternion = Quaternion::from_polar_decomposition(
    ///     2_f64,
    ///     Radians::full_turn_div_4(),
    ///     &Unit::from_value(Vector3::unit_z()),
    /// );
    /// #
    /// # assert_eq!(quaternion.norm(), 2_f64);
    /// #
    /// let real_only_dual_quaternion = DualQuaternion::from_real(quaternion);
    /// let dual_only_dual_quaternion = DualQuaternion::from_dual(quaternion);
    /// let zero_dual_quaternion = DualQuaternion::zero();
    ///
    /// assert!(dual_only_dual_quaternion.is_dual());
    /// assert!(!dual_only_dual_quaternion.is_real());
    /// assert!(!real_only_dual_quaternion.is_dual());
    /// assert!(real_only_dual_quaternion.is_real());
    ///
    /// assert_eq!(real_only_dual_quaternion.real_norm(), 2_f64);
    /// assert_eq!(dual_only_dual_quaternion.real_norm(), 0_f64);
    /// assert_eq!(dual_only_dual_quaternion * dual_only_dual_quaternion, zero_dual_quaternion);
    /// ```
    #[inline]
    pub fn from_dual(dual: Quaternion<S>) -> Self {
        Self::from_parts(Quaternion::zero(), dual)
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalar,
{
    /// Construct a new dual quaternion from a vector.
    ///
    /// The method returns a dual quaternion whose real component is the zero quaternion, and whose
    /// dual component is a pure quaternion. In particular, a vector `v` lifted into a dual
    /// quaternion has the form `qq := 0 + (0 + v) * eps`, where `0 + v` is the vector `v` lifted
    /// into a pure quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let vector = Vector3::new(1_i32, 2_i32, 3_i32);
    /// let dual_vector = DualQuaternion::new_dual_vector(vector);
    /// #
    /// # assert!(!dual_vector.is_real());
    /// # assert!(dual_vector.is_dual());
    /// # assert_eq!(dual_vector.real_norm_squared(), 0_i32);
    /// #
    /// assert_eq!(dual_vector.real, Quaternion::zero());
    /// assert_eq!(dual_vector.dual, Quaternion::from_pure(vector));
    /// ```
    #[inline]
    pub fn new_dual_vector(vector: Vector3<S>) -> Self {
        Self::from_parts(Quaternion::zero(), Quaternion::from_pure(vector))
    }

    /// Construct a new dual quaternion from a vector.
    ///
    /// The method returns a dual quaternion whose real component is the identity quaternion, and
    /// whose dual component is a pure quaternion. In particular, a point `p` lifted into a dual
    /// quaternion has the form `qq := 1 + (0 + p) * eps`, where `0 + p` is the point `p` lifted
    /// into a pure quaternion.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Vector3,
    /// # };
    /// #
    /// let point = Point3::new(1_i32, 2_i32, 3_i32);
    /// let dual_point = DualQuaternion::new_dual_point(point);
    /// #
    /// # assert!(!dual_point.is_real());
    /// # assert!(!dual_point.is_dual());
    /// # assert_eq!(dual_point.real_norm_squared(), 1_i32);
    /// #
    /// assert_eq!(dual_point.real, Quaternion::identity());
    /// assert_eq!(dual_point.dual, Quaternion::new(0_i32, point[0], point[1], point[2]));
    /// ```
    #[inline]
    pub fn new_dual_point(point: Point3<S>) -> Self {
        let real = Quaternion::identity();
        let dual = Quaternion::new(S::zero(), point[0], point[1], point[2]);

        Self::from_parts(real, dual)
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    /// Construct a dual quaternion corresponding to a translation operation.
    ///
    /// The resulting dual quaternion is equivalent to an operation that displaces a point `p`
    /// to a point `p + v` by a translation vector `v`.
    ///
    /// # Examples
    ///
    /// Translating a point moves the point by the displacement vector amount.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Vector3,
    /// # };
    /// #
    /// let vector = 7_f64 * Vector3::unit_z();
    /// let translation = DualQuaternion::from_translation(&vector);
    /// #
    /// # assert!(!translation.is_real());
    /// # assert!(!translation.is_dual());
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// # assert_eq!(translation.real.dot(&translation.dual), 0_f64);
    /// # assert_eq!(translation.conjugate_cross(), translation);
    /// #
    /// let point = Point3::new(1_f64, -1_f64, -1_f64);
    /// let dual_point = DualQuaternion::new_dual_point(point);
    /// let expected = Point3::from_vector(&Vector3::new(1_f64, -1_f64, 6_f64));
    /// #
    /// # assert!(!dual_point.is_real());
    /// # assert!(!dual_point.is_dual());
    /// # assert_eq!(dual_point.real_norm(), 1_f64);
    /// #
    /// let dual_result = translation * dual_point * translation;
    /// #
    /// # assert!(!dual_result.is_dual());
    /// # assert_eq!(dual_result.real_norm(), 1_f64);
    /// # assert_eq!(dual_result.real, Quaternion::identity());
    /// # assert_eq!(dual_result.dual, Quaternion::from_pure(Vector3::new(expected[0], expected[1], expected[2])));
    /// #
    /// let result = Point3::from_vector(&dual_result.dual.vector());
    ///
    /// assert_eq!(result, expected);
    /// assert_eq!(result, point + vector);
    /// ```
    ///
    /// Translating a vector does not move the vector.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let vector = 7_f64 * Vector3::unit_z();
    /// let translation = DualQuaternion::from_translation(&vector);
    /// #
    /// # assert!(!translation.is_real());
    /// # assert!(!translation.is_dual());
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// # assert_eq!(translation.real.dot(&translation.dual), 0_f64);
    /// # assert_eq!(translation.conjugate_cross(), translation);
    /// #
    /// let vector = Vector3::new(1_f64, -1_f64, -1_f64);
    /// let dual_vector = DualQuaternion::new_dual_vector(vector);
    /// let expected = vector;
    /// #
    /// # assert!(!dual_vector.is_real());
    /// # assert!(dual_vector.is_dual());
    /// # assert_eq!(dual_vector.real_norm(), 0_f64);
    /// #
    /// let dual_result = translation * dual_vector * translation;
    /// #
    /// # assert!(dual_result.is_dual());
    /// # assert_eq!(dual_result.real_norm(), 0_f64);
    /// # assert_eq!(dual_result.real, Quaternion::zero());
    /// # assert_eq!(dual_result.dual, Quaternion::from_pure(vector));
    /// #
    /// let result = dual_result.dual.vector();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn from_translation(translation: &Vector3<S>) -> Self {
        let one = S::one();
        let two = one + one;
        let one_half = one / two;
        Self::from_parts(Quaternion::identity(), Quaternion::from_pure(translation * one_half))
    }

    /// Convert a dual quaternion into an affine matrix.
    ///
    /// The matrix returned by this method is geometrically meaningful only when the provided
    /// dual quaternion is a unit dual quaternion satisfying Study's condition.
    ///
    /// Let `qq := qr + qd * eps` be a dual quaternion, let `qr := q_rs + [q_rx, q_ry, q_rz]`
    /// be the real part of `qq`, and let `qd := q_ds + [q_dx, q_dy, q_dz]` be the dual part of
    /// `qq`. This method computes a 4x4 homogeneous matrix of the form
    ///
    /// ```text
    /// M := [ R    t ]
    ///      [ 0^T  1 ]
    /// ```
    ///
    /// where
    ///
    /// ```text
    /// t := 2 * qd * conjugate(qr)
    ///      [ 2 * (q_dx * q_rs - q_ds * q_rx + q_dz * q_ry - q_dy * q_rz) ]
    ///   == [ 2 * (q_dy * q_rs - q_dz * q_rx - q_ds * q_ry + q_dx * q_rz) ]
    ///      [ 2 * (q_dz * q_rs + q_dy * q_rx - q_dx * q_ry - q_ds * q_rz) ]
    /// ```
    ///
    /// where `conjugate(qr)` denotes the conjugate of the quaternion `qr` and
    ///
    /// ```text
    ///      [ R_00  R_10  R_20 ]
    /// R := [ R_01  R_11  R_21 ]
    ///      [ R_02  R_12  R_22 ]
    ///
    ///      [ 1 - 2 * (q_ry * q_ry + q_rz * q_rz)  2 * (q_rx * q_ry - q_rs * q_rz)      2 * (q_rs * q_ry + q_rx * q_rz)     ]
    ///   == [ 2 * (q_rx * q_ry + q_rs * q_rz)      1 - 2 * (q_rx * q_rx + q_rz * q_rz)  2 * (q_ry * q_rz - q_rs * q_rx)     ].
    ///      [ 2 * (q_rx * q_rz - q_rs * q_ry)      2 * (q_rs * q_rx + q_ry * q_rz)      1 - 2 * (q_rx * q_rx + q_ry * q_ry) ]
    /// ```
    ///
    /// In particular, `R` is the Euler-Rodrigues formula for transforming a unit quaternion into
    /// a rotation matrix. The matrix `M` has the form of an affine transformation, which is
    /// geometrically meaningful for unit dual quaternions satisfying Study's condition. Let `qq`
    /// now be a unit dual quaternion. We say that `qq` **satisfies Study's condition** provided
    /// that
    ///
    /// ```text
    /// dot(real(qq), dual(qq)) == 0.
    /// ```
    ///
    /// When the unit dual quaternion `qq` satisfies Study's condition, the real and dual
    /// components of `qq` are given as follows:
    ///
    /// ```text
    /// qq == qr + qd * eps == qr + ((1 / 2) * qt * qr) * eps
    /// ```
    ///
    /// where `eps` denotes the nilpotent dual component such that `eps * eps == 0`, the real part
    /// `qr` is a quaternion representing a rotation, and `qt := 0 + v` is a pure quaternion
    /// representing a translation. The matrix `M` resulting from this method is thus an affine
    /// transformation matrix. The submatrix `R` is given by the Euler-Rodigues formula, and the
    /// translation part `t` has the form
    ///
    /// ```text
    /// t := 2 * qd * conjugate(qr)
    ///   == 2 * (1 / 2) * qt * qr * conjugate(qr)
    ///   == 2 * (1 / 2) * qt * qr * (conjugate(qr) / |qr|^2)
    ///   == 2 * (1 / 2) * qt * qr * inverse(qr)
    ///   == (2 * (1 / 2)) * qt * (qr * inverse(qr))
    ///   == qt
    ///   == 0 + v
    ///   == v
    /// ```
    ///
    /// and thus in the case of the unit dual quaternion, the `t` part is a vector, and thus
    /// the whole matrix `M` is an affine transformation matrix.
    ///
    /// # Examples
    ///
    /// Converting a dual quaternion representing a pure translation to a matrix.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Matrix4x4,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let vector = Vector3::new(1_f64, 2_f64, 3_f64);
    /// let dual_quaternion = DualQuaternion::from_translation(&vector);
    /// #
    /// # assert_eq!(dual_quaternion.real_norm(), 1_f64);
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let expected = Matrix4x4::new(
    ///     1_f64,     0_f64,     0_f64,     0_f64,
    ///     0_f64,     1_f64,     0_f64,     0_f64,
    ///     0_f64,     0_f64,     1_f64,     0_f64,
    ///     vector[0], vector[1], vector[2], 1_f64,
    /// );
    /// let result = dual_quaternion.to_affine_matrix();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Converting a dual quaternion representing a pure rotation to a matrix.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Matrix4x4,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_3);
    /// let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert_relative_eq!(
    /// #     dual_quaternion.real_norm(),
    /// #     1_f64,
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let cos_pi_over_3 = 1_f64 / 2_f64;
    /// let sin_pi_over_3 = f64::sqrt(3_f64) / 2_f64;
    /// #
    /// # assert_relative_eq!(
    /// #     cos_pi_over_3,
    /// #     f64::cos(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_relative_eq!(
    /// #     sin_pi_over_3,
    /// #     f64::sin(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// #
    /// let expected = Matrix4x4::new(
    ///      cos_pi_over_3, sin_pi_over_3, 0_f64, 0_f64,
    ///     -sin_pi_over_3, cos_pi_over_3, 0_f64, 0_f64,
    ///      0_f64,         0_f64,         1_f64, 0_f64,
    ///      0_f64,         0_f64,         0_f64, 1_f64,
    /// );
    /// let result = dual_quaternion.to_affine_matrix();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Converting a dual quaternion representing a screw transformation to a matrix.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Matrix4x4,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_3);
    /// let vector = Vector3::new(0_f64, 0_f64, 5_f64);
    /// let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    /// #
    /// # assert_relative_eq!(
    /// #     dual_quaternion.real_norm(),
    /// #     1_f64,
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let cos_pi_over_3 = 1_f64 / 2_f64;
    /// let sin_pi_over_3 = f64::sqrt(3_f64) / 2_f64;
    /// #
    /// # assert_relative_eq!(
    /// #     cos_pi_over_3,
    /// #     f64::cos(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_relative_eq!(
    /// #     sin_pi_over_3,
    /// #     f64::sin(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// #
    /// let expected = Matrix4x4::new(
    ///      cos_pi_over_3, sin_pi_over_3, 0_f64,     0_f64,
    ///     -sin_pi_over_3, cos_pi_over_3, 0_f64,     0_f64,
    ///      0_f64,         0_f64,         1_f64,     0_f64,
    ///      vector[0],     vector[1],     vector[2], 1_f64,
    /// );
    /// let result = dual_quaternion.to_affine_matrix();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[rustfmt::skip]
    #[inline]
    pub fn to_affine_matrix(&self) -> Matrix4x4<S> {
        let q_rs = self.real[0];
        let q_rx = self.real[1];
        let q_ry = self.real[2];
        let q_rz = self.real[3];
        let q_ds = self.dual[0];
        let q_dx = self.dual[1];
        let q_dy = self.dual[2];
        let q_dz = self.dual[3];
        let zero = S::zero();
        let one = S::one();
        let two = one + one;

        let c0r0 = one - two * q_ry * q_ry - two * q_rz * q_rz;
        let c0r1 = two * (q_rx * q_ry + q_rs * q_rz);
        let c0r2 = two * (-q_rs * q_ry + q_rx * q_rz);
        let c0r3 = zero;

        let c1r0 = two * (q_rx * q_ry - q_rs * q_rz);
        let c1r1 = one - two * q_rx * q_rx - two * q_rz * q_rz;
        let c1r2 = two * (q_rs * q_rx + q_ry * q_rz);
        let c1r3 = zero;

        let c2r0 = two * (q_rs * q_ry + q_rx * q_rz);
        let c2r1 = two * (-q_rs * q_rx + q_ry * q_rz);
        let c2r2 = one - two * q_rx * q_rx - two * q_ry * q_ry;
        let c2r3 = zero;

        let c3r0 = two * (q_dx * q_rs - q_ds * q_rx + q_dz * q_ry - q_dy * q_rz);
        let c3r1 = two * (q_dy * q_rs - q_dz * q_rx - q_ds * q_ry + q_dx * q_rz);
        let c3r2 = two * (q_dz * q_rs + q_dy * q_rx - q_dx * q_ry - q_ds * q_rz);
        let c3r3 = one;

        Matrix4x4::new(
            c0r0, c0r1, c0r2, c0r3,
            c1r0, c1r1, c1r2, c1r3,
            c2r0, c2r1, c2r2, c2r3,
            c3r0, c3r1, c3r2, c3r3,
        )
    }

    /// Convert a dual quaternion into an affine matrix.
    ///
    /// The matrix returned by this method is geometrically meaningful only when the provided
    /// dual quaternion is a unit dual quaternion satisfying Study's condition.
    ///
    /// Let `qq := qr + qd * eps` be a dual quaternion, let `qr := q_rs + [q_rx, q_ry, q_rz]`
    /// be the real part of `qq`, and let `qd := q_ds + [q_dx, q_dy, q_dz]` be the dual part of
    /// `qq`. This method computes a 4x4 homogeneous matrix of the form
    ///
    /// ```text
    /// M := [ R    t ]
    ///      [ 0^T  1 ]
    /// ```
    ///
    /// where
    ///
    /// ```text
    /// t := 2 * qd * conjugate(qr)
    ///      [ 2 * (q_dx * q_rs - q_ds * q_rx + q_dz * q_ry - q_dy * q_rz) ]
    ///   == [ 2 * (q_dy * q_rs - q_dz * q_rx - q_ds * q_ry + q_dx * q_rz) ]
    ///      [ 2 * (q_dz * q_rs + q_dy * q_rx - q_dx * q_ry - q_ds * q_rz) ]
    /// ```
    ///
    /// where `conjugate(qr)` denotes the conjugate of the quaternion `qr` and
    ///
    /// ```text
    ///      [ R_00  R_10  R_20 ]
    /// R := [ R_01  R_11  R_21 ]
    ///      [ R_02  R_12  R_22 ]
    ///
    ///      [ 1 - 2 * (q_ry * q_ry + q_rz * q_rz)  2 * (q_rx * q_ry - q_rs * q_rz)      2 * (q_rs * q_ry + q_rx * q_rz)     ]
    ///   == [ 2 * (q_rx * q_ry + q_rs * q_rz)      1 - 2 * (q_rx * q_rx + q_rz * q_rz)  2 * (q_ry * q_rz - q_rs * q_rx)     ].
    ///      [ 2 * (q_rx * q_rz - q_rs * q_ry)      2 * (q_rs * q_rx + q_ry * q_rz)      1 - 2 * (q_rx * q_rx + q_ry * q_ry) ]
    /// ```
    ///
    /// In particular, `R` is the Euler-Rodrigues formula for transforming a unit quaternion into
    /// a rotation matrix. The matrix `M` has the form of an affine transformation, which is
    /// geometrically meaningful for unit dual quaternions satisfying Study's condition. Let `qq`
    /// now be a unit dual quaternion. We say that `qq` **satisfies Study's condition** provided
    /// that
    ///
    /// ```text
    /// dot(real(qq), dual(qq)) == 0.
    /// ```
    ///
    /// When the unit dual quaternion `qq` satisfies Study's condition, the real and dual
    /// components of `qq` are given as follows:
    ///
    /// ```text
    /// qq == qr + qd * eps == qr + ((1 / 2) * qt * qr) * eps
    /// ```
    ///
    /// where `eps` denotes the nilpotent dual component such that `eps * eps == 0`, the real part
    /// `qr` is a quaternion representing a rotation, and `qt := 0 + v` is a pure quaternion
    /// representing a translation. The matrix `M` resulting from this method is thus an affine
    /// transformation matrix. The submatrix `R` is given by the Euler-Rodigues formula, and the
    /// translation part `t` has the form
    ///
    /// ```text
    /// t := 2 * qd * conjugate(qr)
    ///   == 2 * (1 / 2) * qt * qr * conjugate(qr)
    ///   == 2 * (1 / 2) * qt * qr * (conjugate(qr) / |qr|^2)
    ///   == 2 * (1 / 2) * qt * qr * inverse(qr)
    ///   == (2 * (1 / 2)) * qt * (qr * inverse(qr))
    ///   == qt
    ///   == 0 + v
    ///   == v
    /// ```
    ///
    /// and thus in the case of the unit dual quaternion, the `t` part is a vector, and thus
    /// the whole matrix `M` is an affine transformation matrix.
    ///
    /// # Examples
    ///
    /// Converting a dual quaternion representing a pure translation to a matrix.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Matrix4x4,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let vector = Vector3::new(1_f64, 2_f64, 3_f64);
    /// let dual_quaternion = DualQuaternion::from_translation(&vector);
    /// #
    /// # assert_eq!(dual_quaternion.real_norm(), 1_f64);
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let expected = Matrix4x4::new(
    ///     1_f64,     0_f64,     0_f64,     0_f64,
    ///     0_f64,     1_f64,     0_f64,     0_f64,
    ///     0_f64,     0_f64,     1_f64,     0_f64,
    ///     vector[0], vector[1], vector[2], 1_f64,
    /// );
    /// let mut result = Matrix4x4::zero();
    /// dual_quaternion.to_affine_matrix_mut(&mut result);
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Converting a dual quaternion representing a pure rotation to a matrix.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Matrix4x4,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_3);
    /// let dual_quaternion = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert_relative_eq!(
    /// #     dual_quaternion.real_norm(),
    /// #     1_f64,
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let cos_pi_over_3 = 1_f64 / 2_f64;
    /// let sin_pi_over_3 = f64::sqrt(3_f64) / 2_f64;
    /// #
    /// # assert_relative_eq!(
    /// #     cos_pi_over_3,
    /// #     f64::cos(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_relative_eq!(
    /// #     sin_pi_over_3,
    /// #     f64::sin(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// #
    /// let expected = Matrix4x4::new(
    ///      cos_pi_over_3, sin_pi_over_3, 0_f64, 0_f64,
    ///     -sin_pi_over_3, cos_pi_over_3, 0_f64, 0_f64,
    ///      0_f64,         0_f64,         1_f64, 0_f64,
    ///      0_f64,         0_f64,         0_f64, 1_f64,
    /// );
    /// let mut result = Matrix4x4::zero();
    /// dual_quaternion.to_affine_matrix_mut(&mut result);
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Converting a dual quaternion representing a screw transformation to a matrix.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Matrix4x4,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_3);
    /// let vector = Vector3::new(0_f64, 0_f64, 5_f64);
    /// let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, angle, &vector);
    /// #
    /// # assert_relative_eq!(
    /// #     dual_quaternion.real_norm(),
    /// #     1_f64,
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let cos_pi_over_3 = 1_f64 / 2_f64;
    /// let sin_pi_over_3 = f64::sqrt(3_f64) / 2_f64;
    /// #
    /// # assert_relative_eq!(
    /// #     cos_pi_over_3,
    /// #     f64::cos(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// # assert_relative_eq!(
    /// #     sin_pi_over_3,
    /// #     f64::sin(f64::consts::FRAC_PI_3),
    /// #     abs_diff_all <= <f64>::EPSILON,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// #
    /// let expected = Matrix4x4::new(
    ///      cos_pi_over_3, sin_pi_over_3, 0_f64,     0_f64,
    ///     -sin_pi_over_3, cos_pi_over_3, 0_f64,     0_f64,
    ///      0_f64,         0_f64,         1_f64,     0_f64,
    ///      vector[0],     vector[1],     vector[2], 1_f64,
    /// );
    /// let mut result = Matrix4x4::zero();
    /// dual_quaternion.to_affine_matrix_mut(&mut result);
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[allow(clippy::wrong_self_convention)]
    #[rustfmt::skip]
    #[inline]
    pub fn to_affine_matrix_mut(&self, matrix: &mut Matrix4x4<S>) {
        let q_rs = self.real[0];
        let q_rx = self.real[1];
        let q_ry = self.real[2];
        let q_rz = self.real[3];
        let q_ds = self.dual[0];
        let q_dx = self.dual[1];
        let q_dy = self.dual[2];
        let q_dz = self.dual[3];
        let zero = S::zero();
        let one = S::one();
        let two = one + one;

        matrix.c0r0 = one - two * q_ry * q_ry - two * q_rz * q_rz;
        matrix.c0r1 = two * (q_rx * q_ry + q_rs * q_rz);
        matrix.c0r2 = two * (-q_rs * q_ry + q_rx * q_rz);
        matrix.c0r3 = zero;

        matrix.c1r0 = two * (q_rx * q_ry - q_rs * q_rz);
        matrix.c1r1 = one - two * q_rx * q_rx - two * q_rz * q_rz;
        matrix.c1r2 = two * (q_rs * q_rx + q_ry * q_rz);
        matrix.c1r3 = zero;

        matrix.c2r0 = two * (q_rs * q_ry + q_rx * q_rz);
        matrix.c2r1 = two * (-q_rs * q_rx + q_ry * q_rz);
        matrix.c2r2 = one - two * q_rx * q_rx - two * q_ry * q_ry;
        matrix.c2r3 = zero;

        matrix.c3r0 = two * (q_dx * q_rs - q_ds * q_rx + q_dz * q_ry - q_dy * q_rz);
        matrix.c3r1 = two * (q_dy * q_rs - q_dz * q_rx - q_ds * q_ry + q_dx * q_rz);
        matrix.c3r2 = two * (q_dz * q_rs + q_dy * q_rx - q_dx * q_ry - q_ds * q_rz);
        matrix.c3r3 = one;
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    /// Construct a dual quaternion corresponding to rotating about an axis `axis`
    /// by an angle `angle` in radians.
    ///
    /// # Examples
    ///
    /// Construct a dual quaternion for performing a thirty-degree rotation about the **z-axis**.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let pi_over_6: Radians<f64> = Radians::full_turn() / 12_f64;
    /// let rotation = DualQuaternion::from_axis_angle(&axis, pi_over_6);
    /// #
    /// # assert!(rotation.is_real());
    /// # assert!(!rotation.is_dual());
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// # assert_eq!(rotation.real.dot(&rotation.dual), 0_f64);
    /// # assert_eq!(rotation.conjugate_cross(), rotation.conjugate_star());
    /// #
    /// let dual_vector = DualQuaternion::new_dual_vector(Vector3::unit_x());
    /// #
    /// # assert!(!dual_vector.is_real());
    /// # assert!(dual_vector.is_dual());
    /// # assert_eq!(dual_vector.real_norm(), 0_f64);
    /// #
    /// let dual_result = rotation * dual_vector * rotation.conjugate_star();
    /// #
    /// # assert!(!dual_result.is_real());
    /// # assert!(dual_result.is_dual());
    /// # assert_eq!(dual_result.real_norm(), 0_f64);
    /// #
    ///
    /// let expected = Vector3::new(f64::sqrt(3_f64) / 2_f64, 1_f64 / 2_f64, 0_f64);
    /// let result = dual_result.dual.vector();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn from_axis_angle<A>(axis: &Unit<Vector3<S>>, angle: A) -> Self
    where
        A: Into<Radians<S>>,
    {
        Self::from_real(Quaternion::from_axis_angle(axis, angle))
    }

    /// Construct a dual quaternion corresponding to rotating about an axis `axis`
    /// by an angle `angle` in radians, and then displacing by an amount along a direction
    /// defined by `translation`.
    ///
    /// # Examples
    ///
    /// Constructing a dual quaternion for rotating about the **z-axis**, then translating along
    /// the **x-axis**.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let pi_over_2: Radians<f64> = Radians::full_turn_div_4();
    /// let translation = 2_f64 * Vector3::unit_x();
    /// let dual_quaternion = DualQuaternion::from_axis_angle_translation(&axis, pi_over_2, &translation);
    /// #
    /// # assert!(!dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// # assert_eq!(dual_quaternion.real_norm(), 1_f64);
    /// # assert_eq!(dual_quaternion.real.dot(&dual_quaternion.dual), 0_f64);
    /// #
    /// let dual_point = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, Vector3::unit_x()),
    /// );
    /// #
    /// # assert!(!dual_point.is_real());
    /// # assert!(!dual_point.is_dual());
    /// # assert_eq!(dual_point.real_norm(), 1_f64);
    /// #
    /// let dual_result = dual_quaternion * dual_point * dual_quaternion.conjugate_cross();
    /// #
    /// # assert!(!dual_result.is_real());
    /// # assert!(!dual_result.is_dual());
    /// # assert_eq!(dual_result.real_norm(), 1_f64);
    /// #
    ///
    /// let expected = Vector3::new(2_f64, 1_f64, 0_f64);
    /// let result = dual_result.dual.vector();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn from_axis_angle_translation<A>(axis: &Unit<Vector3<S>>, angle: A, translation: &Vector3<S>) -> Self
    where
        A: Into<Radians<S>>,
    {
        let one = S::one();
        let two = one + one;
        let one_half = one / two;
        let translation = Quaternion::from_pure(*translation);
        let rotation = Quaternion::from_axis_angle(axis, angle);

        Self::from_parts(rotation, translation * rotation * one_half)
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    /// Compute the star conjugate of a dual quaternion.
    ///
    /// Given a dual quaternion `qq := qr + qd * eps`, where `eps` is the unit dual-only dual
    /// number, `qr` is a quaternion, and `qd` is a quaternion, the **star conjugate** (or
    /// **quaternion conjugate**) of `qq` is defined by
    ///
    /// ```text
    /// conjugate_star(qr + qd * eps) := conjugate(qr) + conjugate(qd) * eps
    /// ```
    ///
    /// where `conjugate` on the right-hand side denotes the conjugate of the respective
    /// quaternions `qr` and `qd`. See [`Quaternion::conjugate`] for details.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let result = dual_quaternion.conjugate_star();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_star(&self) -> Self {
        Self::from_parts(self.real.conjugate(), self.dual.conjugate())
    }

    /// Compute the quat conjugate of a dual quaternion, replacing the original value
    /// with the quaternion conjugated one.
    ///
    /// Given a dual quaternion `qq := qr + qd * eps`, where `eps` is the unit dual-only dual
    /// number, `qr` is a quaternion, and `qd` is a quaternion, the **star conjugate** (or
    /// **quaternion conjugate**) of `qq` is defined by
    ///
    /// ```text
    /// conjugate_star(qr + qd * eps) := conjugate(qr) + conjugate(qd) * eps
    /// ```
    ///
    /// where `conjugate` on the right-hand side denotes the conjugate of the respective
    /// quaternions `qr` and `qd`. See [`Quaternion::conjugate`] for details.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    ///
    /// assert_ne!(result, expected);
    ///
    /// result.conjugate_star_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_star_mut(&mut self) {
        self.real.conjugate_mut();
        self.dual.conjugate_mut();
    }

    /// Compute the bar conjugate of a dual quaternion.
    ///
    /// Given a dual quaternion `qq := qr + qd * eps`, where `eps` is the unit dual-only dual
    /// number, `qr` is a quaternion, and `qd` is a quaternion, the **bar conjugate** (or
    /// **dual conjugate**) of `qq` is defined by
    ///
    /// ```text
    /// conjugate_bar(qr + qd * eps) := qr - qd * eps
    /// ```
    ///
    /// This is the dual quaternion analogue of the complex conjugate of a complex number.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let result = dual_quaternion.conjugate_bar();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_bar(&self) -> Self {
        Self::from_parts(self.real, -self.dual)
    }

    /// Compute the bar conjugate of a dual quaternion, replacing the original value
    /// with the bar conjugated one.
    ///
    /// Given a dual quaternion `qq := qr + qd * eps`, where `eps` is the unit dual-only dual
    /// number, `qr` is a quaternion, and `qd` is a quaternion, the **bar conjugate** (or
    /// **dual conjugate**) of `qq` is defined by
    ///
    /// ```text
    /// conjugate_bar(qr + qd * eps) := qr - qd * eps
    /// ```
    ///
    /// This is the dual quaternion analogue of the complex conjugate of a complex number.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    ///
    /// assert_ne!(result, expected);
    ///
    /// result.conjugate_bar_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn conjugate_bar_mut(&mut self) {
        self.dual = -self.dual;
    }

    /// Compute the cross conjugate of a dual quaternion.
    ///
    /// Given a dual quaternion `qq := qr + qd * eps`, where `eps` is the unit dual-only dual
    /// number, `qr` is a quaternion, and `qd` is a quaternion, the *cross conjugate** of `qq` is
    /// defined by
    ///
    /// ```text
    /// conjugate_cross(qr + qd * eps) := conjugate(qr) - conjugate(qd) * eps
    /// ```
    ///
    /// where `conjugate` on the right-hand side denotes the conjugate of the respective
    /// quaternions `qr` and `qd`. See [`Quaternion::conjugate`] for details. We can relate the
    /// three forms of conjugation by
    ///
    /// ```text
    /// conjugate_cross(qq) == conjugate_bar(conjugate_star(qq)).
    /// ```
    ///
    /// To derive this, we simply unpack the definitions
    ///
    /// ```text
    /// conjugate_cross(qq) == conjugate_cross(qr + qd * eps)
    ///                     == conjugate(qr) - conjugate(qd) * eps
    ///                     == conjugate_bar(conjugate(qr) + conjugate(qd) * eps)
    ///                     == conjugate_bar(conjugate_star(qr + qd * eps))
    ///                     == conjugate_bar(conjugate_star(qq))
    /// ```
    ///
    /// so we can always get one form of conjugation from the other two.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let result = dual_quaternion.conjugate_cross();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Comparing the cross conjugate and the star conjugate of a dual quaternion representing a
    /// rotation.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let angle: Radians<f64> = Radians::full_turn_div_4();
    /// let rotation = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert!(rotation.is_real());
    /// # assert!(!rotation.is_dual());
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// # assert_eq!(rotation.real.dot(&rotation.dual), 0_f64);
    /// #
    ///
    /// assert_eq!(rotation.conjugate_cross(), rotation.conjugate_star());
    /// ```
    ///
    /// Comparing the cross conjugate of a dual quaternion representing a translation.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let translation = DualQuaternion::from_translation(&Vector3::new(1_f64, 2_f64, 3_f64));
    /// #
    /// # assert!(!translation.is_real());
    /// # assert!(!translation.is_dual());
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// # assert_eq!(translation.real.dot(&translation.dual), 0_f64);
    /// #
    ///
    /// assert_eq!(translation.conjugate_cross(), translation);
    /// ```
    #[inline]
    pub fn conjugate_cross(&self) -> Self {
        Self::from_parts(self.real.conjugate(), -self.dual.conjugate())
    }

    /// Compute the cross conjugate of a dual quaternion, replacing the original value
    /// with the cross conjugated one.
    ///
    /// Given a dual quaternion `qq := qr + qd * eps`, where `eps` is the unit dual-only dual
    /// number, `qr` is a quaternion, and `qd` is a quaternion, the **cross conjugate** of `qq` is
    /// defined by
    ///
    /// ```text
    /// conjugate_cross(qr + qd * eps) := conjugate(qr) - conjugate(qd) * eps
    /// ```
    ///
    /// where `conjugate` on the right-hand side denotes the conjugate of the respective
    /// quaternions `qr` and `qd`. See [`Quaternion::conjugate`] for details. We can relate the
    /// three forms of conjugation by
    ///
    /// ```text
    /// conjugate_cross(qq) == conjugate_bar(conjugate_star(qq)).
    /// ```
    ///
    /// To derive this, we simply unpack the definitions
    ///
    /// ```text
    /// conjugate_cross(qq) == conjugate_cross(qr + qd * eps)
    ///                     == conjugate(qr) - conjugate(qd) * eps
    ///                     == conjugate_bar(conjugate(qr) + conjugate(qd) * eps)
    ///                     == conjugate_bar(conjugate_star(qr + qd * eps))
    ///                     == conjugate_bar(conjugate_star(qq))
    /// ```
    ///
    /// so we can always get one form of conjugation from the other two.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     Quaternion::from_parts(2_f64, Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    /// let expected = DualQuaternion::from_parts(
    ///      Quaternion::from_parts(1_f64, -Vector3::new(1_f64, 1_f64, 1_f64)),
    ///     -Quaternion::from_parts(2_f64, -Vector3::new(2_f64, 2_f64, 2_f64)),
    /// );
    ///
    /// assert_ne!(result, expected);
    ///
    /// result.conjugate_cross_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Comparing the cross conjugate and the star conjugate of a dual quaternion representing a
    /// rotation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let angle: Radians<f64> = Radians::full_turn_div_4();
    /// let rotation = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert!(rotation.is_real());
    /// # assert!(!rotation.is_dual());
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// # assert_eq!(rotation.real.dot(&rotation.dual), 0_f64);
    /// #
    ///
    /// let expected = rotation.conjugate_star();
    /// let mut result = rotation.clone();
    /// result.conjugate_cross_mut();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// Comparing the cross conjugate of a dual quaternion representing a translation.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let translation = DualQuaternion::from_translation(&Vector3::new(1_f64, 2_f64, 3_f64));
    /// #
    /// # assert!(!translation.is_real());
    /// # assert!(!translation.is_dual());
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// # assert_eq!(translation.real.dot(&translation.dual), 0_f64);
    /// #
    ///
    /// let mut result = translation;
    /// result.conjugate_cross_mut();
    ///
    /// assert_eq!(result, translation);
    /// ```
    #[inline]
    pub fn conjugate_cross_mut(&mut self) {
        self.real.conjugate_mut();
        self.dual = -self.dual.conjugate();
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalar,
{
    /// Computes the squared real semi-norm of a dual quaternion.
    ///
    /// The squared real semi-norm is defined as follows: let `qq` be a dual quaternion. The
    /// **squared real semi-norm** of `qq` is given by
    ///
    /// ```text
    /// real_norm_squared(qq) := norm_squared(real(qq))
    /// ```
    ///
    /// or equivalently, writing `qq := qr + qd * eps`, we get
    /// `real_norm_squared(qq) := norm_squared(qr)`. This
    /// is called a semi-norm because it's not a true norm (as in normed space), since it is not
    /// point separating, i.e. there exists a dual quaternion `pp` such that
    /// `real_norm_squared(qq - pp) == 0` but `qq != pp`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis = Unit::from_value(Vector3::unit_y());
    /// let angle = Radians::full_turn_div_6();
    /// let real_part = Quaternion::from_axis_angle(&axis, angle);
    /// let dual_part = Quaternion::from_fill(1_f64);
    /// let dual_quaternion = DualQuaternion::from_parts(real_part, dual_part);
    /// #
    /// # assert!(!dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// # assert_eq!(dual_quaternion.real.norm_squared(), 1_f64);
    /// # assert_eq!(dual_quaternion.dual.norm_squared(), 4_f64);
    /// #
    ///
    /// let expected = 1_f64;
    /// let result = dual_quaternion.real_norm_squared();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// The squared real semi-norm is not point-separating.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis = Unit::from_value(Vector3::unit_y());
    /// let angle = Radians::full_turn_div_6();
    /// let real_part = Quaternion::from_axis_angle(&axis, angle);
    /// let qq1 = DualQuaternion::from_parts(
    ///     real_part,
    ///     Quaternion::from_parts(0_f64, Vector3::zero()),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///     real_part,
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    /// );
    ///
    /// assert_eq!(qq1.real, qq2.real);
    /// assert_ne!(qq1.dual, qq2.dual);
    /// assert_eq!(qq1.real_norm_squared(), qq2.real_norm_squared());
    /// assert_ne!(qq1, qq2);
    /// ```
    #[inline]
    pub fn real_norm_squared(&self) -> S {
        self.real.norm_squared()
    }
}

impl<S> DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    /// Computes the real semi-norm of a dual quaternion.
    ///
    /// The real semi-norm is defined as follows: let `qq` be a dual quaternion. The
    /// **real semi-norm** of `qq` is given by
    ///
    /// ```text
    /// real_norm(qq) := norm(real(qq))
    /// ```
    ///
    /// or equivalently, writing `qq := qr + qd * eps`, we get `real_norm(qq) := norm(qr)`. This
    /// is called a semi-norm because it's not a true norm (as in normed space), since it is not
    /// point separating, i.e. there exists a dual quaternion `pp` such that
    /// `real_norm(qq - pp) == 0` but `qq != pp`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis = Unit::from_value(Vector3::unit_y());
    /// let angle = Radians::full_turn_div_6();
    /// let real_part = Quaternion::from_axis_angle(&axis, angle);
    /// let dual_part = Quaternion::from_fill(1_f64);
    /// let dual_quaternion = DualQuaternion::from_parts(real_part, dual_part);
    /// #
    /// # assert!(!dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// # assert_eq!(dual_quaternion.real.norm(), 1_f64);
    /// # assert_eq!(dual_quaternion.dual.norm(), 2_f64);
    /// #
    ///
    /// let expected = 1_f64;
    /// let result = dual_quaternion.real_norm();
    ///
    /// assert_eq!(result, expected);
    /// ```
    ///
    /// The real semi-norm is not point-separating.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis = Unit::from_value(Vector3::unit_y());
    /// let angle = Radians::full_turn_div_6();
    /// let real_part = Quaternion::from_axis_angle(&axis, angle);
    /// let qq1 = DualQuaternion::from_parts(
    ///     real_part,
    ///     Quaternion::from_parts(0_f64, Vector3::zero()),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///     real_part,
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    /// );
    ///
    /// assert_eq!(qq1.real, qq2.real);
    /// assert_ne!(qq1.dual, qq2.dual);
    /// assert_eq!(qq1.real_norm(), qq2.real_norm());
    /// assert_ne!(qq1, qq2);
    /// ```
    #[inline]
    pub fn real_norm(&self) -> S {
        self.real.norm()
    }

    /// Normalizes a dual quaternion to a unit dual quaternion with respect to the real semi-norm.
    ///
    /// Real normalization is defined as follows: let `qq := qr + qs * eps` be a non-zero dual
    /// quaternion. Then the **(real) normalization** of `qq` is given by
    ///
    /// ```text
    /// normalize(qq) := qr / real_norm(qr) + (qd / real_norm(qd)) * eps.
    /// ```
    ///
    /// In particular, when the dual quaternion `qq` satisfies Study's condition,
    /// `dot(qr, qd) == 0` the normalized dual quaternion also satisfies Study's condition.
    /// Let `qq_n := normalize(qq) == qr_n + qd_n * eps` be the normalized version of `qq`. Then
    ///
    /// ```text
    /// dot(qr_n, qd_n) == (qr / real_norm(qr), qd / real_norm(qr))`
    ///                 == dot(qr, qd) / (real_norm(qr))^2
    ///                 == 0
    /// ```
    ///
    /// and since `real_norm(qqn) == 1`, the normalized form of `qq` is a valid rigid
    /// transformation. In particular, in the case of dual quaternions that satisfy Study's
    /// condition, we do not need the full dual quaternion normalization since real normalization
    /// produces a rigid transformation.
    ///
    /// # Examples
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let real_axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let real_angle: Radians<f64> = Radians::full_turn_div_4();
    /// let dual_axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    /// let dual_angle: Radians<f64> = Radians::full_turn_div_4();
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::from_polar_decomposition(2_f64, real_angle, &real_axis),
    ///     Quaternion::from_polar_decomposition(3000_f64, dual_angle, &dual_axis),
    /// );
    /// #
    /// # assert!(!dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// # assert_eq!(dual_quaternion.real.norm(), 2_f64);
    /// # assert_eq!(dual_quaternion.dual.norm(), 3000_f64);
    /// #
    ///
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(
    ///         f64::sqrt(2_f64) / 2_f64,
    ///         Vector3::new(0_f64, 0_f64, f64::sqrt(2_f64) / 2_f64)
    ///     ),
    ///     Quaternion::from_parts(
    ///         f64::sqrt(2_f64) * 750_f64,
    ///         Vector3::new(0_f64, f64::sqrt(2_f64) * 750_f64, 0_f64)
    ///     ),
    /// );
    ///
    /// assert_eq!(dual_quaternion.real_norm(), 2_f64);
    ///
    /// let result = dual_quaternion.normalize();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_eq!(result.real_norm(), 1_f64);
    /// ```
    #[inline]
    pub fn normalize(&self) -> Self {
        let norm_real = self.real.norm();

        Self::from_parts(self.real / norm_real, self.dual / norm_real)
    }

    /// Normalizes a dual quaternion to a unit dual quaternion.
    ///
    /// Real normalization is defined as follows: let `qq := qr + qs * eps` be a non-zero dual
    /// quaternion. Then the **(real) normalization** of `qq` is given by
    ///
    /// ```text
    /// normalize(qq) := qr / real_norm(qr) + (qd / real_norm(qd)) * eps.
    /// ```
    ///
    /// In particular, when the dual quaternion `qq` satisfies Study's condition,
    /// `dot(qr, qd) == 0` the normalized dual quaternion also satisfies Study's condition.
    /// Let `qq_n := normalize(qq) == qr_n + qd_n * eps` be the normalized version of `qq`. Then
    ///
    /// ```text
    /// dot(qr_n, qd_n) == (qr / real_norm(qr), qd / real_norm(qr))`
    ///                 == dot(qr, qd) / (real_norm(qr))^2
    ///                 == 0
    /// ```
    ///
    /// and since `real_norm(qqn) == 1`, the normalized form of `qq` is a valid rigid
    /// transformation. In particular, in the case of dual quaternions that satisfy Study's
    /// condition, we do not need the full dual quaternion normalization since real normalization
    /// produces a rigid transformation.
    ///
    /// # Examples
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let real_axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let real_angle: Radians<f64> = Radians::full_turn_div_4();
    /// let dual_axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_y());
    /// let dual_angle: Radians<f64> = Radians::full_turn_div_4();
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::from_polar_decomposition(2_f64, real_angle, &real_axis),
    ///     Quaternion::from_polar_decomposition(3000_f64, dual_angle, &dual_axis),
    /// );
    /// #
    /// # assert!(!result.is_real());
    /// # assert!(!result.is_dual());
    /// # assert_eq!(result.real.norm(), 2_f64);
    /// # assert_eq!(result.dual.norm(), 3000_f64);
    /// #
    ///
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(
    ///         f64::sqrt(2_f64) / 2_f64,
    ///         Vector3::new(0_f64, 0_f64, f64::sqrt(2_f64) / 2_f64)
    ///     ),
    ///     Quaternion::from_parts(
    ///         f64::sqrt(2_f64) * 750_f64,
    ///         Vector3::new(0_f64, f64::sqrt(2_f64) * 750_f64, 0_f64)
    ///     ),
    /// );
    /// #
    /// # assert!(!expected.is_real());
    /// # assert!(!expected.is_dual());
    /// # assert_eq!(expected.real_norm(), 1_f64);
    /// #
    ///
    /// assert_eq!(result.real_norm(), 2_f64);
    ///
    /// result.normalize_mut();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_eq!(result.real_norm(), 1_f64);
    #[inline]
    pub fn normalize_mut(&mut self) -> S {
        let norm_real = self.real.norm();

        self.real /= norm_real;
        self.dual /= norm_real;

        norm_real
    }

    /// Attempt to normalize a dual quaternion, but give up if the real semi-norm is too small.
    ///
    /// If the real semi-norm of the dual quaternion is smaller than the threshold `threshold`, the
    /// function returns `None`.
    ///
    /// Real normalization is defined as follows: let `qq := qr + qs * eps` be a non-zero dual
    /// quaternion. Then the **(real) normalization** of `qq` is given by
    ///
    /// ```text
    /// normalize(qq) := qr / real_norm(qr) + (qd / real_norm(qd)) * eps.
    /// ```
    ///
    /// In particular, when the dual quaternion `qq` satisfies Study's condition,
    /// `dot(qr, qd) == 0` the normalized dual quaternion also satisfies Study's condition.
    /// Let `qq_n := normalize(qq) == qr_n + qd_n * eps` be the normalized version of `qq`. Then
    ///
    /// ```text
    /// dot(qr_n, qd_n) == (qr / real_norm(qr), qd / real_norm(qr))`
    ///                 == dot(qr, qd) / (real_norm(qr))^2
    ///                 == 0
    /// ```
    ///
    /// and since `real_norm(qqn) == 1`, the normalized form of `qq` is a valid rigid
    /// transformation. In particular, in the case of dual quaternions that satisfy Study's
    /// condition, we do not need the full dual quaternion normalization since real normalization
    /// produces a rigid transformation.
    ///
    /// # Examples
    ///
    /// Normalizing a real-only dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::zero(),
    /// );
    /// #
    /// # assert!(dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// #
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64) / f64::sqrt(30_f64),
    ///     Quaternion::zero(),
    /// );
    /// #
    /// # assert!(dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// #
    /// let result = dual_quaternion.try_normalize(<f64>::EPSILON);
    ///
    /// assert_eq!(result, Some(expected));
    /// assert_eq!(dual_quaternion.real_norm(), f64::sqrt(30_f64));
    /// assert_relative_eq!(result.unwrap().real_norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Normalizing a dual-only dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::zero(),
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    /// );
    /// #
    /// # assert!(!dual_quaternion.is_real());
    /// # assert!(dual_quaternion.is_dual());
    /// #
    /// let expected = None;
    /// let result = dual_quaternion.try_normalize(<f64>::EPSILON);
    ///
    /// assert_eq!(result, expected);
    /// assert_eq!(dual_quaternion.real_norm(), 0_f64);
    /// ```
    ///
    /// Normalizing a mixed dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(f64::sqrt(3_f64), 0_f64, 0_f64, f64::sqrt(3_f64)),
    ///     Quaternion::new(f64::sqrt(5_f64), 0_f64, f64::sqrt(5_f64), 0_f64),
    /// );
    /// #
    /// # assert!(!dual_quaternion.is_real());
    /// # assert!(!dual_quaternion.is_dual());
    /// #
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::new(f64::sqrt(3_f64) / f64::sqrt(6_f64), 0_f64, 0_f64, f64::sqrt(3_f64) / f64::sqrt(6_f64)),
    ///     Quaternion::new(f64::sqrt(5_f64) / f64::sqrt(6_f64), 0_f64, f64::sqrt(5_f64) / f64::sqrt(6_f64), 0_f64),
    /// );
    /// #
    /// # assert!(!expected.is_real());
    /// # assert!(!expected.is_dual());
    /// # assert_eq!(expected.real_norm(), 1_f64);
    /// #
    /// let result = dual_quaternion.try_normalize(<f64>::EPSILON);
    ///
    /// assert_eq!(result, Some(expected));
    /// assert_eq!(dual_quaternion.real_norm(), f64::sqrt(6_f64));
    /// assert_relative_eq!(result.unwrap().real_norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn try_normalize(&self, threshold: S) -> Option<Self> {
        let norm_real = self.real.norm();
        if norm_real <= threshold { None } else { Some(self.normalize()) }
    }

    /// Attempt to normalize a dual quaternion in place, but give up if the real semi-norm is too
    /// small.
    ///
    /// If the real semi-norm of the dual quaternion is smaller than the threshold `threshold`, the
    /// function does not mutate `self` and returns `None`.
    ///
    /// Real normalization is defined as follows: let `qq := qr + qs * eps` be a non-zero dual
    /// quaternion. Then the **(real) normalization** of `qq` is given by
    ///
    /// ```text
    /// normalize(qq) := qr / real_norm(qr) + (qd / real_norm(qd)) * eps.
    /// ```
    ///
    /// In particular, when the dual quaternion `qq` satisfies Study's condition,
    /// `dot(qr, qd) == 0` the normalized dual quaternion also satisfies Study's condition.
    /// Let `qq_n := normalize(qq) == qr_n + qd_n * eps` be the normalized version of `qq`. Then
    ///
    /// ```text
    /// dot(qr_n, qd_n) == (qr / real_norm(qr), qd / real_norm(qr))`
    ///                 == dot(qr, qd) / (real_norm(qr))^2
    ///                 == 0
    /// ```
    ///
    /// and since `real_norm(qqn) == 1`, the normalized form of `qq` is a valid rigid
    /// transformation. In particular, in the case of dual quaternions that satisfy Study's
    /// condition, we do not need the full dual quaternion normalization since real normalization
    /// produces a rigid transformation.
    ///
    /// # Examples
    ///
    /// Normalizing a real-only dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    ///     Quaternion::zero(),
    /// );
    /// #
    /// # assert!(result.is_real());
    /// # assert!(!result.is_dual());
    /// #
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64) / f64::sqrt(30_f64),
    ///     Quaternion::zero(),
    /// );
    /// #
    /// # assert!(expected.is_real());
    /// # assert!(!expected.is_dual());
    /// # assert_relative_eq!(expected.real_norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// let expected_norm = f64::sqrt(30_f64);
    ///
    /// assert_ne!(result, expected);
    /// assert_eq!(result.real_norm(), expected_norm);
    ///
    /// let result_norm = result.try_normalize_mut(<f64>::EPSILON);
    ///
    /// assert_eq!(result, expected);
    /// assert_eq!(result_norm, Some(expected_norm));
    /// assert_relative_eq!(result.real_norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Normalizing a dual-only dual quaternion.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::zero(),
    ///     Quaternion::new(1_f64, 2_f64, 3_f64, 4_f64),
    /// );
    /// #
    /// # assert!(!result.is_real());
    /// # assert!(result.is_dual());
    /// #
    /// let expected_norm = None;
    /// let expected_before_try_normalize = result.clone();
    ///
    /// assert_eq!(result.real_norm(), 0_f64);
    ///
    /// let result_norm = result.try_normalize_mut(<f64>::EPSILON);
    ///
    /// assert_eq!(result, expected_before_try_normalize);
    /// assert_eq!(result_norm, expected_norm);
    /// assert_eq!(result.real_norm(), 0_f64);
    /// ```
    ///
    /// Normalizing a mixed dual quaternion.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let mut result = DualQuaternion::from_parts(
    ///     Quaternion::new(f64::sqrt(3_f64), 0_f64, 0_f64, f64::sqrt(3_f64)),
    ///     Quaternion::new(f64::sqrt(5_f64), 0_f64, f64::sqrt(5_f64), 0_f64),
    /// );
    /// #
    /// # assert!(!result.is_real());
    /// # assert!(!result.is_dual());
    /// #
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::new(f64::sqrt(3_f64) / f64::sqrt(6_f64), 0_f64, 0_f64, f64::sqrt(3_f64) / f64::sqrt(6_f64)),
    ///     Quaternion::new(f64::sqrt(5_f64) / f64::sqrt(6_f64), 0_f64, f64::sqrt(5_f64) / f64::sqrt(6_f64), 0_f64),
    /// );
    /// #
    /// # assert!(!expected.is_real());
    /// # assert!(!expected.is_dual());
    /// # assert_eq!(expected.real_norm(), 1_f64);
    /// #
    /// let expected_norm = f64::sqrt(6_f64);
    ///
    /// assert_ne!(result, expected);
    /// assert_eq!(result.real_norm(), expected_norm);
    ///
    /// let result_norm = result.try_normalize_mut(<f64>::EPSILON);
    ///
    /// assert_eq!(result, expected);
    /// assert_eq!(result_norm, Some(expected_norm));
    /// assert_relative_eq!(result.real_norm(), 1_f64, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn try_normalize_mut(&mut self, threshold: S) -> Option<S> {
        let norm_real = self.real.norm();
        if norm_real <= threshold { None } else { Some(self.normalize_mut()) }
    }

    /// Returns `true` if the elements of a dual quaternion are all finite.
    /// Otherwise, it returns `false`.
    ///
    /// A dual quaternion is finite when all of its elements are finite.
    ///
    /// # Examples (Finite Dual Quaternion)
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64,   2_f64,   3_f64,   4_f64),
    ///     Quaternion::new(0.1_f64, 0.2_f64, 0.3_f64, 0.4_f64),
    /// );
    ///
    /// assert!(dual_quaternion.is_finite());
    /// ```
    ///
    /// # Examples (Not A Finite Dual Quaternion)
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let dual_quaternion = DualQuaternion::from_parts(
    ///     Quaternion::new(1_f64,   <f64>::NAN, <f64>::NEG_INFINITY, 4_f64),
    ///     Quaternion::new(0.1_f64, 0.2_f64,    0.3_f64,             0.4_f64),
    /// );
    ///
    /// assert!(!dual_quaternion.is_finite());
    /// ```
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.real.is_finite() && self.dual.is_finite()
    }

    /// Determine whether a dual quaternion is invertible.
    ///
    /// This function returns `false` if the real semi-norm of the dual quaternion is sufficiently
    /// close to zero, and returns `true` otherwise.
    ///
    /// # Examples
    ///
    /// Testing the invertibility of real-only dual quaternions.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::from_fill(<f64>::MIN_POSITIVE),
    ///     Quaternion::zero(),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///    Quaternion::from_fill(1_f64),
    ///    Quaternion::zero(),
    /// );
    /// #
    /// # assert!(qq1.is_real());
    /// # assert!(!qq1.is_dual());
    /// # assert!(qq2.is_real());
    /// # assert!(!qq2.is_dual());
    /// #
    ///
    /// assert!(!qq1.is_invertible());
    /// assert!(qq2.is_invertible());
    /// ```
    ///
    /// Testing the invertibility of dual-only dual quaternions.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::zero(),
    ///     Quaternion::from_fill(<f64>::MIN_POSITIVE),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///     Quaternion::zero(),
    ///     Quaternion::from_fill(1_f64),
    /// );
    /// #
    /// # assert!(!qq1.is_real());
    /// # assert!(qq1.is_dual());
    /// # assert!(!qq2.is_real());
    /// # assert!(qq2.is_dual());
    /// #
    ///
    /// // Every dual-only dual quaternion has zero real semi-norm.
    /// assert!(!qq1.is_invertible());
    /// assert!(!qq2.is_invertible());
    /// ```
    ///
    /// Testing the invertibility of mixed dual quaternions.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// // A dual quaternion that is not dual-only, but still not invertible numerically.
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::new(<f64>::MIN_POSITIVE, 0_f64, 0_f64, <f64>::MIN_POSITIVE),
    ///     Quaternion::new(1_f64,               2_f64, 3_f64, 4_f64),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///     Quaternion::new(3_f64,   2_f64,  -1_f64, 67_f64),
    ///     Quaternion::new(10_f64, -13_f64,  5_f64, 34_f64),
    /// );
    ///
    /// assert!(!DualQuaternion::<f64>::zero().is_invertible());
    ///
    /// assert!(!qq1.real.is_zero());
    /// assert!(!qq1.is_real());
    /// assert!(!qq1.is_dual());
    /// assert!(!qq1.is_invertible());
    ///
    /// assert!(!qq2.is_real());
    /// assert!(!qq2.is_dual());
    /// assert!(qq2.is_invertible());
    /// ```
    #[inline]
    pub fn is_invertible(&self) -> bool {
        self.is_invertible_eps(S::default_epsilon())
    }

    #[inline]
    fn is_invertible_eps(&self, threshold: S) -> bool {
        self.real_norm_squared() >= threshold * threshold
    }

    /// Compute the inverse of a dual quaternion.
    ///
    /// The inverse of a dual quaternion is defined as follows. Let `qq := qr + qd * eps` be a
    /// non-zero dual quaternion. The **inverse** of `qq` is the dual quaternion `qq_inv` such
    /// that `qq_inv * qq == id_DQ`, where `id_DQ` denotes the unit dual quaternion, defined by
    /// `id_DQ == id_H + 0 * eps` where `id_H := 1 + [0, 0, 0]` denotes the identity quaternion.
    /// In component form, the inverse is given by
    ///
    /// ```text
    /// qq_inv := inverse(qq) == inverse(qr) - (inverse(qr) * qd * inverse(qr)) * eps
    /// ```
    ///
    /// where `inverse(qr)` denotes the inverse quaternion to the real part of `qq`, `qr`. To show
    /// that this formula produces **the** inverse of `qq`, observe that
    ///
    /// ```text
    /// qq_inv * qq == (inverse(qr) - (inverse(qr) * qd * inverse(qr)) * eps) * (qr + qd * eps)
    ///             == inverse(qr) * qr
    ///              + (inverse(qr) * qd) * eps
    ///              - (inverse(qr) * qd * inverse(qr) * qr) * eps
    ///              - (inverse(qr) * qd * inverse(qr) * qd) * eps * eps
    ///             == inverse(qr) * qr
    ///              + (inverse(qr) * qd) * eps
    ///              - (inverse(qr) * qd * inverse(qr) * qr) * eps
    ///             == inverse(qr) * qr + (inverse(qr) * qd - inverse(qr) * qd * (inverse(qr) * qr))
    ///             == id_H + (inverse(qr) * qd - inverse(qr) * qd) * eps
    ///             == id_H + 0 * eps
    ///             =: id_DQ
    /// ```
    ///
    /// one the left. Therefore, this formulaproduces a left inverse for `qq` Mutiplying by
    /// `qq_inv` on the right-hand side, we have
    ///
    /// ```text
    /// qq * qq_inv == (qr + qd * eps) * (inverse(qr) - (inverse(qr) * qd * inverse(qr)) * eps)
    ///             == (qr * inverse(qr))
    ///              - (qr * (inverse(qr) * qd * inverse(qr))) * eps
    ///              + (qd * inverse(qr)) * eps
    ///              - (qd * inverse(qr) * qd * inverse(qr)) * eps * eps
    ///             == (qr * inverse(qr))
    ///              - (qr * (inverse(qr) * qd * inverse(qr))) * eps
    ///              + (qd * inverse(qr)) * eps
    ///             == (qr * inverse(qr))
    ///              + (-(qr * (inverse(qr) * qd * inverse(qr))) + (qd * inverse(qr))) * eps
    ///             == (qr * inverse(qr))
    ///              + (qd * inverse(qr) - (qr * inverse(qr)) * qd * inverse(qr)) * eps
    ///             == id_H + (qd * inverse(qr) - qd * inverse(qr)) * eps
    ///             == id_H + 0 * eps
    ///             == id_DQ
    /// ```
    ///
    /// and thus `qq_inv` is a right inverse for `qq`. Therefore, `qq_inv` is an inverse for `qq`.
    ///
    /// # Safety
    ///
    /// Panics if the dual quaternion is not invertible.
    ///
    /// # Examples
    ///
    /// Inverting a dual quaternion representing a rotation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let angle: Radians<f64> = Radians::full_turn_div_4();
    /// let rotation = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert!(rotation.is_real());
    /// # assert!(!rotation.is_dual());
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// #
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(f64::sqrt(2_f64) / 2_f64, -Vector3::new(0_f64, 0_f64, f64::sqrt(2_f64) / 2_f64)),
    ///     Quaternion::zero(),
    /// );
    /// let result = rotation.inverse();
    /// #
    /// # assert!(result.is_real());
    /// # assert!(!result.is_dual());
    /// # assert_eq!(result.real_norm(), 1_f64);
    /// #
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(
    ///     result * expected,
    ///     expected * result,
    ///     abs_diff_all <= 1e-10,
    ///     relative_all <= <f64>::EPSILON,
    /// );
    /// ```
    ///
    /// Inverting a dual quaternion representing a translation.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Normed,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let distance = 3_f64;
    /// let direction = Vector3::new(1_f64, 1_f64, 0_f64).normalize();
    /// let translation = DualQuaternion::from_translation(&(direction * distance));
    /// #
    /// # assert!(!translation.is_real());
    /// # assert!(!translation.is_dual());
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// #
    /// let expected = DualQuaternion::from_translation(&((-direction) * distance));
    /// #
    /// # assert!(!expected.is_real());
    /// # assert!(!expected.is_dual());
    /// # assert_eq!(expected.real_norm(), 1_f64);
    /// #
    /// let result = translation.inverse();
    /// #
    /// # assert!(!result.is_real());
    /// # assert!(!result.is_dual());
    /// # assert_eq!(result.real_norm(), 1_f64);
    /// #
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn inverse(&self) -> Self {
        self.try_inverse().unwrap()
    }

    /// Compute the inverse of a dual quaternion.
    ///
    /// If the dual quaternion `self` has zero real semi-norm, it does not have an
    /// inverse. In this case the function return `None`. Otherwise, it returns
    /// the inverse of `self`.
    ///
    /// The inverse of a dual quaternion is defined as follows. Let `qq := qr + qd * eps` be a
    /// non-zero dual quaternion. The **inverse** of `qq` is the dual quaternion `qq_inv` such
    /// that `qq_inv * qq == id_DQ`, where `id_DQ` denotes the unit dual quaternion, defined by
    /// `id_DQ == id_H + 0 * eps` where `id_H := 1 + [0, 0, 0]` denotes the identity quaternion.
    /// In component form, the inverse is given by
    ///
    /// ```text
    /// qq_inv := inverse(qq) == inverse(qr) - (inverse(qr) * qd * inverse(qr)) * eps
    /// ```
    ///
    /// where `inverse(qr)` denotes the inverse quaternion to the real part of `qq`, `qr`. To show
    /// that this formula produces **the** inverse of `qq`, observe that
    ///
    /// ```text
    /// qq_inv * qq == (inverse(qr) - (inverse(qr) * qd * inverse(qr)) * eps) * (qr + qd * eps)
    ///             == inverse(qr) * qr
    ///              + (inverse(qr) * qd) * eps
    ///              - (inverse(qr) * qd * inverse(qr) * qr) * eps
    ///              - (inverse(qr) * qd * inverse(qr) * qd) * eps * eps
    ///             == inverse(qr) * qr
    ///              + (inverse(qr) * qd) * eps
    ///              - (inverse(qr) * qd * inverse(qr) * qr) * eps
    ///             == inverse(qr) * qr + (inverse(qr) * qd - inverse(qr) * qd * (inverse(qr) * qr))
    ///             == id_H + (inverse(qr) * qd - inverse(qr) * qd) * eps
    ///             == id_H + 0 * eps
    ///             =: id_DQ
    /// ```
    ///
    /// one the left. Therefore, this formulaproduces a left inverse for `qq` Mutiplying by
    /// `qq_inv` on the right-hand side, we have
    ///
    /// ```text
    /// qq * qq_inv == (qr + qd * eps) * (inverse(qr) - (inverse(qr) * qd * inverse(qr)) * eps)
    ///             == (qr * inverse(qr))
    ///              - (qr * (inverse(qr) * qd * inverse(qr))) * eps
    ///              + (qd * inverse(qr)) * eps
    ///              - (qd * inverse(qr) * qd * inverse(qr)) * eps * eps
    ///             == (qr * inverse(qr))
    ///              - (qr * (inverse(qr) * qd * inverse(qr))) * eps
    ///              + (qd * inverse(qr)) * eps
    ///             == (qr * inverse(qr))
    ///              + (-(qr * (inverse(qr) * qd * inverse(qr))) + (qd * inverse(qr))) * eps
    ///             == (qr * inverse(qr))
    ///              + (qd * inverse(qr) - (qr * inverse(qr)) * qd * inverse(qr)) * eps
    ///             == id_H + (qd * inverse(qr) - qd * inverse(qr)) * eps
    ///             == id_H + 0 * eps
    ///             == id_DQ
    /// ```
    ///
    /// and thus `qq_inv` is a right inverse for `qq`. Therefore, `qq_inv` is an inverse for `qq`.
    ///
    /// # Examples
    ///
    /// Inverting a dual quaternion representing a rotation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let axis: Unit<Vector3<f64>> = Unit::from_value(Vector3::unit_z());
    /// let angle: Radians<f64> = Radians::full_turn_div_4();
    /// let rotation = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert!(rotation.is_real());
    /// # assert!(!rotation.is_dual());
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// #
    /// let expected = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(f64::sqrt(2_f64) / 2_f64, -Vector3::new(0_f64, 0_f64, f64::sqrt(2_f64) / 2_f64)),
    ///     Quaternion::zero(),
    /// );
    /// let result = rotation.try_inverse().unwrap();
    /// #
    /// # assert!(result.is_real());
    /// # assert!(!result.is_dual());
    /// # assert_eq!(result.real_norm(), 1_f64);
    /// #
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(
    ///     result * expected,
    ///     expected * result,
    ///     abs_diff_all <= 1e-10,
    ///     relative_all <= <f64>::EPSILON,
    /// );
    /// ```
    ///
    /// Inverting a dual quaternion representing a translation.
    ///
    /// ```
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Normed,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::{
    /// #     Angle,
    /// #     Radians,
    /// # };
    /// #
    /// let distance = 3_f64;
    /// let direction = Vector3::new(1_f64, 1_f64, 0_f64).normalize();
    /// let translation = DualQuaternion::from_translation(&(direction * distance));
    /// #
    /// # assert!(!translation.is_real());
    /// # assert!(!translation.is_dual());
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// #
    /// let expected = DualQuaternion::from_translation(&((-direction) * distance));
    /// #
    /// # assert!(!expected.is_real());
    /// # assert!(!expected.is_dual());
    /// # assert_eq!(expected.real_norm(), 1_f64);
    /// #
    /// let result = translation.try_inverse().unwrap();
    /// #
    /// # assert!(!result.is_real());
    /// # assert!(!result.is_dual());
    /// # assert_eq!(result.real_norm(), 1_f64);
    /// #
    ///
    /// assert_eq!(result, expected);
    /// ```
    #[inline]
    pub fn try_inverse(&self) -> Option<Self> {
        let inverse_real = self.real.try_inverse()?;
        let inverse_dual = -inverse_real * self.dual * inverse_real;

        Some(Self::from_parts(inverse_real, inverse_dual))
    }

    /// Linearly interpolate between two dual quaternions.
    ///
    /// This function **does not** normalize the result. For normalized linear interpolations, see
    /// [`DualQuaternion::nlerp`].
    ///
    /// The formula for dual quaternion linear interpolation is given as follows: let `qq0` and
    /// `qq1` be dual quaternions, and let `t` be a number in the interval `[0, 1]`. Then the
    /// **linear interpolation** of `qq0` and `qq1` at `t` is given by
    ///
    /// ```text
    /// lerp(qq0, qq1, t) := (1 - t) * qq0 + t * qq1.
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// # };
    /// #
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::new( 0.0_f64, -1.0_f64, -1.0_f64, -1.0_f64),
    ///     Quaternion::new(-1.0_f64,  0.0_f64,  0.0_f64, -0.5_f64),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///     Quaternion::new(0.0_f64, 1.0_f64, 1.0_f64, 1.0_f64),
    ///     Quaternion::new(1.0_f64, 0.0_f64, 0.0_f64, 0.5_f64),
    /// );
    /// let expected1 = DualQuaternion::from_parts(
    ///     Quaternion::new( 0.0_f64, -0.5_f64, -0.5_f64, -0.5_f64),
    ///     Quaternion::new(-0.5_f64,  0.0_f64,  0.0_f64, -0.25_f64),
    /// );
    /// let expected2 = DualQuaternion::from_parts(
    ///     Quaternion::new(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64),
    ///     Quaternion::new(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64),
    /// );
    /// let expected3 = DualQuaternion::from_parts(
    ///     Quaternion::new(0.0_f64, 0.5_f64, 0.5_f64, 0.5_f64),
    ///     Quaternion::new(0.5_f64, 0.0_f64, 0.0_f64, 0.25_f64),
    /// );
    ///
    /// assert_relative_eq!(qq1.lerp(&qq2, 0.0_f64),  qq1,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.lerp(&qq2, 0.25_f64), expected1, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.lerp(&qq2, 0.5_f64),  expected2, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.lerp(&qq2, 0.75_f64), expected3, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.lerp(&qq2, 1.0_f64),  qq2,       abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn lerp(&self, other: &Self, amount: S) -> Self {
        self * (S::one() - amount) + other * amount
    }

    /// Compute the normalized linear interpolation between two dual quaternions with respect to
    /// the real semi-norm.
    ///
    /// This function **does** normalize the result. For non-normalized linear interpolations, see
    /// [`DualQuaternion::lerp`]. Normalized linear interpolations is also called
    /// **dual quaternion linear blending (DLB)**.
    ///
    /// This version of normalized linear interpolation normalizes with respect to the real
    /// semi-norm of the dual quaternion, so it may not produce a genuine screw transformation
    /// in the case of interpolating two unit dual quaternions. In particular,
    /// if `qq = qr + qd * eps`, Study's condition `dot(qr, qd) == 0` may not be satisfied and thus
    /// `nlerp` may not correspond to a genuine rigid body transformation. In particular, dual
    /// quaternion blending only produces rigid blends when the interpolants are both pure
    /// translations with non-zero real part, or they are both pure rotations. DLB only produces
    /// **approximate** rigid blend when the interpolants are both unit dual quaternions with a
    /// non-zero and a non-zero translation.
    ///
    /// The formula for normalized linear interpolation is given as follows: let `qq0` and `qq1` be
    /// dual quaternions, and let `t` be a number in the interval `[0, 1]`. Then the
    /// **normalized linear interpolation** of `qq0` and `qq1` at `t` is given by
    ///
    /// ```text
    ///                           ((1 - t) * qq0 + t * qq1
    /// nlerp(q0, q1, t) := ------------------------------------.
    ///                      real_norm((1 - t) * qq0 + t * qq1)
    ///
    /// ```
    ///
    /// In particular, `nlerp` computes `lerp(q0, q1, t)`, then normalizes the result with respect
    /// to the real semi-norm. This method is not well-defined when the real part is zero.
    ///
    /// For more details on calculating rigid transformations with dual quaternions, see the
    /// references.
    ///
    /// ## References
    ///
    /// * [1] K. Daniilidis, "Hand-Eye Calibration Using Dual Quaternions,"
    ///   *The International Journal of Robotics Research*, vol. 18, no. 3,
    ///   pp. 286–298, 1999.
    /// * [2] L. Kavan, S. Collins, C. O'Sullivan, and J. Žára, "Dual Quaternions
    ///   for Rigid Transformation Blending," Technical Report TCD-CS-2006-46,
    ///   Trinity College Dublin, 2006.
    /// * [3] L. Kavan, S. Collins, J. Žára, and C. O'Sullivan, "Skinning with
    ///   Dual Quaternions," in *Proceedings of the 2007 Symposium on Interactive
    ///   3D Graphics and Games (I3D '07)*, pp. 39–46, 2007.
    ///
    /// # Examples
    ///
    /// Normalized linear interpolation between two non-zero dual quaternions.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Vector3,
    /// # };
    /// #
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::new( 0.0_f64,  0.7_f64, -0.5_f64,  0.0_f64),
    ///     Quaternion::new( 1.0_f64, -0.4_f64,  0.0_f64,  1.0_f64),
    /// );
    /// let qq2 = DualQuaternion::from_parts(
    ///     Quaternion::new( 2.0_f64, -1.7_f64,  1.5_f64,  0.0_f64),
    ///     Quaternion::new(-3.0_f64,  0.2_f64,  1.0_f64, -1.0_f64),
    /// );
    /// let expected_0_00 = DualQuaternion::from_parts(
    ///     Quaternion::new(0.0000000000000000_f64,  0.8137334712067350_f64, -0.5812381937190964_f64, 0.0000000000000000_f64),
    ///     Quaternion::new(1.1624763874381930_f64, -0.4649905549752771_f64,  0.0000000000000000_f64, 1.1624763874381930_f64),
    /// );
    /// let expected_1_00 = DualQuaternion::from_parts(
    ///     Quaternion::new( 0.6615412016556225_f64, -0.5623100214072791_f64, 0.4961559012417169_f64,  0.0000000000000000_f64),
    ///     Quaternion::new(-0.9923118024834337_f64,  0.0661541201655623_f64, 0.3307706008278112_f64, -0.3307706008278112_f64),
    /// );
    /// let expected_0_50 = DualQuaternion::from_parts(
    ///     Quaternion::new( 0.8164965809277260_f64, -0.4082482904638630_f64, 0.4082482904638630_f64, 0.0000000000000000_f64),
    ///     Quaternion::new(-0.8164965809277260_f64, -0.0816496580927726_f64, 0.4082482904638630_f64, 0.0000000000000000_f64),
    /// );
    /// let expected_0_25 = DualQuaternion::from_parts(
    ///     Quaternion::new(0.9805806756909202_f64,  0.1961161351381840_f64, 0.0000000000000000_f64, 0.0000000000000000_f64),
    ///     Quaternion::new(0.0000000000000000_f64, -0.4902903378454601_f64, 0.4902903378454601_f64, 0.9805806756909202_f64),
    /// );
    /// let expected_0_75 = DualQuaternion::from_parts(
    ///     Quaternion::new( 0.7102705857155676_f64, -0.5208650961914162_f64, 0.4735137238103784_f64,  0.0000000000000000_f64),
    ///     Quaternion::new(-0.9470274476207568_f64,  0.0236756861905189_f64, 0.3551352928577838_f64, -0.2367568619051892_f64),
    /// );
    /// #
    /// # let expected_0_00_exact = DualQuaternion::from_parts(
    /// #     Quaternion::from_parts(
    /// #         0_f64,
    /// #         Vector3::new( f64::sqrt(49_f64 / 74_f64), -f64::sqrt(25_f64 / 74_f64), 0_f64)
    /// #     ),
    /// #     Quaternion::from_parts(
    /// #         f64::sqrt(100_f64 / 74_f64),
    /// #         Vector3::new(-f64::sqrt(16_f64 / 74_f64),  0_f64, f64::sqrt(100_f64 / 74_f64)),
    /// #     ),
    /// # );
    /// # let expected_1_00_exact = DualQuaternion::from_parts(
    /// #     Quaternion::from_parts(
    /// #         f64::sqrt(200_f64 / 457_f64),
    /// #         Vector3::new(-f64::sqrt(289_f64 / 914_f64), f64::sqrt(225_f64 / 914_f64), 0_f64),
    /// #     ),
    /// #     Quaternion::from_parts(
    /// #         -f64::sqrt(450_f64 / 457_f64),
    /// #         Vector3::new(f64::sqrt(2_f64 / 457_f64), f64::sqrt(50_f64 / 457_f64), -f64::sqrt(50_f64 / 457_f64)),
    /// #     ),
    /// # );
    /// # let expected_0_50_exact = DualQuaternion::from_parts(
    /// #     Quaternion::from_parts(
    /// #         f64::sqrt(2_f64 / 3_f64),
    /// #         Vector3::new(-f64::sqrt(1_f64 / 6_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    /// #     ),
    /// #     Quaternion::from_parts(
    /// #         -f64::sqrt(2_f64 / 3_f64),
    /// #         Vector3::new(-f64::sqrt(1_f64 / 150_f64), f64::sqrt(1_f64 / 6_f64), 0_f64),
    /// #     ),
    /// # );
    /// # let expected_0_25_exact = DualQuaternion::from_parts(
    /// #     Quaternion::from_parts(
    /// #         f64::sqrt(25_f64 / 26_f64),
    /// #         Vector3::new(f64::sqrt(1_f64 / 26_f64), 0_f64, 0_f64),
    /// #     ),
    /// #     Quaternion::from_parts(
    /// #         0_f64,
    /// #         Vector3::new(-f64::sqrt(25_f64 / 104_f64), f64::sqrt(25_f64 / 104_f64), f64::sqrt(100_f64 / 104_f64)),
    /// #     ),
    /// # );
    /// # let expected_0_75_exact = DualQuaternion::from_parts(
    /// #     Quaternion::from_parts(
    /// #         f64::sqrt(225_f64 / 446_f64),
    /// #         Vector3::new(-f64::sqrt(121_f64 / 446_f64), f64::sqrt(100_f64 / 446_f64), 0_f64),
    /// #     ),
    /// #     Quaternion::from_parts(
    /// #         -f64::sqrt(1600_f64 / 1784_f64),
    /// #         Vector3::new(f64::sqrt(1_f64 / 1784_f64), f64::sqrt(225_f64 / 1784_f64), -f64::sqrt(100_f64 / 1784_f64)),
    /// #     ),
    /// # );
    /// #
    /// # assert_relative_eq!(expected_0_00, expected_0_00_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(expected_1_00, expected_1_00_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(expected_0_50, expected_0_50_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(expected_0_25, expected_0_25_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(expected_0_75, expected_0_75_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// assert_relative_eq!(qq1.nlerp(&qq2, 0.0_f64),  expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.nlerp(&qq2, 1.0_f64),  expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.nlerp(&qq2, 0.5_f64),  expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.nlerp(&qq2, 0.25_f64), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq1.nlerp(&qq2, 0.75_f64), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Normalized linear interpolation between two translations.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Vector3,
    /// # };
    /// #
    /// fn apply_point(translation: &DualQuaternion<f64>, point: &Point3<f64>) -> Point3<f64> {
    ///     let dual_point = DualQuaternion::new_dual_point(*point);
    ///     let translated_dual_point = translation * dual_point * translation.conjugate_cross();
    ///     let translated_vector = translated_dual_point.dual.vector();
    ///
    ///     Point3::from_vector(&translated_vector)
    /// }
    ///
    /// let distance0 = Vector3::new(-1_f64,  3_f64, 4_f64);
    /// let distance1 = Vector3::new( 2_f64, -3_f64, 1_f64);
    /// let distance_0_50 = Vector3::new(1_f64 / 2_f64, 0_f64, 5_f64 / 2_f64);
    /// let qq0 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance0 / 2_f64),
    /// );
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance1 / 2_f64),
    /// );
    /// let qq_0_50 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance_0_50 / 2_f64),
    /// );
    ///
    /// assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64), qq0,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64), qq1,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64), qq_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// # assert_eq!(qq0.real.dot(&qq0.dual), 0_f64);
    /// # assert_eq!(qq1.real.dot(&qq1.dual), 0_f64);
    /// # assert_eq!(qq_0_50.real.dot(&qq_0_50.dual), 0_f64);
    /// #
    ///
    /// let point = Point3::new(2_f64, 3_f64, -5_f64);
    /// let expected_0_00 = point + distance0;
    /// let expected_1_00 = point + distance1;
    /// let expected_0_50 = point + distance_0_50;
    /// let result_0_00 = apply_point(&qq0.nlerp(&qq1, 0.0_f64), &point);
    /// let result_1_00 = apply_point(&qq0.nlerp(&qq1, 1.0_f64), &point);
    /// let result_0_50 = apply_point(&qq0.nlerp(&qq1, 0.5_f64), &point);
    /// #
    /// # assert_relative_eq!(apply_point(&qq0,     &point), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq1,     &point), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_50, &point), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// assert_relative_eq!(result_0_00, expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_1_00, expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_50, expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Normalized linear interpolation between two dual quaternions representing rotations.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// fn apply_point(rotation: &DualQuaternion<f64>, point: &Point3<f64>) -> Point3<f64> {
    ///     let dual_point = DualQuaternion::new_dual_point(*point);
    ///     let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
    ///     let rotated_vector = rotated_dual_point.dual.vector();
    ///
    ///     Point3::from_vector(&rotated_vector)
    /// }
    ///
    /// let angle0 = Radians(f64::consts::FRAC_PI_4);
    /// let angle1 = Radians(3_f64 * f64::consts::FRAC_PI_4);
    /// let angle_0_50 = Radians(f64::consts::FRAC_PI_2);
    /// let qq0 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle0);
    /// let qq1 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle1);
    /// let qq_0_50 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle_0_50);
    ///
    /// assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64), qq0,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64), qq1,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.nlerp(&qq1, 0.5_f64), qq_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// # assert_eq!(qq0.real.dot(&qq0.dual), 0_f64);
    /// # assert_eq!(qq1.real.dot(&qq1.dual), 0_f64);
    /// # assert_eq!(qq_0_50.real.dot(&qq_0_50.dual), 0_f64);
    /// #
    /// # let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    /// # let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    /// # let cos_3_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    /// # let sin_3_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    /// # let cos_pi_over_4 = 1_f64 /  f64::sqrt(2_f64);
    /// # let sin_pi_over_4 = 1_f64 / f64::sqrt(2_f64);
    /// # let qq0_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_pi_over_8, 0_f64, 0_f64, sin_pi_over_8),
    /// #     Quaternion::zero(),
    /// # );
    /// # let qq1_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_3_pi_over_8, 0_f64, 0_f64, sin_3_pi_over_8),
    /// #     Quaternion::zero(),
    /// # );
    /// # let qq_0_50_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_pi_over_4, 0_f64, 0_f64, sin_pi_over_4),
    /// #     Quaternion::zero(),
    /// # );
    /// #
    /// # assert_relative_eq!(qq0,     qq0_exact,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(qq1,     qq1_exact,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(qq_0_50, qq_0_50_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// let point = Point3::new(1_f64, 0_f64, 0_f64);
    /// let expected_0_00 = Point3::new( f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 0_f64);
    /// let expected_1_00 = Point3::new(-f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 0_f64);
    /// let expected_0_50 = Point3::new( 0_f64,                    1_f64,                    0_f64);
    /// let result_0_00 = apply_point(&qq0.nlerp(&qq1, 0.0_f64), &point);
    /// let result_1_00 = apply_point(&qq0.nlerp(&qq1, 1.0_f64), &point);
    /// let result_0_50 = apply_point(&qq0.nlerp(&qq1, 0.5_f64), &point);
    /// #
    /// # assert_relative_eq!(apply_point(&qq0,     &point), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq1,     &point), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_50, &point), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// assert_relative_eq!(result_0_00, expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_1_00, expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_50, expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Normalized linear interpolation between two screw motions. The first one has a translation
    /// of zero, that that all it does is apply a rotation. The second one applies a rotation and
    /// a translation.
    ///
    /// ```
    /// # use approx_cmp::{assert_relative_eq, assert_relative_ne};
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// fn apply_point(screw: &DualQuaternion<f64>, point: &Point3<f64>) -> Point3<f64> {
    ///     let dual_point = DualQuaternion::new_dual_point(*point);
    ///     let screwed_dual_point = screw * dual_point * screw.conjugate_cross();
    ///     let screwed_vector = screwed_dual_point.dual.vector();
    ///
    ///     Point3::from_vector(&screwed_vector)
    /// }
    ///
    /// let distance0 = Vector3::new(0_f64, 0_f64, 0_f64);
    /// let distance1 = Vector3::new(0_f64, 0_f64, 1_f64);
    /// let distance_0_50 = Vector3::new(0_f64, 0_f64, 1_f64 / 2_f64);
    /// let angle0 = Radians(f64::consts::FRAC_PI_4);
    /// let angle1 = Radians(3_f64 * f64::consts::FRAC_PI_4);
    /// let angle_0_50 = Radians(f64::consts::FRAC_PI_2);
    /// let qq0 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle0,
    ///     &distance0,
    /// );
    /// let qq1 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle1,
    ///     &distance1,
    /// );
    /// let qq_0_50 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle_0_50,
    ///     &distance_0_50,
    /// );
    ///
    /// assert_relative_eq!(qq0.nlerp(&qq1, 0.0_f64), qq0,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.nlerp(&qq1, 1.0_f64), qq1,    abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    ///
    /// // A given screw motion can be represented by multiple dual quaternions, i.e. a given
    /// // unit dual quaternion does not uniquely represent a given screw motion.
    /// assert_relative_ne!(qq0.nlerp(&qq1, 0.5_f64), qq_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// # assert_eq!(qq0.real.dot(&qq0.dual), 0_f64);
    /// # assert_eq!(qq1.real.dot(&qq1.dual), 0_f64);
    /// # assert_eq!(qq_0_50.real.dot(&qq_0_50.dual), 0_f64);
    /// #
    ///
    /// let point = Point3::new(1_f64, 0_f64, 0_f64);
    /// let expected_0_00 = Point3::new( f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 0_f64);
    /// let expected_1_00 = Point3::new(-f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 1_f64);
    /// let expected_0_50 = Point3::new( 0_f64,                    1_f64,                    1_f64 / 2_f64);
    /// let result_0_00 = apply_point(&qq0.nlerp(&qq1, 0.0_f64), &point);
    /// let result_1_00 = apply_point(&qq0.nlerp(&qq1, 1.0_f64), &point);
    /// let result_0_50 = apply_point(&qq0.nlerp(&qq1, 0.5_f64), &point);
    /// #
    /// # assert_relative_eq!(apply_point(&qq0,     &point), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq1,     &point), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_50, &point), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(
    /// #     apply_point(&qq_0_50, &point),
    /// #     apply_point(&qq0.nlerp(&qq1, 0.5_f64), &point),
    /// #     abs_diff_all <= 1e-10,
    /// #     relative_all <= <f64>::EPSILON,
    /// # );
    /// #
    ///
    /// assert_relative_eq!(result_0_00, expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_1_00, expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_50, expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn nlerp(&self, other: &Self, amount: S) -> Self {
        let mut result = self.lerp(other, amount);
        result.normalize_mut();

        result
    }

    /// Compute the screw linear interpolation between two dual quaternions.
    ///
    /// This method is well-defined only for unit dual quaternions. When the end points `qq0` and
    /// `qq1` represent rigid transformation, each interpolated dual quaternion calculated by this
    /// method is also approximately a rigid transformation.
    ///
    /// In particular, this method approximately satisfies the following: Let `qq0` and `qq1` be
    /// dual quaternions such that `real_norm(qq0) == 1`, `real_norm(qq1) == 1`,
    /// `dot(qq0.real, qq0.dual) == 0`, and `dot(qq1.real, qq1.dual) == 0`. Then
    ///
    /// ```text
    /// forall t :: [0, 1]. qq_t := sclerp(qq0, qq1, t) ==>
    ///     dot(real(qq_t), dual(qq_t)) == 0 and real_norm(qq_t) == 1
    /// ```
    ///
    /// so that each interpolated dual quaternion is also a rigid transformation when `qq0` and
    /// `qq1` are rigid transformations.
    ///
    /// # Formal Properties Of Screw Linear Interpolation
    ///
    /// ## Defining ScLERP
    ///
    /// The cosine and sine of the dual angle `aa := a1 + a2 * eps` satisfy the following
    ///
    /// ```text
    /// cos(aa) := cos(a1 + a2 * eps) == cos(a1) - a2 * sin(a1) * eps
    /// sin(aa) := sin(a1 + a2 * eps) == sin(a1) + a2 * cos(a1) * eps
    /// ```
    ///
    /// Let `qq0` and `qq1` be unit dual quaternions satisfying Study's condition. Let `qq0_inv`
    /// be the inverse of `qq0`. Every unit dual quaternion `qq` can be written in the form
    ///
    /// ```text
    /// qq == cos(aa / 2) + sin(aa / 2) * ss
    /// ```
    ///
    /// where `ss := l + m * eps` is a unit dual vector with zero scalar part representing the
    /// line about which `qq` represents a screw motion, and `aa := a + d * eps` is the dual
    /// angle representing the rotation angle and displacement distance for the screw motion.
    ///
    /// The power of a unit dual quaternion `qq` raised to the power `t` is given by
    ///
    /// ```text
    /// qq^t := cos(t * (aa / 2)) + ss * sin(t * (aa / 2)).
    /// ```
    ///
    /// The cosine of `qq^t` unpacks as
    ///
    /// ```text
    /// cos(t * (aa / 2)) == cos(t * (a + d * eps) / 2)
    ///                   == cos((t * a + t * d + eps) / 2)
    ///                   == cos((t * a / 2) + (t * d / 2) * eps).
    ///                   == cos(t * (a / 2)) - (t * (d / 2)) * sin(t * (d / 2)) * eps.
    /// ```
    ///
    /// and the sine of `qq^t` unpack as
    ///
    /// ```text
    /// sin(t * (aa / 2)) == sin(t * (a + d * eps) / 2)
    ///                   == sin((t * a + t * d + eps) / 2)
    ///                   == sin((t * a / 2) + (t * d / 2) * eps)
    ///                   == sin(t * (a / 2)) + (t * (d / 2)) * cos(t * (d / 2)) * eps
    /// ```
    ///
    /// so that
    ///
    /// ```text
    /// qq^t := cos(t * (aa / 2)) + ss * sin(t * (aa / 2))
    ///      == cos(t * (a / 2)) + sin(t * (a / 2)) * l
    ///       + (-(t * d / 2) * sin(t * (a / 2)) + (t * d / 2) * cos(t * (a / 2)) * l + sin(t * (a / 2)) * m) * eps
    /// ```
    ///
    /// where `l` is the screw axis, `m` is the moment vector, `a` is the angle of rotation about
    /// `l` represented by `qq`.
    ///
    /// The **screw linear interpolation** of `qq0` and `qq1` at `t` is given by
    ///
    /// ```text
    /// sclerp(qq0, qq1, t) := qq0 * (inverse(qq0) * qq1)^t.
    /// ```
    ///
    /// We now need to work out how to compute screw linear interpolation.
    ///
    /// ## Computing ScLERP
    ///
    /// From screw theory, the expression `inverse(qq0) * qq1` represents the
    /// **relative difference** between the unit dual quaternions `qq0` and `qq1`. We can represent
    /// this unit dual quaternion in **Plücker coordinates** via
    ///
    /// ```text
    /// inverse(qq0) * qq1 == qr_s + qr_v + (qd_s + qd_v) * eps
    /// ```
    ///
    /// where
    ///
    /// ```text
    /// qr_s == cos(theta / 2)
    /// qr_v == sin(theta / 2) * l
    /// qd_s == -(d / 2) * sin(theta / 2)
    /// qd_v == sin(theta / 2) * m + (d / 2) * cos(theta / 2) * l
    /// ```
    ///
    /// where `theta` is the relative angle between the dual quaternions, `l` is the screw axis
    /// (the axis of rotation and translation), `d` is the translation distance along the screw
    /// axis, and `m` is the moment vector. We can derive the screw parameters from
    /// `inverse(qq0) * qq1` as
    ///
    /// ```text
    /// a =  2 * arccos(qr_s)
    /// d = -(2 / sin(a / 2)) * qd_v
    /// l =  (1 / sin(a / 2) * qr_v
    /// m =  (1 / sin(a / 2)) * qd_v - (d / 2) * (cos(a / 2) / sin(a / 2)) * l
    /// ```
    ///
    /// The power of the difference then becomes
    ///
    /// ```text
    /// (inverse(qq0) * qq1)^t
    ///     := cos(t * (aa / 2)) + ss * sin(t * (aa / 2))
    ///     == cos(t * (a / 2)) + sin(t * (a / 2)) * l
    ///      + (-(t * d / 2) * sin(t * (a / 2)) + (t * d / 2) * cos(t * (a / 2)) * l + sin(t * (a / 2)) * m) * eps
    ///     == { cos((t * a) / 2) + ss * sin((t * a) / 2) * l }
    ///      + { (-(t * d / 2) * sin((t * a) / 2) + (t * d / 2) * cos((t * a) / 2) * l + sin((t * a) / 2) * m) } * eps
    /// ```
    ///
    /// where the screw parameters `a`, `d`, `l`, and `m` were derived from `inverse(qq0) * qq1`.
    /// We compute the screw linear inerpolation at `t` between `qq0` and `qq1` by first
    /// calculating `inverse(qq0) * qq1`, extracting the screw parameters, applying the
    /// screw parameters to compute `(inverse(qq0) * qq1)^t`, then finally computing the screw
    /// linear interpolation by `qq0 * (inverse(qq0) * qq1)^t`.
    ///
    /// At the end points, we have `sclerp(qq0, qq1, 0) == qq0` and `sclerp(qq0, qq1, 1) == qq1`.
    /// To see this, observe that
    ///
    /// ```text
    /// sclerp(qq0, qq1, 0) == qq0 * (inverse(qq0) * qq1)^0
    ///                     == qq0 * id_DQ
    ///                     == qq0
    /// sclerp(qq0, qq1, 1) == qq0 * (inverse(qq0) * qq1)^1
    ///                     == qq0 * (inverse(qq0) * qq1
    ///                     == (qq0 * inverse(qq0)) * qq1
    ///                     == id_DQ * qq1
    ///                     == qq1
    /// ```
    ///
    /// For more details on calculating rigid transformations with dual quaternions, see the
    /// references.
    ///
    /// ## References
    ///
    /// * [1] K. Daniilidis, "Hand-Eye Calibration Using Dual Quaternions,"
    ///   *The International Journal of Robotics Research*, vol. 18, no. 3,
    ///   pp. 286–298, 1999.
    /// * [2] L. Kavan, S. Collins, C. O'Sullivan, and J. Žára, "Dual Quaternions
    ///   for Rigid Transformation Blending," Technical Report TCD-CS-2006-46,
    ///   Trinity College Dublin, 2006.
    /// * [3] L. Kavan, S. Collins, J. Žára, and C. O'Sullivan, "Skinning with
    ///   Dual Quaternions," in *Proceedings of the 2007 Symposium on Interactive
    ///   3D Graphics and Games (I3D '07)*, pp. 39–46, 2007.
    ///
    /// # Examples
    ///
    /// Screw linear interpolating between two unit dual quaternions representing translations.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Vector3,
    /// # };
    /// #
    /// fn apply_point(translation: &DualQuaternion<f64>, point: &Point3<f64>) -> Point3<f64> {
    ///     let dual_point = DualQuaternion::new_dual_point(*point);
    ///     let translated_dual_point = translation * dual_point * translation.conjugate_cross();
    ///     let translated_vector = translated_dual_point.dual.vector();
    ///
    ///     Point3::from_vector(&translated_vector)
    /// }
    ///
    /// let distance0 = Vector3::new(-1_f64,  3_f64, 4_f64);
    /// let distance1 = Vector3::new( 2_f64, -3_f64, 1_f64);
    /// let distance_0_50 = Vector3::new( 1_f64 / 2_f64,  0_f64,         5_f64 / 2_f64);
    /// let distance_0_25 = Vector3::new(-1_f64 / 4_f64,  3_f64 / 2_f64, 13_f64 / 4_f64);
    /// let distance_0_75 = Vector3::new( 5_f64 / 4_f64, -3_f64 / 2_f64, 7_f64 / 4_f64);
    /// let qq0 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance0 / 2_f64),
    /// );
    /// let qq1 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance1 / 2_f64),
    /// );
    /// let qq_0_50 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance_0_50 / 2_f64),
    /// );
    /// let qq_0_25 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance_0_25 / 2_f64),
    /// );
    /// let qq_0_75 = DualQuaternion::from_parts(
    ///     Quaternion::from_parts(1_f64, Vector3::zero()),
    ///     Quaternion::from_parts(0_f64, distance_0_75 / 2_f64),
    /// );
    ///
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  qq_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), qq_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), qq_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// # assert_eq!(qq0.real_norm(), 1_f64);
    /// # assert_eq!(qq1.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_50.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_25.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_75.real_norm(), 1_f64);
    /// #
    /// # assert_eq!(qq0.real.dot(&qq0.dual), 0_f64);
    /// # assert_eq!(qq1.real.dot(&qq1.dual), 0_f64);
    /// # assert_eq!(qq_0_50.real.dot(&qq_0_50.dual), 0_f64);
    /// # assert_eq!(qq_0_25.real.dot(&qq_0_25.dual), 0_f64);
    /// # assert_eq!(qq_0_75.real.dot(&qq_0_75.dual), 0_f64);
    /// #
    ///
    /// let point = Point3::new(2_f64, 3_f64, -5_f64);
    /// let expected_0_00 = point + distance0;
    /// let expected_1_00 = point + distance1;
    /// let expected_0_50 = point + distance_0_50;
    /// let expected_0_25 = point + distance_0_25;
    /// let expected_0_75 = point + distance_0_75;
    /// let result_0_00 = apply_point(&qq0.sclerp(&qq1, 0.0_f64), &point);
    /// let result_1_00 = apply_point(&qq0.sclerp(&qq1, 1.0_f64), &point);
    /// let result_0_50 = apply_point(&qq0.sclerp(&qq1, 0.5_f64), &point);
    /// let result_0_25 = apply_point(&qq0.sclerp(&qq1, 0.25_f64), &point);
    /// let result_0_75 = apply_point(&qq0.sclerp(&qq1, 0.75_f64), &point);
    /// #
    /// # assert_relative_eq!(apply_point(&qq0,     &point), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq1,     &point), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_50, &point), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_25, &point), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_75, &point), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// assert_relative_eq!(result_0_00, expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_1_00, expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_50, expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_25, expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_75, expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Screw linear interpolation between two unit dual quaternions representing rotations.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// fn apply_point(rotation: &DualQuaternion<f64>, point: &Point3<f64>) -> Point3<f64> {
    ///     let dual_point = DualQuaternion::new_dual_point(*point);
    ///     let rotated_dual_point = rotation * dual_point * rotation.conjugate_cross();
    ///     let rotated_vector = rotated_dual_point.dual.vector();
    ///
    ///     Point3::from_vector(&rotated_vector)
    /// }
    ///
    /// let angle0 = Radians(f64::consts::FRAC_PI_4);
    /// let angle1 = Radians(3_f64 * f64::consts::FRAC_PI_4);
    /// let angle_0_50 = Radians(f64::consts::FRAC_PI_2);
    /// let angle_0_25 = Radians(3_f64 * f64::consts::FRAC_PI_8);
    /// let angle_0_75 = Radians(5_f64 * f64::consts::FRAC_PI_8);
    /// let qq0 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle0);
    /// let qq1 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle1);
    /// let qq_0_50 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle_0_50);
    /// let qq_0_25 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle_0_25);
    /// let qq_0_75 = DualQuaternion::from_axis_angle(&Unit::from_value(Vector3::unit_z()), angle_0_75);
    ///
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  qq_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), qq_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), qq_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// # assert_eq!(qq0.real_norm(), 1_f64);
    /// # assert_eq!(qq1.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_50.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_25.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_75.real_norm(), 1_f64);
    /// #
    /// # assert_eq!(qq0.real.dot(&qq0.dual), 0_f64);
    /// # assert_eq!(qq1.real.dot(&qq1.dual), 0_f64);
    /// # assert_eq!(qq_0_50.real.dot(&qq_0_50.dual), 0_f64);
    /// # assert_eq!(qq_0_25.real.dot(&qq_0_25.dual), 0_f64);
    /// # assert_eq!(qq_0_75.real.dot(&qq_0_75.dual), 0_f64);
    /// #
    /// # let cos_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    /// # let sin_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    /// # let cos_3_pi_over_8 = f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64;
    /// # let sin_3_pi_over_8 = f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64;
    /// # let cos_pi_over_4 = 1_f64 /  f64::sqrt(2_f64);
    /// # let sin_pi_over_4 = 1_f64 / f64::sqrt(2_f64);
    /// # let cos_3_pi_over_16 = f64::sqrt(2_f64 + f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64;
    /// # let sin_3_pi_over_16 = f64::sqrt(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64;
    /// # let cos_5_pi_over_16 = f64::sqrt(2_f64 - f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64;
    /// # let sin_5_pi_over_16 = f64::sqrt(2_f64 + f64::sqrt(2_f64 - f64::sqrt(2_f64))) / 2_f64;
    /// # let qq0_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_pi_over_8, 0_f64, 0_f64, sin_pi_over_8),
    /// #     Quaternion::zero(),
    /// # );
    /// # let qq1_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_3_pi_over_8, 0_f64, 0_f64, sin_3_pi_over_8),
    /// #     Quaternion::zero(),
    /// # );
    /// # let qq_0_50_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_pi_over_4, 0_f64, 0_f64, sin_pi_over_4),
    /// #     Quaternion::zero(),
    /// # );
    /// # let qq_0_25_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_3_pi_over_16, 0_f64, 0_f64, sin_3_pi_over_16),
    /// #     Quaternion::zero(),
    /// # );
    /// # let qq_0_75_exact = DualQuaternion::from_parts(
    /// #     Quaternion::new(cos_5_pi_over_16, 0_f64, 0_f64, sin_5_pi_over_16),
    /// #     Quaternion::zero(),
    /// # );
    /// #
    /// # assert_relative_eq!(qq0,     qq0_exact,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(qq1,     qq1_exact,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(qq_0_50, qq_0_50_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(qq_0_25, qq_0_25_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(qq_0_75, qq_0_75_exact, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// let point = Point3::new(1_f64, 0_f64, 0_f64);
    /// let expected_0_00 = Point3::new( f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 0_f64);
    /// let expected_1_00 = Point3::new(-f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 0_f64);
    /// let expected_0_50 = Point3::new( 0_f64,                    1_f64,                    0_f64);
    /// let expected_0_25 = Point3::new( f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64, 0_f64);
    /// let expected_0_75 = Point3::new(-f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64, f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64, 0_f64);
    /// let result_0_00 = apply_point(&qq0.sclerp(&qq1, 0.0_f64), &point);
    /// let result_1_00 = apply_point(&qq0.sclerp(&qq1, 1.0_f64), &point);
    /// let result_0_50 = apply_point(&qq0.sclerp(&qq1, 0.5_f64), &point);
    /// let result_0_25 = apply_point(&qq0.sclerp(&qq1, 0.25_f64), &point);
    /// let result_0_75 = apply_point(&qq0.sclerp(&qq1, 0.75_f64), &point);
    /// #
    /// # assert_relative_eq!(apply_point(&qq0,     &point), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq1,     &point), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_50, &point), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_25, &point), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_75, &point), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// assert_relative_eq!(result_0_00, expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_1_00, expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_50, expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_25, expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_75, expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Screw linear interpolation between two screw motions. The first one has a translation
    /// of zero, that that all it does is apply a rotation. The second one applies a rotation and
    /// a translation.
    ///
    /// ```
    /// # use approx_cmp::{assert_relative_eq, assert_ulps_eq};
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Point3,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// fn apply_point(screw: &DualQuaternion<f64>, point: &Point3<f64>) -> Point3<f64> {
    ///     let dual_point = DualQuaternion::new_dual_point(*point);
    ///     let screwed_dual_point = screw * dual_point * screw.conjugate_cross();
    ///     let screwed_vector = screwed_dual_point.dual.vector();
    ///
    ///     Point3::from_vector(&screwed_vector)
    /// }
    ///
    /// let distance0 = Vector3::new(0_f64, 0_f64, 0_f64);
    /// let distance1 = Vector3::new(0_f64, 0_f64, 1_f64);
    /// let distance_0_50 = Vector3::new(0_f64, 0_f64, 1_f64 / 2_f64);
    /// let distance_0_25 = Vector3::new(0_f64, 0_f64, 1_f64 / 4_f64);
    /// let distance_0_75 = Vector3::new(0_f64, 0_f64, 3_f64 / 4_f64);
    /// let angle0 = Radians(f64::consts::FRAC_PI_4);
    /// let angle1 = Radians(3_f64 * f64::consts::FRAC_PI_4);
    /// let angle_0_50 = Radians(f64::consts::FRAC_PI_2);
    /// let angle_0_25 = Radians(3_f64 * f64::consts::FRAC_PI_8);
    /// let angle_0_75 = Radians(5_f64 * f64::consts::FRAC_PI_8);
    /// let qq0 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle0,
    ///     &distance0,
    /// );
    /// let qq1 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle1,
    ///     &distance1,
    /// );
    /// let qq_0_50 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle_0_50,
    ///     &distance_0_50,
    /// );
    /// let qq_0_25 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle_0_25,
    ///     &distance_0_25,
    /// );
    /// let qq_0_75 = DualQuaternion::from_axis_angle_translation(
    ///     &Unit::from_value(Vector3::unit_z()),
    ///     angle_0_75,
    ///     &distance_0_75,
    /// );
    ///
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.0_f64),  qq0,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 1.0_f64),  qq1,     abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.5_f64),  qq_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.25_f64), qq_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(qq0.sclerp(&qq1, 0.75_f64), qq_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    /// # assert_eq!(qq0.real_norm(), 1_f64);
    /// # assert_eq!(qq1.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_50.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_25.real_norm(), 1_f64);
    /// # assert_eq!(qq_0_75.real_norm(), 1_f64);
    /// #
    /// # assert_eq!(qq0.real.dot(&qq0.dual), 0_f64);
    /// # assert_eq!(qq1.real.dot(&qq1.dual), 0_f64);
    /// # assert_ulps_eq!(qq_0_50.real.dot(&qq_0_50.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    /// # assert_ulps_eq!(qq_0_25.real.dot(&qq_0_25.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    /// # assert_ulps_eq!(qq_0_75.real.dot(&qq_0_75.dual), 0_f64, abs_diff_all <= 1e-10, ulps_all <= 4_u64);
    /// #
    ///
    /// let point = Point3::new(1_f64, 0_f64, 0_f64);
    /// let expected_0_00 = Point3::new( f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 0_f64);
    /// let expected_1_00 = Point3::new(-f64::sqrt(1_f64 / 2_f64), f64::sqrt(1_f64 / 2_f64), 1_f64);
    /// let expected_0_50 = Point3::new(0_f64, 1_f64, 1_f64 / 2_f64);
    /// let expected_0_25 = Point3::new(
    ///     f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64,
    ///     f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64,
    ///     1_f64 / 4_f64,
    /// );
    /// let expected_0_75 = Point3::new(
    ///     -f64::sqrt(2_f64 - f64::sqrt(2_f64)) / 2_f64,
    ///      f64::sqrt(2_f64 + f64::sqrt(2_f64)) / 2_f64,
    ///      3_f64 / 4_f64,
    /// );
    /// let result_0_00 = apply_point(&qq0.sclerp(&qq1, 0.0_f64), &point);
    /// let result_1_00 = apply_point(&qq0.sclerp(&qq1, 1.0_f64), &point);
    /// let result_0_50 = apply_point(&qq0.sclerp(&qq1, 0.5_f64), &point);
    /// let result_0_25 = apply_point(&qq0.sclerp(&qq1, 0.25_f64), &point);
    /// let result_0_75 = apply_point(&qq0.sclerp(&qq1, 0.75_f64), &point);
    /// #
    /// # assert_relative_eq!(apply_point(&qq0,     &point), expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq1,     &point), expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_50, &point), expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_25, &point), expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// # assert_relative_eq!(apply_point(&qq_0_75, &point), expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// #
    ///
    /// assert_relative_eq!(result_0_00, expected_0_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_1_00, expected_1_00, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_50, expected_0_50, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_25, expected_0_25, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// assert_relative_eq!(result_0_75, expected_0_75, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn sclerp(&self, other: &Self, amount: S) -> Self {
        Self::sclerp_eps(self, other, amount, cglinalg_numeric::cast(0.0005))
    }

    #[inline]
    fn sclerp_eps(&self, other: &Self, amount: S, lerp_threshold: S) -> Self {
        let zero = S::zero();
        let one = S::one();
        let two = S::one() + S::one();
        let one_half = one / two;
        let normalized_self = self.normalize();
        let normalized_other = other.normalize();

        let normalized_other = if self.real.dot(&other.real) < zero {
            -normalized_other
        } else {
            normalized_other
        };

        let difference = normalized_self.conjugate_star() * normalized_other;
        let norm_squared = difference.real.vector().norm_squared();
        if SimdScalarSigned::abs(norm_squared) < lerp_threshold {
            /*
            let new_rotation = normalized_self.rotation();
            let translation_self = normalized_self.translation();
            let translation_other = normalized_other.translation();
            let new_translation = {
                let translation_amount = Quaternion::lerp(&translation_self, &translation_other, amount);
                new_rotation * translation_amount * one_half
            };
            return Self::from_parts(new_rotation, new_translation);
            */
            return Self::lerp(&normalized_self, &normalized_other, amount);
        }

        let cos_half_angle = difference.real.scalar();
        let sin_half_angle_squared = norm_squared;
        let one_over_sin_half_angle_squared = one / sin_half_angle_squared;
        let one_over_sin_half_angle = S::sqrt(one_over_sin_half_angle_squared);

        let mut pitch = -two * difference.dual.scalar() * one_over_sin_half_angle;
        let screw_axis = difference.real.vector() * one_over_sin_half_angle;
        let moment = {
            let lhs = difference.dual.vector() * one_over_sin_half_angle;
            let rhs = screw_axis * (pitch * cos_half_angle * one_half) * one_over_sin_half_angle;
            lhs - rhs
        };

        /*
        let sin_half_angle = S::sqrt(sin_half_angle_squared);
        let angle = amount * two * S::atan2(sin_half_angle, cos_half_angle);
        */
        let angle = amount * two * S::acos(cos_half_angle);
        pitch *= amount;

        let sin_amount_angle_over_two = S::sin(one_half * angle);
        let cos_amount_angle_over_two = S::cos(one_half * angle);

        let real = {
            let q_rs = cos_amount_angle_over_two;
            let q_rv = screw_axis * sin_amount_angle_over_two;
            Quaternion::from_parts(q_rs, q_rv)
        };
        let dual = {
            let q_ds = -pitch * one_half * sin_amount_angle_over_two;
            let q_dv = moment * sin_amount_angle_over_two + screw_axis * (pitch * one_half * cos_amount_angle_over_two);
            Quaternion::from_parts(q_ds, q_dv)
        };
        let difference_interpolated = DualQuaternion::from_parts(real, dual);

        normalized_self * difference_interpolated
    }

    /// Extracts the rotation part of a dual quaternion.
    ///
    /// The result from calling this method is only geometrically meaningful if the dual quaternion
    /// is a unit dual quaternion. In particular, let `qq` be a dual quaternion. then this
    /// function returns `qr := real(qq)`. When `qq` is a unit dual quaternion with
    /// `dot(qr, qd) == 0`, the real part `qr` is a unit quaternion representing a pure rotation.
    ///
    /// # Examples
    ///
    /// Extracting the rotation part of a dual quaternion representing a pure translation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let vector = Vector3::new(0_f64, 0_f64, 3_f64);
    /// let translation = DualQuaternion::from_translation(&vector);
    /// #
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// # assert_eq!(translation.real.dot(&translation.dual), 0_f64);
    /// #
    /// let expected = Quaternion::unit_s();
    /// let result = translation.rotation();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Extracting the rotation part of a dual quaternion representing a pure rotation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_2);
    /// let rotation = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// # assert_eq!(rotation.real.dot(&rotation.dual), 0_f64);
    /// #
    /// let expected = Quaternion::from_axis_angle(&axis, angle);
    /// let result = rotation.rotation();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Extracting the rotation part of a dual quaternion representing a screw transformation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_2);
    /// let translation = Vector3::new(0_f64, 0_f64, 3_f64);
    /// let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);
    /// #
    /// # assert_eq!(screw.real_norm(), 1_f64);
    /// # assert_eq!(screw.real.dot(&screw.dual), 0_f64);
    /// #
    /// let expected = Quaternion::from_axis_angle(&axis, angle);
    /// let result = screw.rotation();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn rotation(&self) -> Quaternion<S> {
        self.real
    }

    /// Extracts the translation parts of a dual quaternion.
    ///
    /// The result from calling this method is only geometrically meaningful if the dual quaternion
    /// is a unit dual quaternion. In particular, this method returns `2 * qd * conjugate(qr)`.
    ///
    /// To show why we Let `qq := qr + qs * eps` be a unit dual quaternion under the
    /// real semi-norm satisfying Study's condition, i.e. `dot(qr, qd) == 0`. Then `qr` is a unit
    /// quaternion representing a rotation, and `qd == qt * qr / 2` is the dual part of `qq`, and
    /// `qt` is a pure quaternion representing a translation vector. This function returns the
    /// quaternion `qt`, which is computed by `qt = 2 * qd * conjugate(qr)`. To derive this,
    /// multiplying the dual part by the real part, we have
    ///
    /// ```text
    /// qd * conjugate(qr) == qd * inverse(qr)
    ///                    == (1 / 2) * qt * qr * inverse(qr)
    ///                    == (1 / 2) * qt * (qr * inverse(qr))
    ///                    == (1 / 2) * qt
    /// ```
    ///
    /// where the first equality holds since `qr` is a unit quaternion such that
    /// `inverse(qr) == conjugate(qr) / |qr|^2 == conjugate(qr)` since `|qr| == 1`.
    /// Multiplying both sides by `2` gives
    ///
    /// ```text
    /// 2 * qd * conjugate(qr) == 2 * (1 / 2) * qt == qt
    /// ```
    ///
    /// which is the desired formula for the translation part of the unit dual quaternion
    /// representing a screw transformation.
    ///
    /// # Examples
    ///
    /// Extracting the translation part of a dual quaternion representing a pure translation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let vector = Vector3::new(0_f64, 0_f64, 3_f64);
    /// let translation = DualQuaternion::from_translation(&vector);
    /// #
    /// # assert_eq!(translation.real_norm(), 1_f64);
    /// # assert_eq!(translation.real.dot(&translation.dual), 0_f64);
    /// #
    /// let expected = Quaternion::from_pure(vector);
    /// let result = translation.translation();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Extracting the translation part of a dual quaternion representing a pure rotation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_2);
    /// let rotation = DualQuaternion::from_axis_angle(&axis, angle);
    /// #
    /// # assert_eq!(rotation.real_norm(), 1_f64);
    /// # assert_eq!(rotation.real.dot(&rotation.dual), 0_f64);
    /// #
    /// let expected = Quaternion::zero();
    /// let result = rotation.translation();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    ///
    /// Extracting the translation part of a dual quaternion representing a screw transformation.
    ///
    /// ```
    /// # use approx_cmp::assert_relative_eq;
    /// # use cglinalg_core::{
    /// #     DualQuaternion,
    /// #     Quaternion,
    /// #     Unit,
    /// #     Vector3,
    /// # };
    /// # use cglinalg_trigonometry::Radians;
    /// #
    /// # use core::f64;
    /// #
    /// let axis = Unit::from_value(Vector3::unit_z());
    /// let angle = Radians(f64::consts::FRAC_PI_2);
    /// let translation = Vector3::new(0_f64, 0_f64, 3_f64);
    /// let screw = DualQuaternion::from_axis_angle_translation(&axis, angle, &translation);
    /// #
    /// # assert_eq!(screw.real_norm(), 1_f64);
    /// # assert_eq!(screw.real.dot(&screw.dual), 0_f64);
    /// #
    /// let expected = Quaternion::from_pure(translation);
    /// let result = screw.translation();
    ///
    /// assert_relative_eq!(result, expected, abs_diff_all <= 1e-10, relative_all <= <f64>::EPSILON);
    /// ```
    #[inline]
    pub fn translation(&self) -> Quaternion<S> {
        let two = S::one() + S::one();

        self.dual * self.real.conjugate() * two
    }
}

impl<S> AsRef<[S; 8]> for DualQuaternion<S> {
    #[inline]
    fn as_ref(&self) -> &[S; 8] {
        unsafe { &*(self.real.as_ptr() as *const [S; 8]) }
    }
}

impl<S> AsRef<[[S; 4]; 2]> for DualQuaternion<S> {
    #[inline]
    fn as_ref(&self) -> &[[S; 4]; 2] {
        unsafe { &*(self.real.as_ptr() as *const [[S; 4]; 2]) }
    }
}

impl<S> AsRef<(S, S, S, S, S, S, S, S)> for DualQuaternion<S> {
    #[inline]
    fn as_ref(&self) -> &(S, S, S, S, S, S, S, S) {
        unsafe { &*(self.real.as_ptr() as *const (S, S, S, S, S, S, S, S)) }
    }
}

impl<S> AsMut<[S; 8]> for DualQuaternion<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut [S; 8] {
        unsafe { &mut *(self.real.as_mut_ptr() as *mut [S; 8]) }
    }
}

impl<S> AsMut<[[S; 4]; 2]> for DualQuaternion<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut [[S; 4]; 2] {
        unsafe { &mut *(self.real.as_mut_ptr() as *mut [[S; 4]; 2]) }
    }
}

impl<S> AsMut<(S, S, S, S, S, S, S, S)> for DualQuaternion<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut (S, S, S, S, S, S, S, S) {
        unsafe { &mut *(self.real.as_mut_ptr() as *mut (S, S, S, S, S, S, S, S)) }
    }
}

impl<S> ops::Index<usize> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = S;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::Range<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::Range<usize>) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::RangeTo<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::RangeTo<usize>) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::RangeFrom<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::RangeFrom<usize>) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::Index<ops::RangeFull> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = [S];

    #[inline]
    fn index(&self, index: ops::RangeFull) -> &Self::Output {
        let v: &[S; 8] = self.as_ref();
        &v[index]
    }
}

impl<S> ops::IndexMut<usize> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut S {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::Range<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::Range<usize>) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::RangeTo<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::RangeTo<usize>) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::RangeFrom<usize>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::RangeFrom<usize>) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> ops::IndexMut<ops::RangeFull> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn index_mut(&mut self, index: ops::RangeFull) -> &mut [S] {
        let v: &mut [S; 8] = self.as_mut();
        &mut v[index]
    }
}

impl<S> Default for DualQuaternion<S>
where
    S: SimdScalar,
{
    fn default() -> Self {
        Self {
            real: Quaternion::default(),
            dual: Quaternion::default(),
        }
    }
}

impl<S> From<(S, S, S, S, S, S, S, S)> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: (S, S, S, S, S, S, S, S)) -> DualQuaternion<S> {
        DualQuaternion::new(v.0, v.1, v.2, v.3, v.4, v.5, v.6, v.7)
    }
}

impl<S> From<[S; 8]> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: [S; 8]) -> DualQuaternion<S> {
        DualQuaternion::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }
}

impl<S> From<&(S, S, S, S, S, S, S, S)> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &(S, S, S, S, S, S, S, S)) -> DualQuaternion<S> {
        DualQuaternion::new(v.0, v.1, v.2, v.3, v.4, v.5, v.6, v.7)
    }
}

impl<S> From<&[S; 8]> for DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &[S; 8]) -> DualQuaternion<S> {
        DualQuaternion::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }
}

impl<'a, S> From<&'a [S; 8]> for &'a DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &'a [S; 8]) -> &'a DualQuaternion<S> {
        unsafe { &*(v as *const [S; 8] as *const DualQuaternion<S>) }
    }
}

impl<'a, S> From<&'a (S, S, S, S, S, S, S, S)> for &'a DualQuaternion<S>
where
    S: Copy,
{
    #[inline]
    fn from(v: &'a (S, S, S, S, S, S, S, S)) -> &'a DualQuaternion<S> {
        unsafe { &*(v as *const (S, S, S, S, S, S, S, S) as *const DualQuaternion<S>) }
    }
}

impl<S> From<DualQuaternion<S>> for Matrix4x4<S>
where
    S: SimdScalarSigned,
{
    #[inline]
    fn from(qq: DualQuaternion<S>) -> Matrix4x4<S> {
        qq.to_affine_matrix()
    }
}

impl<'a, S> From<&'a DualQuaternion<S>> for Matrix4x4<S>
where
    S: SimdScalarSigned,
{
    #[inline]
    fn from(qq: &'a DualQuaternion<S>) -> Matrix4x4<S> {
        qq.to_affine_matrix()
    }
}

impl<S> From<Unit<DualQuaternion<S>>> for Matrix4x4<S>
where
    S: SimdScalarSigned,
{
    #[inline]
    fn from(qq: Unit<DualQuaternion<S>>) -> Matrix4x4<S> {
        qq.as_ref().to_affine_matrix()
    }
}

impl<'a, S> From<&'a Unit<DualQuaternion<S>>> for Matrix4x4<S>
where
    S: SimdScalarSigned,
{
    #[inline]
    fn from(qq: &'a Unit<DualQuaternion<S>>) -> Matrix4x4<S> {
        qq.as_ref().to_affine_matrix()
    }
}

impl<S> fmt::Display for DualQuaternion<S>
where
    S: fmt::Display,
{
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        writeln!(formatter, "({}) + ({}) * eps", self.real, self.dual)
    }
}

impl<S> ops::Neg for DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn neg(self) -> Self::Output {
        DualQuaternion::from_parts(-self.real, -self.dual)
    }
}

impl<S> ops::Neg for &DualQuaternion<S>
where
    S: SimdScalarSigned,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn neg(self) -> Self::Output {
        DualQuaternion::from_parts(-self.real, -self.dual)
    }
}

impl<S> ops::Add<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<S> ops::Add<DualQuaternion<S>> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<S> ops::Add<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: &DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<'a, 'b, S> ops::Add<&'b DualQuaternion<S>> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn add(self, other: &'b DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real + other.real, self.dual + other.dual)
    }
}

impl<S> ops::Sub<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<S> ops::Sub<DualQuaternion<S>> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<S> ops::Sub<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: &DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<'a, 'b, S> ops::Sub<&'b DualQuaternion<S>> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn sub(self, other: &'b DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(self.real - other.real, self.dual - other.dual)
    }
}

impl<S> ops::Mul<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<S> ops::Mul<S> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<S> ops::Mul<&S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: &S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<'a, 'b, S> ops::Mul<&'b S> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn mul(self, other: &'b S) -> DualQuaternion<S> {
        DualQuaternion::from_parts(self.real * other, self.dual * other)
    }
}

impl<S> ops::Mul<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            self.real * other.real,
            self.real * other.dual + self.dual * other.real,
        )
    }
}

impl<S> ops::Mul<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: &DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            self.real * &other.real,
            self.real * &other.dual + self.dual * &other.real,
        )
    }
}

impl<S> ops::Mul<DualQuaternion<S>> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            &self.real * other.real,
            &self.real * other.dual + &self.dual * other.real,
        )
    }
}

impl<'a, 'b, S> ops::Mul<&'b DualQuaternion<S>> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[rustfmt::skip]
    #[inline]
    fn mul(self, other: &'b DualQuaternion<S>) -> Self::Output {
        DualQuaternion::from_parts(
            &self.real * &other.real,
            &self.real * &other.dual + &self.dual * &other.real,
        )
    }
}

macro_rules! impl_scalar_dual_quaternion_mul_ops {
    ($($Lhs:ty),* $(,)*) => {$(
        impl ops::Mul<DualQuaternion<$Lhs>> for $Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }

        impl ops::Mul<&DualQuaternion<$Lhs>> for $Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: &DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }

        impl ops::Mul<DualQuaternion<$Lhs>> for &$Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }

        impl<'a, 'b> ops::Mul<&'b DualQuaternion<$Lhs>> for &'a $Lhs {
            type Output = DualQuaternion<$Lhs>;

            #[inline]
            fn mul(self, other: &'b DualQuaternion<$Lhs>) -> Self::Output {
                Self::Output::from_parts(self * other.real, self * other.dual)
            }
        }
    )*}
}

impl_scalar_dual_quaternion_mul_ops!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64);

impl<S> ops::Div<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<S> ops::Div<S> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<S> ops::Div<&S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: &S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<'a, 'b, S> ops::Div<&'b S> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn div(self, other: &'b S) -> Self::Output {
        DualQuaternion::from_parts(self.real / other, self.dual / other)
    }
}

impl<S> ops::Rem<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real % other, self.dual % other)
    }
}

impl<S> ops::Rem<S> for &DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: S) -> Self::Output {
        DualQuaternion::from_parts(self.real % other, self.dual % other)
    }
}

impl<S> ops::Rem<&S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: &S) -> Self::Output {
        DualQuaternion::from_parts(self.real % *other, self.dual % *other)
    }
}

impl<'a, 'b, S> ops::Rem<&'b S> for &'a DualQuaternion<S>
where
    S: SimdScalar,
{
    type Output = DualQuaternion<S>;

    #[inline]
    fn rem(self, other: &'b S) -> Self::Output {
        DualQuaternion::from_parts(self.real % *other, self.dual % *other)
    }
}

impl<S> ops::AddAssign<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn add_assign(&mut self, other: DualQuaternion<S>) {
        self.real += other.real;
        self.dual += other.dual;
    }
}

impl<S> ops::AddAssign<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn add_assign(&mut self, other: &DualQuaternion<S>) {
        self.real += &other.real;
        self.dual += &other.dual;
    }
}

impl<S> ops::SubAssign<DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn sub_assign(&mut self, other: DualQuaternion<S>) {
        self.real -= other.real;
        self.dual -= other.dual;
    }
}

impl<S> ops::SubAssign<&DualQuaternion<S>> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn sub_assign(&mut self, other: &DualQuaternion<S>) {
        self.real -= &other.real;
        self.dual -= &other.dual;
    }
}

impl<S> ops::MulAssign<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn mul_assign(&mut self, other: S) {
        self.real *= other;
        self.dual *= other;
    }
}

impl<S> ops::DivAssign<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn div_assign(&mut self, other: S) {
        self.real /= other;
        self.dual /= other;
    }
}

impl<S> ops::RemAssign<S> for DualQuaternion<S>
where
    S: SimdScalar,
{
    #[inline]
    fn rem_assign(&mut self, other: S) {
        self.real %= other;
        self.dual %= other;
    }
}

impl<S> approx_cmp::AbsDiffEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type Tolerance = Vector<<S as approx_cmp::AbsDiffEq>::Tolerance, 8>;

    #[inline]
    fn abs_diff_eq(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> bool {
        approx_cmp::AbsDiffEq::abs_diff_eq(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::AbsDiffAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllTolerance = <S as approx_cmp::AbsDiffAllEq>::AllTolerance;

    #[inline]
    fn abs_diff_all_eq(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> bool {
        approx_cmp::AbsDiffAllEq::abs_diff_all_eq(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::AssertAbsDiffEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type DebugAbsDiff = Vector<<S as approx_cmp::AssertAbsDiffEq>::DebugAbsDiff, 8>;
    type DebugTolerance = Vector<<S as approx_cmp::AssertAbsDiffEq>::DebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff(&self, other: &Self) -> Self::DebugAbsDiff {
        approx_cmp::AssertAbsDiffEq::debug_abs_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_abs_diff_tolerance(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertAbsDiffEq::debug_abs_diff_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::AssertAbsDiffAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllDebugTolerance = Vector<<S as approx_cmp::AssertAbsDiffAllEq>::AllDebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff_all_tolerance(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertAbsDiffAllEq::debug_abs_diff_all_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }
}

impl<S> approx_cmp::RelativeEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type Tolerance = Vector<<S as approx_cmp::RelativeEq>::Tolerance, 8>;

    #[inline]
    fn relative_eq(&self, other: &Self, max_abs_diff: &Self::Tolerance, max_relative: &Self::Tolerance) -> bool {
        approx_cmp::RelativeEq::relative_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_relative)
    }
}

impl<S> approx_cmp::RelativeAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllTolerance = <S as approx_cmp::RelativeAllEq>::AllTolerance;

    #[inline]
    fn relative_all_eq(&self, other: &Self, max_abs_diff: &Self::AllTolerance, max_relative: &Self::AllTolerance) -> bool {
        approx_cmp::RelativeAllEq::relative_all_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_relative)
    }
}

impl<S> approx_cmp::AssertRelativeEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type DebugAbsDiff = Vector<<S as approx_cmp::AssertRelativeEq>::DebugAbsDiff, 8>;
    type DebugTolerance = Vector<<S as approx_cmp::AssertRelativeEq>::DebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff(&self, other: &Self) -> Self::DebugAbsDiff {
        approx_cmp::AssertRelativeEq::debug_abs_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_abs_diff_tolerance(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertRelativeEq::debug_abs_diff_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_relative_tolerance(&self, other: &Self, max_relative: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertRelativeEq::debug_relative_tolerance(self.as_vector(), other.as_vector(), max_relative)
    }
}

impl<S> approx_cmp::AssertRelativeAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllDebugTolerance = Vector<<S as approx_cmp::AssertRelativeAllEq>::AllDebugTolerance, 8>;

    #[inline]
    fn debug_abs_diff_all_tolerance(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertRelativeAllEq::debug_abs_diff_all_tolerance(self.as_vector(), &other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_relative_all_tolerance(&self, other: &Self, max_relative: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertRelativeAllEq::debug_relative_all_tolerance(self.as_vector(), other.as_vector(), max_relative)
    }
}

impl<S> approx_cmp::UlpsEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type Tolerance = Vector<<S as approx_cmp::UlpsEq>::Tolerance, 8>;
    type UlpsTolerance = Vector<<S as approx_cmp::UlpsEq>::UlpsTolerance, 8>;

    #[inline]
    fn ulps_eq(&self, other: &Self, max_abs_diff: &Self::Tolerance, max_ulps: &Self::UlpsTolerance) -> bool {
        approx_cmp::UlpsEq::ulps_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_ulps)
    }
}

impl<S> approx_cmp::UlpsAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllTolerance = <S as approx_cmp::UlpsAllEq>::AllTolerance;
    type AllUlpsTolerance = <S as approx_cmp::UlpsAllEq>::AllUlpsTolerance;

    #[inline]
    fn ulps_all_eq(&self, other: &Self, max_abs_diff: &Self::AllTolerance, max_ulps: &Self::AllUlpsTolerance) -> bool {
        approx_cmp::UlpsAllEq::ulps_all_eq(self.as_vector(), other.as_vector(), max_abs_diff, max_ulps)
    }
}

impl<S> approx_cmp::AssertUlpsEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type DebugAbsDiff = Vector<<S as approx_cmp::AssertUlpsEq>::DebugAbsDiff, 8>;
    type DebugUlpsDiff = Vector<<S as approx_cmp::AssertUlpsEq>::DebugUlpsDiff, 8>;
    type DebugTolerance = Vector<<S as approx_cmp::AssertUlpsEq>::DebugTolerance, 8>;
    type DebugUlpsTolerance = Vector<<S as approx_cmp::AssertUlpsEq>::DebugUlpsTolerance, 8>;

    #[inline]
    fn debug_abs_diff(&self, other: &Self) -> Self::DebugAbsDiff {
        approx_cmp::AssertUlpsEq::debug_abs_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_ulps_diff(&self, other: &Self) -> Self::DebugUlpsDiff {
        approx_cmp::AssertUlpsEq::debug_ulps_diff(self.as_vector(), other.as_vector())
    }

    #[inline]
    fn debug_abs_diff_tolerance(&self, other: &Self, max_abs_diff: &Self::Tolerance) -> Self::DebugTolerance {
        approx_cmp::AssertUlpsEq::debug_abs_diff_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_ulps_tolerance(&self, other: &Self, max_ulps: &Self::UlpsTolerance) -> Self::DebugUlpsTolerance {
        approx_cmp::AssertUlpsEq::debug_ulps_tolerance(self.as_vector(), other.as_vector(), max_ulps)
    }
}

impl<S> approx_cmp::AssertUlpsAllEq for DualQuaternion<S>
where
    S: SimdScalarFloat,
{
    type AllDebugTolerance = Vector<<S as approx_cmp::AssertUlpsAllEq>::AllDebugTolerance, 8>;
    type AllDebugUlpsTolerance = Vector<<S as approx_cmp::AssertUlpsAllEq>::AllDebugUlpsTolerance, 8>;

    #[inline]
    fn debug_abs_diff_all_tolerance(&self, other: &Self, max_abs_diff: &Self::AllTolerance) -> Self::AllDebugTolerance {
        approx_cmp::AssertUlpsAllEq::debug_abs_diff_all_tolerance(self.as_vector(), other.as_vector(), max_abs_diff)
    }

    #[inline]
    fn debug_ulps_all_tolerance(&self, other: &Self, max_ulps: &Self::AllUlpsTolerance) -> Self::AllDebugUlpsTolerance {
        approx_cmp::AssertUlpsAllEq::debug_ulps_all_tolerance(self.as_vector(), other.as_vector(), max_ulps)
    }
}

impl<S> ops::Neg for Unit<DualQuaternion<S>>
where
    S: SimdScalarFloat,
{
    type Output = Unit<DualQuaternion<S>>;

    #[inline]
    fn neg(self) -> Self::Output {
        Unit::from_value_unchecked(-self.into_inner())
    }
}

impl<S> ops::Neg for &Unit<DualQuaternion<S>>
where
    S: SimdScalarFloat,
{
    type Output = Unit<DualQuaternion<S>>;

    #[inline]
    fn neg(self) -> Self::Output {
        Unit::from_value_unchecked(-self.into_inner())
    }
}

const _: () = {
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<[f32; 8]>());
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<(f32, f32, f32, f32, f32, f32, f32, f32)>());
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<[[f32; 4]; 2]>());
    assert!(core::mem::size_of::<DualQuaternion<f32>>() == core::mem::size_of::<Vector<f32, 8>>());

    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<[f32; 8]>());
    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<(f32, f32, f32, f32, f32, f32, f32, f32)>());
    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<[[f32; 4]; 2]>());
    assert!(core::mem::align_of::<DualQuaternion<f32>>() == core::mem::align_of::<Vector<f32, 8>>());
};
