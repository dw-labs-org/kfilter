//! Error-State Kalman Filter (ESKF).
//!
//! The [Kalman](crate::kalman::Kalman) filter and its EKF variant update the state
//! additively (`x += K * y`). That breaks down when the state lives on a manifold,
//! such as an attitude quaternion (4 numbers, 3 degrees of freedom, unit norm) or a
//! unit direction vector, as in 6DOF inertial navigation. The ESKF keeps two states:
//!
//! - the **nominal state** `x` (dimension `NX`), propagated with the full non-linear
//!   model and never perturbed additively, and
//! - the **error state** `δx` (dimension `N`, a minimal parametrisation, so `N` may be
//!   smaller than `NX`), which is small, lives in a vector space and carries the
//!   covariance `P` (`N x N`). The true state is `x_t = x ⊕ δx`.
//!
//! Each cycle:
//! 1. **predict**: `x ← f(x, u)`, `P ← F P Fᵀ + Q`, with `F` the error-state transition.
//! 2. **update**: `y = z ⊖ h(x)`, `S = H P Hᵀ + R`, `K = P Hᵀ S⁻¹`, `δx = K y`,
//!    `P ← (I − K H) P (I − K H)ᵀ + K R Kᵀ` (Joseph form).
//! 3. **injection**: `x ← x ⊕ δx` (e.g. `q ← q ⊗ δq(δθ)` for a local attitude error).
//! 4. **reset**: `P ← G P Gᵀ`, `δx ← 0`, with `G` the reset Jacobian (identity by default).
//!
//! The model is supplied through two traits, [ErrorStateSystem] and
//! [ErrorStateMeasurement], and run by [ErrorStateKalman].
//!
//! # References
//! - E. F. Brekke, *Fundamentals of Sensor Fusion*, ch. 10 "The error-state Kalman
//!   filter": 10.3 true/nominal/error-state kinematics, 10.4 time discretization,
//!   10.5 measurement update, 10.5.1 injection and reset (Theorem 10.5.1 gives `G`).
//! - J. Solà, *Quaternion kinematics for the error-state Kalman filter* (2017),
//!   [arXiv:1711.02508](https://arxiv.org/abs/1711.02508).
//!
//! # Example
//! A 1-state ESKF with additive injection behaves exactly like a linear Kalman filter:
//! ```
//! use kfilter::eskf::{ErrorStateKalman, ErrorStateMeasurement, ErrorStateSystem};
//! use kfilter::KalmanPredictInput;
//! use nalgebra::{Matrix1, SVector, Vector1};
//!
//! struct RandomWalk;
//! impl ErrorStateSystem<f64, 1, 1, 0> for RandomWalk {
//!     fn propagate(&self, x: &Vector1<f64>, _u: &SVector<f64, 0>) -> Vector1<f64> {
//!         *x
//!     }
//!     fn error_transition(&self, _x: &Vector1<f64>, _u: &SVector<f64, 0>) -> Matrix1<f64> {
//!         Matrix1::identity()
//!     }
//!     fn process_covariance(&self, _x: &Vector1<f64>, _u: &SVector<f64, 0>) -> Matrix1<f64> {
//!         Matrix1::new(0.01)
//!     }
//!     fn inject(&self, x: &Vector1<f64>, dx: &Vector1<f64>) -> Vector1<f64> {
//!         x + dx
//!     }
//! }
//!
//! struct Direct {
//!     z: Vector1<f64>,
//!     r: Matrix1<f64>,
//! }
//! impl ErrorStateMeasurement<f64, 1, 1, 1> for Direct {
//!     fn measurement(&self) -> &Vector1<f64> {
//!         &self.z
//!     }
//!     fn covariance(&self) -> &Matrix1<f64> {
//!         &self.r
//!     }
//!     fn predict(&self, x: &Vector1<f64>) -> Vector1<f64> {
//!         *x
//!     }
//!     fn observation(&self, _x: &Vector1<f64>) -> Matrix1<f64> {
//!         Matrix1::identity()
//!     }
//! }
//!
//! let mut eskf = ErrorStateKalman::new(RandomWalk, Vector1::new(0.0), Matrix1::new(1.0));
//! let m = Direct { z: Vector1::new(2.0), r: Matrix1::new(1.0) };
//! for _ in 0..50 {
//!     eskf.predict(SVector::zeros()).unwrap();
//!     eskf.update(&m).unwrap();
//! }
//! assert!((eskf.state().x - 2.0).abs() < 0.1);
//! ```
//!
//! See `examples/eskf_attitude.rs` for a quaternion attitude + gyro bias filter
//! (`NX = 7`, `N = 6`).

use nalgebra::{RealField, SMatrix, SVector};

use crate::kalman::{KalmanPredictInput, KfError};

/// Process model of an [ErrorStateKalman] filter.
///
/// `NX` is the nominal state dimension, `N` the error state dimension and `U` the
/// input dimension. Unlike [StepFunction](crate::system::StepFunction), this is a
/// trait, so the implementor can hold parameters (time step, noise densities, ...).
///
/// [error_transition](Self::error_transition) and
/// [process_covariance](Self::process_covariance) are evaluated at the nominal state
/// **before** propagation, the same point as [propagate](Self::propagate).
pub trait ErrorStateSystem<T, const NX: usize, const N: usize, const U: usize> {
    /// Propagate the nominal state one step: `x ← f(x, u)`.
    fn propagate(&self, x: &SVector<T, NX>, u: &SVector<T, U>) -> SVector<T, NX>;

    /// Discrete error-state transition matrix `F` (`N x N`), so that `δx' ≈ F δx`.
    fn error_transition(&self, x: &SVector<T, NX>, u: &SVector<T, U>) -> SMatrix<T, N, N>;

    /// Discrete process noise covariance `Q` (`N x N`) of the error state.
    fn process_covariance(&self, x: &SVector<T, NX>, u: &SVector<T, U>) -> SMatrix<T, N, N>;

    /// Injection of an error state into the nominal state: `x ← x ⊕ δx`.
    /// For a vector-space state this is `x + δx`; for an attitude quaternion with a
    /// local error angle it is `q ⊗ δq(δθ)`, normalised.
    fn inject(&self, x: &SVector<T, NX>, dx: &SVector<T, N>) -> SVector<T, NX>;

    /// Reset Jacobian `G` (`N x N`), applied as `P ← G P Gᵀ` after injection.
    /// Evaluated at the pre-injection nominal state and the injected `δx`.
    ///
    /// Defaults to the identity, which is exact for vector-space states and the common
    /// approximation otherwise. For a local attitude error it is `I − S(δθ/2)` on the
    /// attitude block (Brekke, Theorem 10.5.1).
    fn reset_jacobian(&self, _x: &SVector<T, NX>, _dx: &SVector<T, N>) -> SMatrix<T, N, N>
    where
        T: RealField,
    {
        SMatrix::identity()
    }
}

/// Measurement model of an [ErrorStateKalman] filter, `z = h(x ⊕ δx) + w`.
///
/// `NX` is the nominal state dimension, `N` the error state dimension and `M` the
/// measurement dimension.
pub trait ErrorStateMeasurement<T, const NX: usize, const N: usize, const M: usize> {
    /// The measurement vector `z`.
    fn measurement(&self) -> &SVector<T, M>;

    /// The measurement noise covariance `R` (`M x M`).
    fn covariance(&self) -> &SMatrix<T, M, M>;

    /// Predicted measurement `h(x)` from the nominal state.
    fn predict(&self, x: &SVector<T, NX>) -> SVector<T, M>;

    /// Jacobian `H = ∂h(x ⊕ δx)/∂δx` at `δx = 0` (`M x N`): with respect to the
    /// **error** state, evaluated at the nominal state.
    fn observation(&self, x: &SVector<T, NX>) -> SMatrix<T, M, N>;

    /// Innovation `y = z ⊖ h(x)`. Defaults to `z − h(x)`; override it to wrap angles
    /// or to compare quantities that live on a manifold.
    fn innovation(&self, z_predicted: &SVector<T, M>) -> SVector<T, M>
    where
        T: RealField + Copy,
    {
        self.measurement() - z_predicted
    }
}

/// Error-State Kalman Filter. Holds the nominal state `x` (`NX`), the error-state
/// covariance `P` (`N x N`) and the [ErrorStateSystem] `S`.
///
/// Predict with [predict](KalmanPredictInput::predict) (pass `SVector::zeros()` when
/// `U = 0`) and update with [update](Self::update) using any [ErrorStateMeasurement].
/// Injection and reset happen inside every update, so the error state is zero between
/// calls and is not stored.
///
/// The covariance update uses the Joseph form,
/// `P = (I − K H) P (I − K H)ᵀ + K R Kᵀ`, which keeps `P` symmetric positive
/// semi-definite even when `K` is not exactly optimal (round-off, `f32`).
#[allow(non_snake_case)]
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct ErrorStateKalman<T: RealField, const NX: usize, const N: usize, const U: usize, S> {
    /// Nominal state
    x: SVector<T, NX>,
    /// Error-state covariance
    P: SMatrix<T, N, N>,
    /// The process model. Public so its parameters can be changed on the fly.
    pub system: S,
}

impl<T, const NX: usize, const N: usize, const U: usize, S> ErrorStateKalman<T, NX, N, U, S>
where
    T: RealField + Copy,
    S: ErrorStateSystem<T, NX, N, U>,
{
    /// Create a new ESKF from a system, the initial nominal state and the initial
    /// error-state covariance.
    #[allow(non_snake_case)]
    pub fn new(system: S, x_initial: SVector<T, NX>, P_initial: SMatrix<T, N, N>) -> Self {
        Self {
            x: x_initial,
            P: P_initial,
            system,
        }
    }

    /// Get a reference to the nominal state
    pub fn state(&self) -> &SVector<T, NX> {
        &self.x
    }

    /// Get a mutable reference to the nominal state
    pub fn state_mut(&mut self) -> &mut SVector<T, NX> {
        &mut self.x
    }

    /// Get a reference to the error-state covariance
    pub fn covariance(&self) -> &SMatrix<T, N, N> {
        &self.P
    }

    /// Get a mutable reference to the error-state covariance
    pub fn covariance_mut(&mut self) -> &mut SMatrix<T, N, N> {
        &mut self.P
    }

    /// Update with a measurement: estimate the error state `δx = K y`, update `P`
    /// with the Joseph form, inject `δx` into the nominal state and reset.
    ///
    /// Returns [KfError::InnovationCovarianceNotInvertible] if `S = H P Hᵀ + R` is
    /// singular; the state and covariance are then left unchanged.
    #[allow(non_snake_case)]
    pub fn update<const M: usize, ME>(
        &mut self,
        measurement: &ME,
    ) -> Result<&SVector<T, NX>, KfError>
    where
        ME: ErrorStateMeasurement<T, NX, N, M>,
    {
        // innovation
        let z_p = measurement.predict(&self.x);
        let y = measurement.innovation(&z_p);
        // innovation covariance
        let H = measurement.observation(&self.x);
        let H_t = H.transpose();
        let R = measurement.covariance();
        let S = H * self.P * H_t + R;
        let Some(S_inverse) = S.try_inverse() else {
            return Err(KfError::InnovationCovarianceNotInvertible);
        };
        // optimal gain and error-state estimate
        let K = self.P * H_t * S_inverse;
        let dx = K * y;
        // Joseph form covariance update
        let I_KH = SMatrix::<T, N, N>::identity() - K * H;
        self.P = I_KH * self.P * I_KH.transpose() + K * R * K.transpose();
        // reset Jacobian, evaluated before injection
        let G = self.system.reset_jacobian(&self.x, &dx);
        // injection: x ← x ⊕ δx
        self.x = self.system.inject(&self.x, &dx);
        // reset: δx ← 0, P ← G P Gᵀ
        self.P = G * self.P * G.transpose();
        // Ensure covariance is symmetric (deals with numerical errors)
        self.P = self.P.symmetric_part();
        Ok(&self.x)
    }
}

/// Predict: propagate the nominal state and the error-state covariance,
/// `P ← F P Fᵀ + Q`.
impl<T, const NX: usize, const N: usize, const U: usize, S> KalmanPredictInput<T, NX, U>
    for ErrorStateKalman<T, NX, N, U, S>
where
    T: RealField + Copy,
    S: ErrorStateSystem<T, NX, N, U>,
{
    type Error = KfError;

    #[allow(non_snake_case)]
    fn predict(&mut self, u: SVector<T, U>) -> Result<&SVector<T, NX>, Self::Error> {
        // transition and noise at the pre-propagation nominal state
        let F = self.system.error_transition(&self.x, &u);
        let Q = self.system.process_covariance(&self.x, &u);
        self.x = self.system.propagate(&self.x, &u);
        self.P = F * self.P * F.transpose() + Q;
        Ok(&self.x)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{
        kalman::{KalmanFilter, KalmanUpdate},
        measurement::LinearMeasurement,
        KalmanLinear,
    };
    use nalgebra::{Matrix2, Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3};

    // ---------------- linear equivalence ----------------

    /// Linear system with additive injection and G = I: the ESKF must equal the KF.
    #[allow(non_snake_case)]
    struct Linear {
        F: Matrix2<f64>,
        B: SMatrix<f64, 2, 1>,
        Q: Matrix2<f64>,
    }

    impl ErrorStateSystem<f64, 2, 2, 1> for Linear {
        fn propagate(&self, x: &Vector2<f64>, u: &SVector<f64, 1>) -> Vector2<f64> {
            self.F * x + self.B * u
        }
        fn error_transition(&self, _: &Vector2<f64>, _: &SVector<f64, 1>) -> Matrix2<f64> {
            self.F
        }
        fn process_covariance(&self, _: &Vector2<f64>, _: &SVector<f64, 1>) -> Matrix2<f64> {
            self.Q
        }
        fn inject(&self, x: &Vector2<f64>, dx: &Vector2<f64>) -> Vector2<f64> {
            x + dx
        }
    }

    #[allow(non_snake_case)]
    struct LinearMeas {
        z: SVector<f64, 1>,
        H: SMatrix<f64, 1, 2>,
        R: SMatrix<f64, 1, 1>,
    }

    impl ErrorStateMeasurement<f64, 2, 2, 1> for LinearMeas {
        fn measurement(&self) -> &SVector<f64, 1> {
            &self.z
        }
        fn covariance(&self) -> &SMatrix<f64, 1, 1> {
            &self.R
        }
        fn predict(&self, x: &Vector2<f64>) -> SVector<f64, 1> {
            self.H * x
        }
        fn observation(&self, _: &Vector2<f64>) -> SMatrix<f64, 1, 2> {
            self.H
        }
    }

    #[test]
    #[allow(non_snake_case)]
    fn linear_matches_kalman() {
        let dt = 0.1;
        let F = Matrix2::new(1.0, dt, 0.0, 1.0);
        let B = SMatrix::<f64, 2, 1>::new(0.5 * dt * dt, dt);
        let Q = Matrix2::new(0.01, 0.002, 0.002, 0.05);
        let H = SMatrix::<f64, 1, 2>::new(1.0, 0.0);
        let R = SMatrix::<f64, 1, 1>::new(0.3);
        let x0 = Vector2::new(1.0, -0.5);
        let P0 = Matrix2::new(2.0, 0.1, 0.1, 1.0);

        let mut kf = KalmanLinear::new_with_input(F, Q, B, x0, P0);
        let mut eskf = ErrorStateKalman::new(Linear { F, B, Q }, x0, P0);
        let mut m = LinearMeasurement::new(H, R, SVector::zeros());
        let mut em = LinearMeas {
            z: SVector::zeros(),
            H,
            R,
        };

        for k in 0..200 {
            let t = k as f64 * dt;
            let u = SVector::<f64, 1>::new((0.3 * t).sin());
            KalmanPredictInput::predict(&mut kf, u).unwrap();
            eskf.predict(u).unwrap();
            let z = SVector::<f64, 1>::new(t * t * 0.1 + (1.7 * t).cos());
            m.z = z;
            em.z = z;
            kf.update(&m).unwrap();
            eskf.update(&em).unwrap();

            let dx = (kf.state() - eskf.state()).abs().max();
            let dp = (kf.covariance() - eskf.covariance()).abs().max();
            assert!(dx < 1e-9, "step {k}: state differs by {dx}");
            assert!(dp < 1e-9, "step {k}: covariance differs by {dp}");
        }
    }

    #[test]
    fn singular_innovation_is_error() {
        let sys = Linear {
            F: Matrix2::identity(),
            B: SMatrix::zeros(),
            Q: Matrix2::zeros(),
        };
        let mut eskf = ErrorStateKalman::new(sys, Vector2::zeros(), Matrix2::zeros());
        let m = LinearMeas {
            z: SVector::zeros(),
            H: SMatrix::<f64, 1, 2>::new(1.0, 0.0),
            R: SMatrix::zeros(),
        };
        assert_eq!(
            eskf.update(&m),
            Err(KfError::InnovationCovarianceNotInvertible)
        );
    }

    // ---------------- attitude + gyro bias (Brekke ch. 10) ----------------
    // Nominal x = [qw, qx, qy, qz, bx, by, bz] (NX = 7), error δx = [δθ, δω_b] (N = 6),
    // local error q_t = q ⊗ δq(δθ). Input: measured angular rate ω_m.

    fn quat(x: &SVector<f64, 7>) -> UnitQuaternion<f64> {
        UnitQuaternion::from_quaternion(Quaternion::new(x[0], x[1], x[2], x[3]))
    }

    fn pack(q: &UnitQuaternion<f64>, b: &Vector3<f64>) -> SVector<f64, 7> {
        let q = q.quaternion();
        SVector::<f64, 7>::from_column_slice(&[q.w, q.i, q.j, q.k, b.x, b.y, b.z])
    }

    struct Attitude {
        dt: f64,
        gyro_noise: f64,
        bias_walk: f64,
    }

    impl ErrorStateSystem<f64, 7, 6, 3> for Attitude {
        fn propagate(&self, x: &SVector<f64, 7>, u: &Vector3<f64>) -> SVector<f64, 7> {
            let b = x.fixed_rows::<3>(4).into_owned();
            let q = quat(x) * UnitQuaternion::from_scaled_axis((u - b) * self.dt);
            pack(&q, &b)
        }
        fn error_transition(&self, x: &SVector<f64, 7>, u: &Vector3<f64>) -> SMatrix<f64, 6, 6> {
            // δθ' = exp(−S(ω)dt) δθ − dt δω_b,  δω_b' = δω_b
            let b = x.fixed_rows::<3>(4).into_owned();
            let r = UnitQuaternion::from_scaled_axis((u - b) * self.dt).to_rotation_matrix();
            let mut f = SMatrix::<f64, 6, 6>::identity();
            f.fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&r.matrix().transpose());
            f.fixed_view_mut::<3, 3>(0, 3)
                .copy_from(&(-Matrix3::identity() * self.dt));
            f
        }
        fn process_covariance(&self, _: &SVector<f64, 7>, _: &Vector3<f64>) -> SMatrix<f64, 6, 6> {
            let mut q = SMatrix::<f64, 6, 6>::zeros();
            q.fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&(Matrix3::identity() * (self.gyro_noise * self.dt).powi(2)));
            q.fixed_view_mut::<3, 3>(3, 3)
                .copy_from(&(Matrix3::identity() * self.bias_walk.powi(2) * self.dt));
            q
        }
        fn inject(&self, x: &SVector<f64, 7>, dx: &SVector<f64, 6>) -> SVector<f64, 7> {
            let dtheta = dx.fixed_rows::<3>(0).into_owned();
            let q = quat(x) * UnitQuaternion::from_scaled_axis(dtheta);
            let b = x.fixed_rows::<3>(4) + dx.fixed_rows::<3>(3);
            pack(&q, &b)
        }
        fn reset_jacobian(&self, _: &SVector<f64, 7>, dx: &SVector<f64, 6>) -> SMatrix<f64, 6, 6> {
            let mut g = SMatrix::<f64, 6, 6>::identity();
            let half = dx.fixed_rows::<3>(0) * 0.5;
            g.fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&(Matrix3::identity() - half.cross_matrix()));
            g
        }
    }

    /// Two known world-frame directions observed in the body frame, `h = R(q)ᵀ v`.
    struct Vectors {
        refs: [Vector3<f64>; 2],
        z: SVector<f64, 6>,
        r: SMatrix<f64, 6, 6>,
    }

    impl ErrorStateMeasurement<f64, 7, 6, 6> for Vectors {
        fn measurement(&self) -> &SVector<f64, 6> {
            &self.z
        }
        fn covariance(&self) -> &SMatrix<f64, 6, 6> {
            &self.r
        }
        fn predict(&self, x: &SVector<f64, 7>) -> SVector<f64, 6> {
            let q = quat(x);
            let mut z = SVector::<f64, 6>::zeros();
            for (i, v) in self.refs.iter().enumerate() {
                z.fixed_rows_mut::<3>(3 * i)
                    .copy_from(&q.inverse_transform_vector(v));
            }
            z
        }
        fn observation(&self, x: &SVector<f64, 7>) -> SMatrix<f64, 6, 6> {
            // h(q ⊗ δq) = (R(I + S(δθ)))ᵀ v ≈ Rᵀv + S(Rᵀv) δθ
            let q = quat(x);
            let mut h = SMatrix::<f64, 6, 6>::zeros();
            for (i, v) in self.refs.iter().enumerate() {
                h.fixed_view_mut::<3, 3>(3 * i, 0)
                    .copy_from(&q.inverse_transform_vector(v).cross_matrix());
            }
            h
        }
    }

    #[test]
    fn attitude_and_bias_converge() {
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let dt = 0.01;
        let (gyro_sd, meas_sd) = (0.01, 0.02);
        let gyro_noise = Normal::new(0.0, gyro_sd).unwrap();
        let meas_noise = Normal::new(0.0, meas_sd).unwrap();

        let true_bias = Vector3::new(0.02, -0.03, 0.01);
        let mut q_true = UnitQuaternion::from_euler_angles(0.3, -0.2, 1.0);

        let sys = Attitude {
            dt,
            gyro_noise: gyro_sd,
            bias_walk: 1e-4,
        };
        let mut p0 = SMatrix::<f64, 6, 6>::zeros();
        p0.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(0.5);
        p0.fixed_view_mut::<3, 3>(3, 3)
            .fill_diagonal(0.05f64.powi(2));
        let x0 = pack(&UnitQuaternion::identity(), &Vector3::zeros());
        let mut eskf = ErrorStateKalman::new(sys, x0, p0);
        let mut meas = Vectors {
            refs: [Vector3::z(), Vector3::x()],
            z: SVector::zeros(),
            r: SMatrix::identity() * meas_sd * meas_sd,
        };

        for k in 0..6000 {
            let t = k as f64 * dt;
            let w_true = Vector3::new((0.5 * t).sin(), 0.3 * (0.7 * t).cos(), 0.2);
            q_true *= UnitQuaternion::from_scaled_axis(w_true * dt);
            let w_meas = w_true + true_bias + Vector3::from_fn(|_, _| gyro_noise.sample(&mut rng));
            eskf.predict(w_meas).unwrap();
            if k % 10 == 0 {
                for (i, v) in meas.refs.iter().enumerate() {
                    let z = q_true.inverse_transform_vector(v)
                        + Vector3::from_fn(|_, _| meas_noise.sample(&mut rng));
                    meas.z.fixed_rows_mut::<3>(3 * i).copy_from(&z);
                }
                eskf.update(&meas).unwrap();
            }
            let qn = eskf.state().fixed_rows::<4>(0).norm();
            assert!((qn - 1.0).abs() < 1e-9, "quaternion norm {qn}");
        }

        let x = eskf.state();
        let att_err = quat(x).angle_to(&q_true);
        let bias_err = (x.fixed_rows::<3>(4) - true_bias).norm();
        assert!(att_err < 0.01, "attitude error {att_err} rad");
        assert!(bias_err < 0.003, "bias error {bias_err} rad/s");
    }
}
