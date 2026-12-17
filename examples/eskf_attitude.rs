//! Error-state Kalman filter for attitude and gyro bias.
//!
//! Follows E. F. Brekke, *Fundamentals of Sensor Fusion*, ch. 10 (attitude part only):
//! - nominal state x = [q (4), ω_b (3)], NX = 7; q is body-to-world,
//! - error state δx = [δθ (3), δω_b (3)], N = 6, with q_t = q ⊗ δq(δθ),
//! - input: measured angular rate ω_m, nominal kinematics q ← q ⊗ Exp((ω_m − ω_b) dt),
//! - error kinematics δθ̇ = −S(ω_m − ω_b) δθ − δω_b − ω_n (Theorem 10.3.1),
//! - measurement: gravity "down" and magnetic north decomposed in the body frame,
//!   h(q) = R(q)ᵀ v (as in Example 10.2), at 10 Hz,
//! - injection q ← q ⊗ δq(δθ), reset G = I − S(δθ/2) (Theorem 10.5.1).
//!
//! The filter starts with the wrong attitude and zero bias; it prints the attitude
//! error, the bias error and the quaternion norm as they converge.

use kfilter::{ErrorStateKalman, ErrorStateMeasurement, ErrorStateSystem, KalmanPredictInput};
use nalgebra::{Matrix3, Quaternion, SMatrix, SVector, UnitQuaternion, Vector3};
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

type State = SVector<f64, 7>;
type ErrorState = SVector<f64, 6>;

fn attitude(x: &State) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(x[0], x[1], x[2], x[3]))
}

fn bias(x: &State) -> Vector3<f64> {
    x.fixed_rows::<3>(4).into_owned()
}

fn state(q: &UnitQuaternion<f64>, b: &Vector3<f64>) -> State {
    let q = q.quaternion();
    State::from_column_slice(&[q.w, q.i, q.j, q.k, b.x, b.y, b.z])
}

/// Attitude + gyro bias process model
struct AttitudeSystem {
    /// time step [s]
    dt: f64,
    /// gyro white noise standard deviation [rad/s]
    gyro_sd: f64,
    /// gyro bias random walk density [rad/s/√s]
    bias_walk: f64,
}

impl ErrorStateSystem<f64, 7, 6, 3> for AttitudeSystem {
    fn propagate(&self, x: &State, w_m: &Vector3<f64>) -> State {
        let b = bias(x);
        let q = attitude(x) * UnitQuaternion::from_scaled_axis((w_m - b) * self.dt);
        state(&q, &b)
    }

    fn error_transition(&self, x: &State, w_m: &Vector3<f64>) -> SMatrix<f64, 6, 6> {
        // δθ' = exp(−S(ω) dt) δθ − dt δω_b,  δω_b' = δω_b
        let rot = UnitQuaternion::from_scaled_axis((w_m - bias(x)) * self.dt);
        let mut f = SMatrix::<f64, 6, 6>::identity();
        f.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&rot.to_rotation_matrix().matrix().transpose());
        f.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-Matrix3::identity() * self.dt));
        f
    }

    fn process_covariance(&self, _x: &State, _w_m: &Vector3<f64>) -> SMatrix<f64, 6, 6> {
        let mut q = SMatrix::<f64, 6, 6>::zeros();
        q.fixed_view_mut::<3, 3>(0, 0)
            .fill_diagonal((self.gyro_sd * self.dt).powi(2));
        q.fixed_view_mut::<3, 3>(3, 3)
            .fill_diagonal(self.bias_walk.powi(2) * self.dt);
        q
    }

    fn inject(&self, x: &State, dx: &ErrorState) -> State {
        let dtheta = dx.fixed_rows::<3>(0).into_owned();
        let q = attitude(x) * UnitQuaternion::from_scaled_axis(dtheta);
        state(&q, &(bias(x) + dx.fixed_rows::<3>(3)))
    }

    fn reset_jacobian(&self, _x: &State, dx: &ErrorState) -> SMatrix<f64, 6, 6> {
        let mut g = SMatrix::<f64, 6, 6>::identity();
        let half = dx.fixed_rows::<3>(0) * 0.5;
        g.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(Matrix3::identity() - half.cross_matrix()));
        g
    }
}

/// Known world-frame directions measured in the body frame
struct VectorMeasurement {
    /// world-frame reference directions (gravity, magnetic north)
    refs: [Vector3<f64>; 2],
    z: SVector<f64, 6>,
    r: SMatrix<f64, 6, 6>,
}

impl ErrorStateMeasurement<f64, 7, 6, 6> for VectorMeasurement {
    fn measurement(&self) -> &SVector<f64, 6> {
        &self.z
    }

    fn covariance(&self) -> &SMatrix<f64, 6, 6> {
        &self.r
    }

    fn predict(&self, x: &State) -> SVector<f64, 6> {
        let q = attitude(x);
        let mut z = SVector::<f64, 6>::zeros();
        for (i, v) in self.refs.iter().enumerate() {
            z.fixed_rows_mut::<3>(3 * i)
                .copy_from(&q.inverse_transform_vector(v));
        }
        z
    }

    fn observation(&self, x: &State) -> SMatrix<f64, 6, 6> {
        // h(q ⊗ δq) = (R (I + S(δθ)))ᵀ v ≈ Rᵀ v + S(Rᵀ v) δθ; no bias dependence
        let q = attitude(x);
        let mut h = SMatrix::<f64, 6, 6>::zeros();
        for (i, v) in self.refs.iter().enumerate() {
            h.fixed_view_mut::<3, 3>(3 * i, 0)
                .copy_from(&q.inverse_transform_vector(v).cross_matrix());
        }
        h
    }
}

fn main() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let dt = 0.01; // 100 Hz gyro
    let gyro_sd = 0.01;
    let meas_sd = 0.02;
    let gyro_noise = Normal::new(0.0, gyro_sd).unwrap();
    let meas_noise = Normal::new(0.0, meas_sd).unwrap();

    // Truth
    let true_bias = Vector3::new(0.02, -0.03, 0.01);
    let mut q_true = UnitQuaternion::from_euler_angles(0.3, -0.2, 1.0);

    // Filter: starts level, facing north, with zero bias
    let system = AttitudeSystem {
        dt,
        gyro_sd,
        bias_walk: 1e-4,
    };
    let mut p0 = SMatrix::<f64, 6, 6>::zeros();
    p0.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(0.5);
    p0.fixed_view_mut::<3, 3>(3, 3)
        .fill_diagonal(0.05f64.powi(2));
    let mut eskf = ErrorStateKalman::new(
        system,
        state(&UnitQuaternion::identity(), &Vector3::zeros()),
        p0,
    );
    let mut meas = VectorMeasurement {
        refs: [Vector3::z(), Vector3::x()],
        z: SVector::zeros(),
        r: SMatrix::identity() * meas_sd * meas_sd,
    };

    println!("   t [s]   attitude err [deg]   bias err [deg/s]   |q| - 1");
    for k in 0..6000 {
        let t = k as f64 * dt;
        // true motion and measured gyro rate
        let w_true = Vector3::new((0.5 * t).sin(), 0.3 * (0.7 * t).cos(), 0.2);
        q_true *= UnitQuaternion::from_scaled_axis(w_true * dt);
        let w_meas = w_true + true_bias + Vector3::from_fn(|_, _| gyro_noise.sample(&mut rng));

        eskf.predict(w_meas).unwrap();

        // 10 Hz vector measurements
        if k % 10 == 0 {
            for (i, v) in meas.refs.iter().enumerate() {
                let z = q_true.inverse_transform_vector(v)
                    + Vector3::from_fn(|_, _| meas_noise.sample(&mut rng));
                meas.z.fixed_rows_mut::<3>(3 * i).copy_from(&z);
            }
            eskf.update(&meas).unwrap();
        }

        if k % 500 == 0 || k == 5999 {
            let x = eskf.state();
            println!(
                "{:8.2}   {:18.4}   {:16.4}   {:+.1e}",
                t,
                attitude(x).angle_to(&q_true).to_degrees(),
                (bias(x) - true_bias).norm().to_degrees(),
                x.fixed_rows::<4>(0).norm() - 1.0,
            );
        }
    }
}
