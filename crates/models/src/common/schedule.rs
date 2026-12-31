use std::str::FromStr;

use anima_core::NoiseSchedule;
use anyhow::{Result, bail};

/// Supported noise schedules for flow-matching sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulerKind {
    #[default]
    Simple,
    Beta,
    Karras,
    LinearQuadratic,
}

impl FromStr for SchedulerKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "simple" | "linear" => Ok(Self::Simple),
            "beta" => Ok(Self::Beta),
            "karras" => Ok(Self::Karras),
            "linear_quadratic" | "linearquadratic" => Ok(Self::LinearQuadratic),
            other => {
                bail!(
                    "unknown scheduler `{other}` (expected simple, beta, karras, or linear_quadratic)"
                )
            }
        }
    }
}

/// Flow-matching schedule with time shift matching ComfyUI `Anima.sampling_settings`
/// (`multiplier = 1.0`, `shift = 3.0`).
#[derive(Debug, Clone, Copy)]
pub struct FlowMatchingSchedule {
    pub multiplier: f32,
    pub shift: f32,
}

impl Default for FlowMatchingSchedule {
    fn default() -> Self {
        Self {
            multiplier: 1.0,
            shift: 3.0,
        }
    }
}

impl FlowMatchingSchedule {
    pub fn new(multiplier: f32, shift: f32) -> Self {
        Self { multiplier, shift }
    }

    /// Generate `steps + 1` sigma values from `1.0` down to `0.0` using the selected scheduler
    /// and applying the flow-matching time shift.
    pub fn timesteps_with_scheduler(&self, steps: usize, scheduler: SchedulerKind) -> Vec<f32> {
        if steps == 0 {
            return Vec::new();
        }
        match scheduler {
            SchedulerKind::Simple => (0..=steps)
                .map(|i| {
                    let raw = 1.0 - (i as f32 / steps as f32);
                    self.sigma(raw * self.multiplier)
                })
                .collect(),
            SchedulerKind::Beta => self.beta_timesteps(steps, 0.6, 0.6),
            SchedulerKind::Karras => self.karras_timesteps(steps, 1.0, 0.0292, 7.0),
            SchedulerKind::LinearQuadratic => self.linear_quadratic_timesteps(steps),
        }
    }

    fn beta_timesteps(&self, steps: usize, alpha: f64, beta: f64) -> Vec<f32> {
        (0..=steps)
            .map(|i| {
                if i == 0 {
                    return self.sigma(self.multiplier);
                }
                if i == steps {
                    return 0.0;
                }
                let u = 1.0 - (i as f64 / steps as f64);
                let q = beta_ppf(u, alpha, beta) as f32;
                self.sigma(q * self.multiplier)
            })
            .collect()
    }

    fn karras_timesteps(&self, steps: usize, sigma_max: f64, sigma_min: f64, rho: f64) -> Vec<f32> {
        if steps == 1 {
            return vec![self.sigma(sigma_max as f32 * self.multiplier), 0.0];
        }
        let inv_rho = 1.0 / rho;
        let min_inv = sigma_min.powf(inv_rho);
        let max_inv = sigma_max.powf(inv_rho);
        let mut out = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let ramp = i as f64 / (steps - 1) as f64;
            let raw = (max_inv + ramp * (min_inv - max_inv)).powf(rho) as f32;
            out.push(self.sigma(raw * self.multiplier));
        }
        out.push(0.0);
        out
    }

    fn linear_quadratic_timesteps(&self, steps: usize) -> Vec<f32> {
        if steps == 1 {
            return vec![self.sigma(self.multiplier), 0.0];
        }
        let threshold_noise = 0.025f64;
        let linear_steps = steps / 2;
        let mut raw = Vec::with_capacity(steps + 1);
        for i in 0..linear_steps {
            let t = i as f64 * threshold_noise / linear_steps.max(1) as f64;
            raw.push((1.0 - t) as f32);
        }
        let quad_steps = steps - linear_steps;
        let lin_end = linear_steps as f64 * threshold_noise / linear_steps.max(1) as f64;
        for i in 0..quad_steps {
            let u = i as f64 / quad_steps.max(1) as f64;
            let t = lin_end + (1.0 - lin_end) * u * u;
            raw.push((1.0 - t) as f32);
        }
        raw.push(0.0);
        raw.into_iter()
            .map(|r| self.sigma(r * self.multiplier))
            .collect()
    }
}

impl NoiseSchedule for FlowMatchingSchedule {
    fn sigma(&self, timestep: f32) -> f32 {
        let t = (timestep / self.multiplier).clamp(0.0, 1.0);
        if t == 0.0 {
            return 0.0;
        }
        (self.shift * t) / (1.0 + (self.shift - 1.0) * t)
    }

    fn timesteps(&self, steps: usize) -> Vec<f32> {
        self.timesteps_with_scheduler(steps, SchedulerKind::Simple)
    }
}

/// Lanczos approximation for `ln(Gamma(x))`, accurate to ~15 digits for `x > 0`.
fn ln_gamma(x: f64) -> f64 {
    const COEFFS: [f64; 8] = [
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - ln_gamma(1.0 - x);
    }
    let xm1 = x - 1.0;
    let mut acc = 0.999_999_999_999_809_9;
    for (i, &c) in COEFFS.iter().enumerate() {
        acc += c / (xm1 + (i as f64) + 1.0);
    }
    let t = xm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (xm1 + 0.5) * t.ln() - t + acc.ln()
}

/// Regularized incomplete beta continued fraction (Numerical Recipes `betacf`).
fn beta_cf(x: f64, a: f64, b: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 1e-12;
    const FPMIN: f64 = 1e-30;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`.
fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_cf(x, a, b) / a
    } else {
        1.0 - bt * beta_cf(1.0 - x, b, a) / b
    }
}

/// Inverse regularized incomplete beta `I^{-1}_u(a, b)` via monotone bisection.
fn beta_ppf(u: f64, a: f64, b: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if reg_incomplete_beta(mid, a, b) < u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_schedulers_monotone_and_bounded() {
        let sched = FlowMatchingSchedule::new(1.0, 3.0);
        for kind in [
            SchedulerKind::Simple,
            SchedulerKind::Beta,
            SchedulerKind::Karras,
            SchedulerKind::LinearQuadratic,
        ] {
            let ts = sched.timesteps_with_scheduler(20, kind);
            assert_eq!(ts.len(), 21);
            assert!((ts[0] - 1.0).abs() < 1e-5, "{kind:?}: start={}", ts[0]);
            assert!((ts[20] - 0.0).abs() < 1e-6, "{kind:?}: end={}", ts[20]);
            for w in ts.windows(2) {
                assert!(
                    w[0] >= w[1] && w[1] >= 0.0 && w[0] <= 1.0 + 1e-6,
                    "{kind:?}: non-monotone or out of range: {} -> {}",
                    w[0],
                    w[1]
                );
            }
        }
    }

    #[test]
    fn beta_ppf_matches_symmetric_midpoint() {
        let mid = beta_ppf(0.5, 0.6, 0.6);
        assert!((mid - 0.5).abs() < 1e-6, "got {mid}");
        assert!(beta_ppf(0.25, 0.6, 0.6) < 0.25);
        assert!(beta_ppf(0.75, 0.6, 0.6) > 0.75);
    }
}
