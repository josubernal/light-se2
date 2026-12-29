//! Operations on slices, compiled for several CPU generations and chosen at run time.
//!
//! The loops are plain Rust that the compiler vectorises. No fused multiply-add is used, so results
//! are bit-for-bit the same on every CPU generation, and the same as for single items.

use crate::angle::{Exact, FAST_LIMIT, Fast, Trig, wrap_once};
use crate::ops::{Exp, LogRelative, Op, Point, Row, apply, rotate_translate};

/// Work that is compiled once per CPU generation. `run` must be `#[inline(always)]`.
trait Kernel {
    fn run(self);
}

#[cfg(target_arch = "x86_64")]
#[expect(unsafe_code)]
fn dispatch(kernel: impl Kernel) {
    #[target_feature(enable = "avx2")]
    fn avx2(kernel: impl Kernel) {
        kernel.run();
    }
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    fn avx512(kernel: impl Kernel) {
        kernel.run();
    }
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: the CPU has the features that this function was compiled for.
        unsafe { avx512(kernel) }
    } else if is_x86_feature_detected!("avx2") {
        // SAFETY: as above.
        unsafe { avx2(kernel) }
    } else {
        kernel.run();
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn dispatch(kernel: impl Kernel) {
    kernel.run();
}

/// out[i] = O(a[i], b[i]), where an input of length 1 is used for every i.
///
/// Panics unless each input has length 1 or `out.len()`.
pub fn map<O: Op>(a: &[O::A], b: &[O::B], out: &mut [O::Out]) {
    let n = out.len();
    assert!(a.len() == n || a.len() == 1, "a: wrong length");
    assert!(b.len() == n || b.len() == 1, "b: wrong length");
    if n > 1 && a.len() == 1 && b.len() == 1 {
        out.fill(apply::<O>(&a[0], &b[0]));
    } else if n == 1 {
        out[0] = apply::<O>(&a[0], &b[0]);
    } else if n > 0 {
        dispatch(Map::<O> { a, b, out });
    }
}

struct Map<'a, O: Op> {
    a: &'a [O::A],
    b: &'a [O::B],
    out: &'a mut [O::Out],
}

impl<O: Op> Kernel for Map<'_, O> {
    #[inline(always)]
    fn run(self) {
        let n = self.out.len();
        let (a0, b0) = (self.a[0], self.b[0]);
        // Separate loops over slices of length n, so that nothing in them stops vectorisation.
        match (self.a.len() == n, self.b.len() == n) {
            (true, true) => {
                let (a, b) = (&self.a[..n], &self.b[..n]);
                map_loop::<O>(self.out, |i| a[i], |i| b[i]);
            }
            (true, false) => {
                let a = &self.a[..n];
                map_loop::<O>(self.out, |i| a[i], |_| b0);
            }
            (false, _) => {
                let b = &self.b[..n];
                map_loop::<O>(self.out, |_| a0, |i| b[i]);
            }
        }
    }
}

#[inline(always)]
fn map_loop<O: Op>(out: &mut [O::Out], a: impl Fn(usize) -> O::A, b: impl Fn(usize) -> O::B) {
    let mut all_fast = true;
    for (i, out) in out.iter_mut().enumerate() {
        let (a, b) = (a(i), b(i));
        all_fast &= O::is_fast(&a, &b);
        *out = O::apply::<Fast>(&a, &b);
    }
    if !all_fast {
        for (i, out) in out.iter_mut().enumerate() {
            let (a, b) = (a(i), b(i));
            if !O::is_fast(&a, &b) {
                *out = O::apply::<Exact>(&a, &b);
            }
        }
    }
}

/// Maps many points from the frame of one pose to the outer frame, with a single sin/cos.
///
/// Panics unless `points` and `out` have the same length.
pub fn transform_points(pose: &Row, points: &[Point], out: &mut [Point]) {
    assert_eq!(points.len(), out.len());
    let (sin, cos) = if pose[2].abs() <= FAST_LIMIT {
        Fast::sin_cos(pose[2])
    } else {
        Exact::sin_cos(pose[2])
    };
    let origin = [pose[0], pose[1]];
    dispatch(Rotate {
        sin,
        cos,
        origin,
        points,
        out,
    });
}

struct Rotate<'a> {
    sin: f64,
    cos: f64,
    origin: Point,
    points: &'a [Point],
    out: &'a mut [Point],
}

impl Kernel for Rotate<'_> {
    #[inline(always)]
    fn run(self) {
        for (out, p) in self.out.iter_mut().zip(self.points) {
            *out = rotate_translate(self.sin, self.cos, self.origin, *p);
        }
    }
}

/// The twist between neighbouring poses of each trajectory, ξ_t = log(p_t⁻¹ p_{t+1}).
///
/// `poses` holds trajectories of `len` poses one after another, and `out` receives `len` - 1 twists
/// for each. Panics if the lengths do not fit.
pub fn body_twists(poses: &[Row], len: usize, out: &mut [Row]) {
    assert!(len > 0 && poses.len().is_multiple_of(len));
    assert_eq!(out.len(), poses.len() / len * (len - 1));
    if len > 1 {
        for (poses, out) in poses.chunks_exact(len).zip(out.chunks_exact_mut(len - 1)) {
            map::<LogRelative>(&poses[..len - 1], &poses[1..], out);
        }
    }
}

/// Applies twists one after another from each start pose: p_0 = start, p_{t+1} = p_t exp(ξ_t).
///
/// `twists` holds `len` twists for each start pose, one trajectory after another, and `out` receives
/// `len` + 1 poses for each. Panics if the lengths do not fit.
pub fn integrate(starts: &[Row], twists: &[Row], len: usize, out: &mut [Row]) {
    assert_eq!(twists.len(), starts.len() * len);
    assert_eq!(out.len(), starts.len() * (len + 1));
    for (i, (start, out)) in starts.iter().zip(out.chunks_exact_mut(len + 1)).enumerate() {
        let mut pose = [start[0], start[1], crate::angle::wrap(start[2])];
        out[0] = pose;
        let twists = &twists[i * len..(i + 1) * len];
        for (twists, out) in twists.chunks(BLOCK).zip(out[1..].chunks_mut(BLOCK)) {
            map::<Exp>(twists, &[()], out);
            dispatch(Chain {
                pose: &mut pose,
                steps: out,
            });
        }
    }
}

/// Steps that `integrate` chains at a time, few enough to stay in the L1 cache.
const BLOCK: usize = 256;

/// Replaces at most `BLOCK` steps d_t by the poses p_{t+1} = p_t d_t. `pose` is p_0, then the last
/// pose.
///
/// Only the sums need the previous step, so sin and cos of all headings are vectorised.
struct Chain<'a> {
    pose: &'a mut Row,
    steps: &'a mut [Row],
}

impl Kernel for Chain<'_> {
    #[inline(always)]
    fn run(self) {
        let [mut x, mut y, mut theta] = *self.pose;
        // headings[t] is θ_t, where step t starts.
        let mut headings = [0.0; BLOCK + 1];
        let headings = &mut headings[..=self.steps.len()];
        headings[0] = theta;
        for (heading, step) in headings[1..].iter_mut().zip(&*self.steps) {
            theta = wrap_once(theta + step[2]);
            *heading = theta;
        }
        for (step, heading) in self.steps.iter_mut().zip(&*headings) {
            let (sin, cos) = Fast::sin_cos(*heading);
            let [dx, dy] = rotate_translate(sin, cos, [0.0; 2], [step[0], step[1]]);
            (step[0], step[1]) = (dx, dy);
        }
        for (step, heading) in self.steps.iter_mut().zip(&headings[1..]) {
            x += step[0];
            y += step[1];
            *step = [x, y, *heading];
        }
        *self.pose = [x, y, theta];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Compose, Interpolate, TransformPoint, Wrap};
    use crate::se2::Se2;

    /// Rows with ordinary, special, huge and non-finite angles.
    fn sample(n: usize) -> Vec<Row> {
        let special = [0.0, -0.0, 1e-9, std::f64::consts::PI, 1e6, 1e7, 1e18];
        (0..n)
            .map(|i| {
                let u = i as f64;
                let theta = match i % 31 {
                    30 => special[i / 31 % special.len()],
                    29 if i % 93 == 29 => f64::NAN,
                    _ => (u * 0.73).sin() * 9.0,
                };
                [(u * 1.3).sin() * 5.0, (u * 0.7).cos() * 5.0, theta]
            })
            .collect()
    }

    /// Batches equal single items bit for bit, for sizes around the vector widths.
    fn check<O: Op>(a: &[O::A], b: &[O::B], bits: impl Fn(&O::Out) -> Vec<u64>, zero: O::Out) {
        for n in [0, 1, 2, 3, 7, 8, 9, 17, a.len()] {
            for (a, b) in [(&a[..n], &b[..n]), (&a[..1], &b[..n]), (&a[..n], &b[..1])] {
                let mut out = vec![zero; n];
                map::<O>(a, b, &mut out);
                for i in 0..n {
                    let (a, b) = (a[i.min(a.len() - 1)], b[i.min(b.len() - 1)]);
                    assert_eq!(bits(&out[i]), bits(&apply::<O>(&a, &b)));
                }
            }
        }
    }

    fn bits<const W: usize>(row: &[f64; W]) -> Vec<u64> {
        // All NaN are equal here: their sign and payload are not specified.
        let one = |x: &f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
        row.iter().map(one).collect()
    }

    #[test]
    fn batches_equal_single_items() {
        let a = sample(700);
        let b: Vec<Row> = a.iter().rev().copied().collect();
        let none = vec![(); a.len()];
        let pairs: Vec<[Row; 2]> = a.iter().zip(&b).map(|(a, b)| [*a, *b]).collect();
        let points: Vec<Point> = b.iter().map(|p| [p[0], p[1]]).collect();
        let angles: Vec<f64> = a.iter().map(|p| p[2]).collect();
        check::<Compose>(&a, &b, bits, [0.0; 3]);
        check::<LogRelative>(&a, &b, bits, [0.0; 3]);
        check::<Exp>(&a, &none, bits, [0.0; 3]);
        check::<Interpolate>(&pairs, &angles, bits, [0.0; 3]);
        check::<TransformPoint>(&a, &points, bits, [0.0; 2]);
        check::<Wrap>(&angles, &none, |x| bits(&[*x]), 0.0);
        for pose in &a[..40] {
            let mut out = vec![[0.0; 2]; points.len()];
            transform_points(pose, &points, &mut out);
            for (out, p) in out.iter().zip(&points) {
                assert_eq!(bits(out), bits(&apply::<TransformPoint>(pose, p)));
            }
        }
    }

    #[test]
    fn integrate_equals_chained_poses_and_body_twists_undo_it() {
        for len in [0, 1, 5, 255, 256, 257, 1000] {
            let starts = [[1.0, 2.0, 0.3], [-4.0, 0.5, 40.0]];
            let twists: Vec<Row> = (0..2 * len)
                .map(|i| [0.1, 0.02, (i as f64 * 0.37).sin() * 3.0])
                .collect();
            let mut poses = vec![[0.0; 3]; 2 * (len + 1)];
            integrate(&starts, &twists, len, &mut poses);
            for (i, start) in starts.iter().enumerate() {
                let mut pose = Se2::from(*start);
                for t in 0..=len {
                    let e = pose.relative(&poses[i * (len + 1) + t].into()).log();
                    assert!(e.vx.abs() < 1e-11 && e.vy.abs() < 1e-11 && e.omega.abs() < 1e-11);
                    if t < len {
                        pose = pose * Se2::exp(&twists[i * len + t].into());
                    }
                }
            }
            let mut again = vec![[0.0; 3]; 2 * len];
            body_twists(&poses, len + 1, &mut again);
            for (a, b) in again.iter().flatten().zip(twists.iter().flatten()) {
                assert!((a - b).abs() < 1e-11);
            }
        }
    }
}
