//! NumPy kernels behind the `light_se2` Python package.
//!
//! float64 C-contiguous arrays are used in place; anything else goes through NumPy once. This is in
//! Rust, not Python, because on small batches the checks would cost more than the maths.

use pyo3::prelude::*;

mod args;

#[pymodule]
mod _core {
    use crate::args::{Arg, broadcast, output, output_rows};
    use light_se2::batch::{self, map};
    use light_se2::ops::{Compose, Exp, Interpolate, Inverse, Log, Op, Relative, Row};
    use light_se2::ops::{TransformPoint, Wrap};
    use numpy::{PyArrayDyn, PyArrayMethods};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    type Any<'a, 'py> = &'a Bound<'py, PyAny>;
    type Out<'py> = PyResult<Bound<'py, PyArrayDyn<f64>>>;

    fn unary<'py, O: Op<A = Row, B = (), Out = Row>>(x: Any<'_, 'py>, name: &str) -> Out<'py> {
        let x = Arg::rows::<3>(x, name)?;
        let out = output(x.py(), x.lead(), 3)?;
        map::<O>(x.as_rows()?, &[()], output_rows(&mut out.readwrite())?);
        Ok(out)
    }

    fn binary<'py, O: Op<A = Row, B = Row, Out = Row>>(
        a: Any<'_, 'py>,
        b: Any<'_, 'py>,
    ) -> Out<'py> {
        let ([a, b], lead) = broadcast([Arg::rows::<3>(a, "a")?, Arg::rows::<3>(b, "b")?])?;
        let out = output(a.py(), &lead, 3)?;
        map::<O>(
            a.as_rows()?,
            b.as_rows()?,
            output_rows(&mut out.readwrite())?,
        );
        Ok(out)
    }

    #[pyfunction]
    fn wrap<'py>(angles: Any<'_, 'py>) -> Out<'py> {
        let a = Arg::new(angles, "angles")?;
        let out = output(a.py(), a.shape(), 0)?;
        map::<Wrap>(a.as_slice()?, &[()], out.readwrite().as_slice_mut()?);
        Ok(out)
    }

    #[pyfunction]
    fn compose<'py>(a: Any<'_, 'py>, b: Any<'_, 'py>) -> Out<'py> {
        binary::<Compose>(a, b)
    }

    #[pyfunction]
    fn relative<'py>(a: Any<'_, 'py>, b: Any<'_, 'py>) -> Out<'py> {
        binary::<Relative>(a, b)
    }

    #[pyfunction]
    fn inverse<'py>(poses: Any<'_, 'py>) -> Out<'py> {
        unary::<Inverse>(poses, "poses")
    }

    #[pyfunction]
    fn exp<'py>(twists: Any<'_, 'py>) -> Out<'py> {
        unary::<Exp>(twists, "twists")
    }

    #[pyfunction]
    fn log<'py>(poses: Any<'_, 'py>) -> Out<'py> {
        unary::<Log>(poses, "poses")
    }

    #[pyfunction]
    fn interpolate<'py>(a: Any<'_, 'py>, b: Any<'_, 'py>, t: Any<'_, 'py>) -> Out<'py> {
        let (a, b) = (Arg::rows::<3>(a, "a")?, Arg::rows::<3>(b, "b")?);
        let ([a, b, t], lead) = broadcast([a, b, Arg::scalars(t, "t")?])?;
        let out = output(a.py(), &lead, 3)?;
        let (a, b) = (a.as_rows()?, b.as_rows()?);
        let n = a.len().max(b.len());
        let pairs: Vec<[Row; 2]> = if a.len().min(b.len()) == 0 {
            Vec::new()
        } else {
            (0..n)
                .map(|i| [a[i.min(a.len() - 1)], b[i.min(b.len() - 1)]])
                .collect()
        };
        map::<Interpolate>(&pairs, t.as_slice()?, output_rows(&mut out.readwrite())?);
        Ok(out)
    }

    #[pyfunction]
    fn transform_points<'py>(poses: Any<'_, 'py>, points: Any<'_, 'py>) -> Out<'py> {
        let poses = Arg::rows::<3>(poses, "poses")?;
        let ([poses, points], lead) = broadcast([poses, Arg::rows::<2>(points, "points")?])?;
        let out = output(poses.py(), &lead, 2)?;
        let mut view = out.readwrite();
        let view = output_rows(&mut view)?;
        match (poses.as_rows()?, points.as_rows()?) {
            ([pose], points) if points.len() == view.len() => {
                batch::transform_points(pose, points, view);
            }
            (poses, points) => map::<TransformPoint>(poses, points, view),
        }
        Ok(out)
    }

    #[pyfunction]
    fn body_twists<'py>(poses: Any<'_, 'py>) -> Out<'py> {
        let poses = Arg::rows::<3>(poses, "poses")?;
        let (len, lead) = match poses.lead() {
            [lead @ .., len] if *len > 0 => (*len, lead),
            _ => return Err(poses.shape_error("poses", "(..., T, 3) with T >= 1")),
        };
        let out = output(poses.py(), &[lead, &[len - 1]].concat(), 3)?;
        batch::body_twists(poses.as_rows()?, len, output_rows(&mut out.readwrite())?);
        Ok(out)
    }

    #[pyfunction]
    fn integrate<'py>(start: Any<'_, 'py>, twists: Any<'_, 'py>) -> Out<'py> {
        let start = Arg::rows::<3>(start, "start")?;
        let twists = Arg::rows::<3>(twists, "twists")?;
        let Some((&len, lead)) = twists.lead().split_last() else {
            return Err(twists.shape_error("twists", "(..., T, 3)"));
        };
        let (start, twists, lead) = if start.lead() == lead {
            let lead = lead.to_vec();
            (start, twists, lead)
        } else {
            let lead = Arg::common_lead(start.py(), &[start.lead(), lead])?;
            let twists = twists.expand(&[&lead[..], &[len]].concat())?;
            (start.expand(&lead)?, twists, lead)
        };
        let out = output(start.py(), &[&lead[..], &[len + 1]].concat(), 3)?;
        let (starts, twists) = (start.as_rows()?, twists.as_rows()?);
        if twists.len() != starts.len() * len {
            return Err(PyValueError::new_err("twists do not match the start poses"));
        }
        batch::integrate(starts, twists, len, output_rows(&mut out.readwrite())?);
        Ok(out)
    }
}
