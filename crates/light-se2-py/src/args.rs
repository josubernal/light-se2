//! Array arguments: conversion to float64, shape checks and broadcasting.

use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use numpy::{PyUntypedArrayMethods, dtype};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A C-contiguous float64 array of rows with `width` numbers (0: the numbers themselves).
pub struct Arg<'py> {
    array: PyReadonlyArrayDyn<'py, f64>,
    width: usize,
}

impl<'py> Arg<'py> {
    /// Any array-like of real numbers; raises TypeError for the rest.
    pub fn new(x: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let array = match x.cast::<PyArrayDyn<f64>>() {
            Ok(array) if array.is_c_contiguous() => array.clone(),
            _ => convert(x, name)?,
        };
        Ok(Self {
            array: array.try_readonly()?,
            width: 0,
        })
    }

    /// As `new`, for shape (..., W); raises ValueError for another shape.
    pub fn rows<const W: usize>(x: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let mut arg = Self::new(x, name)?;
        if arg.array.shape().last() != Some(&W) {
            return Err(arg.shape_error(name, &format!("(..., {W})")));
        }
        arg.width = W;
        Ok(arg)
    }

    /// As `new`, where each number counts as an item when broadcasting.
    pub fn scalars(x: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        Self::new(x, name)
    }

    pub fn py(&self) -> Python<'py> {
        self.array.py()
    }

    pub fn shape(&self) -> &[usize] {
        self.array.shape()
    }

    /// The shape without the row dimension.
    pub fn lead(&self) -> &[usize] {
        let shape = self.shape();
        &shape[..shape.len() - usize::from(self.width > 0)]
    }

    pub fn as_slice(&self) -> PyResult<&[f64]> {
        Ok(self.array.as_slice()?)
    }

    pub fn as_rows<const W: usize>(&self) -> PyResult<&[[f64; W]]> {
        assert_eq!(self.width, W);
        Ok(self.as_slice()?.as_chunks().0)
    }

    pub fn shape_error(&self, name: &str, expected: &str) -> PyErr {
        let shape = self.shape();
        PyValueError::new_err(format!("{name}: expected shape {expected}, got {shape:?}"))
    }

    /// The shape that all leading shapes broadcast to; raises ValueError if there is none.
    pub fn common_lead(py: Python<'_>, leads: &[&[usize]]) -> PyResult<Vec<usize>> {
        let shapes = leads
            .iter()
            .map(|lead| pyo3::types::PyTuple::new(py, *lead))
            .collect::<PyResult<Vec<_>>>()?;
        let args = pyo3::types::PyTuple::new(py, shapes)?;
        let shape = py.import("numpy")?.call_method1("broadcast_shapes", args)?;
        shape.extract()
    }

    /// The array repeated to the given leading shape.
    pub fn expand(self, lead: &[usize]) -> PyResult<Self> {
        if self.lead() == lead {
            return Ok(self);
        }
        let mut shape = lead.to_vec();
        if self.width > 0 {
            shape.push(self.width);
        }
        let np = self.py().import("numpy")?;
        let shape = pyo3::types::PyTuple::new(self.py(), shape)?;
        let view = np.call_method1("broadcast_to", (&*self.array, shape))?;
        let array = np.call_method1("ascontiguousarray", (view,))?;
        let array = array.cast_into::<PyArrayDyn<f64>>()?;
        Ok(Self {
            array: array.try_readonly()?,
            width: self.width,
        })
    }
}

/// x as a C-contiguous float64 array, through NumPy.
fn convert<'py>(x: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let py = x.py();
    let np = py.import("numpy")?;
    let array = np.call_method1("asarray", (x,))?;
    let from = array.getattr("dtype")?;
    let real = np.call_method1("can_cast", (&from, dtype::<f64>(py), "same_kind"))?;
    if !real.extract::<bool>()? {
        let msg = format!("{name}: expected real numbers, got dtype {from}");
        return Err(PyTypeError::new_err(msg));
    }
    let options = PyDict::new(py);
    options.set_item("dtype", dtype::<f64>(py))?;
    options.set_item("order", "C")?;
    let array = np.call_method("asarray", (array,), Some(&options))?;
    Ok(array.cast_into::<PyArrayDyn<f64>>()?)
}

/// Brings all arguments to one leading shape. Those with a single item stay as they are.
pub fn broadcast<const N: usize>(args: [Arg<'_>; N]) -> PyResult<([Arg<'_>; N], Vec<usize>)> {
    let longest = args.iter().map(Arg::lead).max_by_key(|lead| lead.len());
    let longest = longest.unwrap_or_default();
    let same = |arg: &Arg<'_>| arg.lead().is_empty() || arg.lead() == longest;
    if args.iter().all(same) {
        let lead = longest.to_vec();
        return Ok((args, lead));
    }
    let leads: Vec<&[usize]> = args.iter().map(Arg::lead).collect();
    let lead = Arg::common_lead(args[0].py(), &leads)?;
    let expanded = args.map(|arg| {
        if arg.lead().iter().product::<usize>() == 1 {
            Ok(arg)
        } else {
            arg.expand(&lead)
        }
    });
    let expanded: Vec<Arg<'_>> = expanded.into_iter().collect::<PyResult<_>>()?;
    let expanded = expanded.try_into().ok().expect("N arguments in, N out");
    Ok((expanded, lead))
}

/// A new array of shape (*lead, width), or `lead` for width 0.
pub fn output<'py>(
    py: Python<'py>,
    lead: &[usize],
    width: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let mut shape = lead.to_vec();
    if width > 0 {
        shape.push(width);
    }
    Ok(PyArrayDyn::zeros(py, shape, false))
}

pub fn output_rows<'a, const W: usize>(
    out: &'a mut PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<&'a mut [[f64; W]]> {
    Ok(out.as_slice_mut()?.as_chunks_mut().0)
}
