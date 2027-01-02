use crate::error::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    pub fn from_dims(dims: &[usize]) -> Self {
        Self(dims.to_vec())
    }

    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    pub fn elem_count(&self) -> usize {
        self.0.iter().copied().product()
    }

    pub fn dims1(&self) -> Result<usize> {
        match self.0.as_slice() {
            [a] => Ok(*a),
            _ => Err(Error::ShapeMismatch(format!(
                "expected rank 1, got {:?}",
                self.0
            ))),
        }
    }

    pub fn dims2(&self) -> Result<(usize, usize)> {
        match self.0.as_slice() {
            [a, b] => Ok((*a, *b)),
            _ => Err(Error::ShapeMismatch(format!(
                "expected rank 2, got {:?}",
                self.0
            ))),
        }
    }

    pub fn dims3(&self) -> Result<(usize, usize, usize)> {
        match self.0.as_slice() {
            [a, b, c] => Ok((*a, *b, *c)),
            _ => Err(Error::ShapeMismatch(format!(
                "expected rank 3, got {:?}",
                self.0
            ))),
        }
    }

    pub fn dims4(&self) -> Result<(usize, usize, usize, usize)> {
        match self.0.as_slice() {
            [a, b, c, d] => Ok((*a, *b, *c, *d)),
            _ => Err(Error::ShapeMismatch(format!(
                "expected rank 4, got {:?}",
                self.0
            ))),
        }
    }

    pub fn dims5(&self) -> Result<(usize, usize, usize, usize, usize)> {
        match self.0.as_slice() {
            [a, b, c, d, e] => Ok((*a, *b, *c, *d, *e)),
            _ => Err(Error::ShapeMismatch(format!(
                "expected rank 5, got {:?}",
                self.0
            ))),
        }
    }
}

impl From<&[usize]> for Shape {
    fn from(v: &[usize]) -> Self {
        Self(v.to_vec())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Self(v)
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(v: [usize; N]) -> Self {
        Self(v.to_vec())
    }
}

impl From<usize> for Shape {
    fn from(a: usize) -> Self {
        Self(vec![a])
    }
}

impl From<(usize,)> for Shape {
    fn from((a,): (usize,)) -> Self {
        Self(vec![a])
    }
}

impl From<(usize, usize)> for Shape {
    fn from((a, b): (usize, usize)) -> Self {
        Self(vec![a, b])
    }
}

impl From<(usize, usize, usize)> for Shape {
    fn from((a, b, c): (usize, usize, usize)) -> Self {
        Self(vec![a, b, c])
    }
}

impl From<(usize, usize, usize, usize)> for Shape {
    fn from((a, b, c, d): (usize, usize, usize, usize)) -> Self {
        Self(vec![a, b, c, d])
    }
}

impl From<(usize, usize, usize, usize, usize)> for Shape {
    fn from((a, b, c, d, e): (usize, usize, usize, usize, usize)) -> Self {
        Self(vec![a, b, c, d, e])
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    shape: Shape,
    strides: Vec<usize>,
    offset_elems: usize,
}

impl Layout {
    pub fn new(shape: Shape, strides: Vec<usize>, offset_elems: usize) -> Result<Self> {
        if shape.rank() != strides.len() {
            return Err(Error::ShapeMismatch(format!(
                "rank {} != strides len {}",
                shape.rank(),
                strides.len()
            )));
        }
        Ok(Self {
            shape,
            strides,
            offset_elems,
        })
    }

    pub fn contiguous(shape: Shape) -> Self {
        let strides = contiguous_strides(shape.dims());
        Self {
            shape,
            strides,
            offset_elems: 0,
        }
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn offset_elems(&self) -> usize {
        self.offset_elems
    }

    pub fn is_contiguous(&self) -> bool {
        let dims = self.shape.dims();
        let mut expected = 1usize;
        for (&dim, &stride) in dims.iter().zip(self.strides.iter()).rev() {
            if dim == 0 {
                return true;
            }
            if dim != 1 && stride != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }

    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        let dims = self.shape.dims();
        if dim >= dims.len() {
            return Err(Error::InvalidArg(format!(
                "narrow dim {dim} out of range for rank {}",
                dims.len()
            )));
        }
        if start.saturating_add(len) > dims[dim] {
            return Err(Error::InvalidArg(format!(
                "narrow [{start}..{}] exceeds dim {} size {}",
                start.saturating_add(len),
                dim,
                dims[dim]
            )));
        }
        let mut new_dims = dims.to_vec();
        new_dims[dim] = len;
        let offset_elems = self.offset_elems + start * self.strides[dim];
        Ok(Self {
            shape: Shape(new_dims),
            strides: self.strides.clone(),
            offset_elems,
        })
    }

    pub fn transpose(&self, d1: usize, d2: usize) -> Result<Self> {
        let rank = self.shape.rank();
        if d1 >= rank || d2 >= rank {
            return Err(Error::InvalidArg(format!(
                "transpose dims ({d1}, {d2}) out of range for rank {rank}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.swap(d1, d2);
        strides.swap(d1, d2);
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let rank = self.shape.rank();
        if order.len() != rank {
            return Err(Error::InvalidArg(format!(
                "permute len {} != rank {rank}",
                order.len()
            )));
        }
        let mut seen = vec![false; rank];
        let mut dims = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        for &idx in order {
            if idx >= rank || seen[idx] {
                return Err(Error::InvalidArg(format!(
                    "invalid permute order {order:?}"
                )));
            }
            seen[idx] = true;
            dims.push(self.shape.dims()[idx]);
            strides.push(self.strides[idx]);
        }
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    pub fn reshape(&self, new_shape: Shape) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(Error::InvalidArg(
                "reshape requires a contiguous layout".to_string(),
            ));
        }
        if self.shape.elem_count() != new_shape.elem_count() {
            return Err(Error::ShapeMismatch(format!(
                "cannot reshape {:?} ({} elems) to {:?} ({} elems)",
                self.shape.dims(),
                self.shape.elem_count(),
                new_shape.dims(),
                new_shape.elem_count()
            )));
        }
        let strides = contiguous_strides(new_shape.dims());
        Ok(Self {
            shape: new_shape,
            strides,
            offset_elems: self.offset_elems,
        })
    }

    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let rank = self.shape.rank();
        if dim > rank {
            return Err(Error::InvalidArg(format!(
                "unsqueeze dim {dim} out of range for rank {rank}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        let inserted_stride = if dim == rank {
            1
        } else {
            dims[dim].saturating_mul(strides[dim])
        };
        dims.insert(dim, 1);
        strides.insert(dim, inserted_stride);
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        let rank = self.shape.rank();
        if dim >= rank {
            return Err(Error::InvalidArg(format!(
                "squeeze dim {dim} out of range for rank {rank}"
            )));
        }
        if self.shape.dims()[dim] != 1 {
            return Err(Error::ShapeMismatch(format!(
                "cannot squeeze dim {dim} with size {}",
                self.shape.dims()[dim]
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.remove(dim);
        strides.remove(dim);
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    pub fn flatten_all(&self) -> Result<Self> {
        self.reshape(Shape::from(self.shape.elem_count()))
    }
}

pub fn contiguous_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    let mut acc = 1usize;
    for (stride, &dim) in strides.iter_mut().zip(dims.iter()).rev() {
        *stride = acc;
        acc = acc.saturating_mul(dim);
    }
    strides
}
