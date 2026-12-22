use crate::{
    Device, Error, Plan, Result, Shape, Tensor,
    plan::{Dispatch, Slot},
};

/// A dense linear layer `x @ weights^T + bias` over two device tensors.
/// Weights are `[in, out]` and bias `[out]`, both on the same device.
pub struct Linear {
    pub(crate) weights: Tensor,
    pub(crate) bias: Tensor,
    pub(crate) inner: usize,
    pub(crate) cols: usize,
}

impl Linear {
    /// Validate shapes and device match.
    pub fn new(weights: Tensor, bias: Tensor) -> Result<Self> {
        let (inner, cols) = weights.shape().matrix()?;
        if bias.shape().as_ref() != [cols] {
            return Err(Error::Shape("linear bias must have shape [out]"));
        }
        bias.on(&weights.buffer.context)?;
        weights.input_ready()?;
        bias.input_ready()?;
        Ok(Self {
            weights,
            bias,
            inner,
            cols,
        })
    }
}

/// A Gaussian radial basis function layer with device-resident centers `[C, D]`
/// and one effective width per center.
pub struct GaussianRbf {
    pub(crate) centers: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) cols: usize,
    pub(crate) inner: usize,
}

fn inverse_scales(count: usize, widths: &[f32]) -> Result<Vec<f32>> {
    if widths.len() != count {
        return Err(Error::Shape("one width is required per center"));
    }
    widths
        .iter()
        .enumerate()
        .map(|(index, &sigma)| {
            let s = f64::from(sigma);
            let beta = (0.5 / (s * s)) as f32;
            if !sigma.is_finite() || sigma <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                Err(Error::InvalidWidth { index })
            } else {
                Ok(beta)
            }
        })
        .collect()
}

impl GaussianRbf {
    /// Validate centers and widths; widths are effective sigmas (positive,
    /// finite), one per center.
    pub fn new(centers: Tensor, widths: &[f32]) -> Result<Self> {
        let (cols, inner) = centers.shape().matrix()?;
        centers.input_ready()?;
        let scales = inverse_scales(cols, widths)?;
        let device = Device(centers.buffer.context.clone());
        let beta = device.upload([cols], &scales)?;
        Ok(Self {
            centers,
            beta,
            cols,
            inner,
        })
    }
}

/// A one-hidden-layer MLP: `head(relu(x @ hidden^T + b_hidden) + b_head)`.
pub struct Mlp {
    hidden: Linear,
    head: Linear,
}

/// A radial basis function network: `head(g(x) + b_head)` where `g` is the
/// Gaussian layer.
pub struct RbfNet {
    gaussian: GaussianRbf,
    head: Linear,
}

fn validate_head(params: &Tensor, features: usize, head: &Linear) -> Result<()> {
    if features != head.inner {
        return Err(Error::Shape("linear head input must match feature count"));
    }
    head.weights.on(&params.buffer.context)
}

impl Mlp {
    /// Validate that the head input matches the hidden output and both layers
    /// share one device.
    pub fn new(hidden: Linear, output: Linear) -> Result<Self> {
        validate_head(&hidden.weights, hidden.cols, &output)?;
        Ok(Self {
            hidden,
            head: output,
        })
    }

    /// Compile the network into a fixed-batch inference plan on `device`.
    pub fn compile(&self, device: &Device, batch_size: usize) -> Result<Plan> {
        self.hidden.weights.on(&device.0)?;
        let rows = batch_size;
        let input = Shape::new(&[rows, self.hidden.inner])?;
        let scratch = Shape::new(&[rows, self.hidden.cols])?;
        let output = Shape::new(&[rows, self.head.cols])?;
        Plan::new(
            device,
            input,
            output,
            Some(scratch),
            vec![
                Dispatch::linear(rows, &self.hidden, Slot::Input, Slot::Scratch),
                Dispatch::relu(rows, self.hidden.cols),
                Dispatch::linear(rows, &self.head, Slot::Scratch, Slot::Output),
            ],
        )
    }
}

impl RbfNet {
    /// Validate that the head input matches the center count and both layers
    /// share one device.
    pub fn new(gaussian: GaussianRbf, output: Linear) -> Result<Self> {
        validate_head(&gaussian.centers, gaussian.cols, &output)?;
        Ok(Self {
            gaussian,
            head: output,
        })
    }

    /// Compile the network into a fixed-batch inference plan on `device`.
    pub fn compile(&self, device: &Device, batch_size: usize) -> Result<Plan> {
        self.gaussian.centers.on(&device.0)?;
        let rows = batch_size;
        let input = Shape::new(&[rows, self.gaussian.inner])?;
        let scratch = Shape::new(&[rows, self.gaussian.cols])?;
        let output = Shape::new(&[rows, self.head.cols])?;
        Plan::new(
            device,
            input,
            output,
            Some(scratch),
            vec![
                Dispatch::gaussian(rows, &self.gaussian, Slot::Scratch),
                Dispatch::linear(rows, &self.head, Slot::Scratch, Slot::Output),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_reject_invalid_or_unrepresentable_scales() {
        for value in [
            0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::MIN_POSITIVE,
            f32::MAX,
        ] {
            assert!(matches!(
                inverse_scales(2, &[1.0, value]),
                Err(Error::InvalidWidth { index: 1 })
            ));
        }
        for widths in [&[1.0][..], &[1.0, 2.0, 3.0]] {
            assert!(matches!(inverse_scales(2, widths), Err(Error::Shape(_))));
        }
        assert_eq!(inverse_scales(2, &[1.0, 2.0]).unwrap(), [0.5, 0.125]);
        assert!(inverse_scales(1, &[1e20]).unwrap()[0].is_subnormal());
    }

    #[test]
    fn shapes_reject_nonpositive_and_overflowing_dimensions() {
        for shape in [&[][..], &[0], &[2, 0], &[2, 3, 4]] {
            assert!(matches!(Shape::new(shape), Err(Error::Shape(_))));
        }
        for shape in [[usize::MAX, 2], [65_536, 65_536]] {
            assert!(matches!(Shape::new(&shape), Err(Error::ResourceLimit(_))));
        }
    }
}
