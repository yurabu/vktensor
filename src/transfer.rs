use crate::{
    ClassTargets, Device, Error, Optimizer, Result, Shape, Tensor, TrainingModel, TrainingPlan,
    tensor::{Buffer, Staging},
    training::Arena,
};

pub(crate) struct Buffers {
    pub(crate) x: Tensor,
    pub(crate) y: Option<Tensor>,
    pub(crate) labels: Option<ClassTargets>,
    pub(crate) prediction: Tensor,
    staging: Staging,
}

struct Layout {
    x: Shape,
    target: Shape,
    prediction: Shape,
    staging: u64,
}

impl Layout {
    fn new(
        rows: usize,
        inputs: usize,
        outputs: usize,
        classification: bool,
        batch: usize,
    ) -> Result<Self> {
        if classification && outputs < 2 {
            return Err(Error::InvalidTraining(
                "classification requires at least two classes",
            ));
        }
        let x = Shape::new(&[rows, inputs])?;
        let target = if classification {
            Shape::new(&[rows])?
        } else {
            Shape::new(&[rows, outputs])?
        };
        let prediction = Shape::new(&[batch, outputs])?;
        // Each transfer completes before the next starts, including two-word status reads.
        let staging = x.bytes().max(target.bytes()).max(prediction.bytes()).max(8);
        Ok(Self {
            x,
            target,
            prediction,
            staging,
        })
    }
}

fn total(bytes: &[usize]) -> Result<usize> {
    bytes.iter().try_fold(0usize, |sum, &n| {
        sum.checked_add(n)
            .ok_or(Error::ResourceLimit("Vulkan buffer byte count overflows"))
    })
}

impl Buffers {
    pub(crate) fn estimate(
        device: &Device,
        rows: usize,
        inputs: usize,
        outputs: usize,
        classification: bool,
        batch: usize,
    ) -> Result<(usize, usize)> {
        let layout = Layout::new(rows, inputs, outputs, classification, batch)?;
        let storage = total(&[
            Buffer::storage_bytes(&device.0, layout.x)?,
            Buffer::storage_bytes(&device.0, layout.target)?,
            Buffer::storage_bytes(&device.0, layout.prediction)?,
        ])?;
        Ok((Staging::estimate(device, layout.staging)?, storage))
    }

    pub(crate) fn new(
        device: &Device,
        rows: usize,
        inputs: usize,
        outputs: usize,
        classification: bool,
        batch: usize,
    ) -> Result<Self> {
        let layout = Layout::new(rows, inputs, outputs, classification, batch)?;
        let target = device.empty(layout.target)?;
        let (y, labels) = if classification {
            (
                None,
                Some(ClassTargets {
                    classes: outputs,
                    tensor: target,
                }),
            )
        } else {
            (Some(target), None)
        };
        Ok(Self {
            x: device.empty(layout.x)?,
            y,
            labels,
            prediction: device.empty(layout.prediction)?,
            staging: Staging::new(device, layout.staging)?,
        })
    }

    pub(crate) fn allocated_bytes(&self) -> Result<(usize, usize)> {
        let target = self
            .y
            .as_ref()
            .or_else(|| self.labels.as_ref().map(|l| &l.tensor))
            .expect("a slot has one target tensor");
        let storage = total(&[
            self.x.buffer.allocated_bytes(),
            target.buffer.allocated_bytes(),
            self.prediction.buffer.allocated_bytes(),
        ])?;
        Ok((self.staging.allocated_bytes(), storage))
    }

    /// Only the uploaded prefix is valid. Callers mask the tail via `Batch::valid`.
    pub(crate) fn upload(&mut self, x: &[f32], y: &[f32]) -> Result<()> {
        let (_, inputs) = self.x.shape().matrix()?;
        if x.is_empty() || x.len() > self.x.shape().len() || !x.len().is_multiple_of(inputs) {
            return Err(Error::Shape(
                "upload must contain whole feature rows that fit the slot",
            ));
        }
        let rows = x.len() / inputs;
        if !y.is_empty() {
            if let Some(labels) = &mut self.labels {
                if y.len() != rows
                    || y.iter()
                        .any(|&v| v.fract() != 0.0 || v < 0.0 || v as usize >= labels.classes)
                {
                    return Err(Error::InvalidTraining(
                        "expected one in-range class index per uploaded row",
                    ));
                }
                self.staging.upload(&mut labels.tensor, y, true)?;
            } else if let Some(target) = &mut self.y {
                if y.len() != rows * target.shape().matrix()?.1 {
                    return Err(Error::Shape(
                        "expected one regression target row per uploaded row",
                    ));
                }
                self.staging.upload(target, y, false)?;
            }
        }
        self.staging.upload(&mut self.x, x, false)
    }

    pub(crate) fn read(&mut self, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.prediction.shape().len() {
            return Err(Error::Shape("readback must hold one full prediction batch"));
        }
        self.staging.read(&self.prediction, 0, dst)
    }

    pub(crate) fn check_finite(&mut self, plan: &TrainingPlan) -> Result<()> {
        plan.check_with_staging(&mut self.staging)
    }
}

pub(crate) fn plan_bytes(
    device: &Device,
    model: TrainingModel,
    batch: usize,
    inputs: usize,
    hidden: usize,
    outputs: usize,
    optimizer: Optimizer,
) -> Result<(usize, usize, usize, usize)> {
    let arena = Arena::layout(device, model, batch, inputs, hidden, outputs, optimizer)?;
    let size = Buffer::storage_bytes(&device.0, arena.shape)?;
    let parameters = arena.parameters * size_of::<f32>();
    let moments = match optimizer {
        Optimizer::Sgd => 0,
        Optimizer::AdamW(_) => arena.trainable * 2 * size_of::<f32>(),
    };
    // Dense gradients include frozen slots. Scratch absorbs arena padding and the loss destination.
    let scratch = total(&[
        size - 2 * parameters - moments,
        Buffer::storage_bytes(&device.0, Shape::new(&[1])?)?,
    ])?;
    Ok((parameters, parameters, moments, scratch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdamW, DeviceOptions};

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn reuse_uploads_and_readbacks() -> Result<()> {
        let device = Device::new(DeviceOptions {
            validation: std::env::var_os("VKTENSOR_VALIDATION").is_some(),
            ..DeviceOptions::default()
        })?;
        let model = TrainingModel::FixedRbf;
        let optimizer = Optimizer::AdamW(AdamW::default());
        let before = device.counters().device_memory_allocations;
        let (p, g, m, s) = plan_bytes(&device, model, 2, 1, 1, 2, optimizer)?;
        let estimate = Buffers::estimate(&device, 3, 1, 2, true, 2)?;
        assert_eq!(device.counters().device_memory_allocations, before);
        let mut slot = Buffers::new(&device, 3, 1, 2, true, 2)?;
        assert_eq!(slot.allocated_bytes()?, estimate);
        let plan = TrainingPlan::with_options(
            &device,
            model,
            2,
            1,
            1,
            2,
            &[0., 1., 1., 2., 0., 0.],
            crate::Loss::CrossEntropy,
            optimizer,
        )?;
        let _loss = device.empty([1])?;
        assert_eq!(g as u64, plan.gradient_bytes());
        assert_eq!(m as u64, plan.optimizer_bytes());
        device.peak_allocated_bytes(true);
        assert_eq!(
            p + g + m + s + estimate.0 + estimate.1,
            device.peak_allocated_bytes(false) as usize
        );
        let before = device.counters();
        slot.upload(&[2., 1., 3.], &[1., 0., 1.])?;
        for invalid in [1.5, -1., 2., f32::NAN] {
            assert!(slot.upload(&[0.], &[invalid]).is_err());
        }
        slot.upload(&[0.], &[])?;
        plan.predict(&slot.x, 0, 1, &mut slot.prediction)?;
        let mut output = [0.; 4];
        slot.read(&mut output)?;
        assert_eq!(output, [1., 2., 0., 0.]);
        slot.check_finite(&plan)?;
        let after = device.counters();
        assert_eq!(
            after.uploaded_tensor_bytes - before.uploaded_tensor_bytes,
            28
        );
        assert_eq!(
            after.downloaded_tensor_bytes - before.downloaded_tensor_bytes,
            24
        );
        assert_eq!(
            before.device_memory_allocations,
            after.device_memory_allocations
        );
        let labels = slot.labels.as_ref().unwrap().tensor.download()?;
        assert_eq!(
            labels.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            [1, 0, 1]
        );

        let mut regression = Buffers::new(&device, 3, 2, 1, false, 2)?;
        assert_eq!(
            regression.allocated_bytes()?,
            Buffers::estimate(&device, 3, 2, 1, false, 2)?
        );
        let before = device.counters().device_memory_allocations;
        regression.upload(&[1., 2., 3., 4., 5., 6.], &[0., 1., 2.])?;
        regression.upload(&[7., 8.], &[-3.])?;
        assert_eq!(device.counters().device_memory_allocations, before);
        assert_eq!(regression.y.as_ref().unwrap().download()?, [-3., 1., 2.]);
        assert_eq!(device.validation_errors(), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn async_slots_hold_multiple_uploads_in_flight() -> Result<()> {
        let device = Device::new(DeviceOptions {
            validation: std::env::var_os("VKTENSOR_VALIDATION").is_some(),
            ..DeviceOptions::default()
        })?;
        const SLOTS: usize = 4;
        const ELEMENTS: usize = 16;
        let bytes = (ELEMENTS * 4) as u64;
        let staging_bytes = Staging::estimate(&device, bytes)?;
        let mut staging = Staging::with_slots(&device, bytes, SLOTS)?;
        // Every slot reserves its staging buffer up front, so the ring's footprint is
        // exactly SLOTS times the single-slot estimate.
        assert_eq!(staging.allocated_bytes(), SLOTS * staging_bytes);
        let values: Vec<f32> = (0..ELEMENTS).map(|i| i as f32).collect();
        let mut dsts = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            dsts.push(device.empty([ELEMENTS])?);
        }
        let before = device.counters();
        // Exactly SLOTS tickets in flight at once: the ring holds all of them without
        // returning Busy, and each ticket proves its copy landed before the slot reuses.
        let mut tickets = Vec::with_capacity(SLOTS);
        for dst in &mut dsts {
            tickets.push(staging.upload_ticket(dst, &values, false)?);
        }
        for ticket in &tickets {
            ticket.wait()?;
        }
        let after = device.counters();
        assert_eq!(
            after.uploaded_tensor_bytes - before.uploaded_tensor_bytes,
            (SLOTS as u64) * bytes
        );
        assert_eq!(
            after.transfer_submissions - before.transfer_submissions,
            SLOTS as u64
        );
        for dst in &dsts {
            assert_eq!(dst.download()?, values);
        }
        let end = device.counters();
        assert_eq!(
            end.downloaded_tensor_bytes - after.downloaded_tensor_bytes,
            (SLOTS as u64) * bytes
        );
        Ok(())
    }
}
