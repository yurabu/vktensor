use crate::{
    Device, Error, GaussianRbf, Linear, Result, Shape, Tensor,
    device::{Commands, Context, TILE},
    tensor::{ALL_GPU_ACCESS, Buffer, State},
};
use ash::vk;
use std::{
    io::Cursor,
    sync::{Arc, Mutex, atomic::Ordering::Relaxed},
};

const COMPUTE_ACCESS: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
    ),
);

#[derive(Clone, Copy)]
enum Kernel {
    Linear,
    Relu,
    Gaussian,
}

impl Kernel {
    fn code(self) -> &'static [u8] {
        match self {
            Self::Linear => include_bytes!(concat!(env!("OUT_DIR"), "/linear.spv")),
            Self::Relu => include_bytes!(concat!(env!("OUT_DIR"), "/relu.spv")),
            Self::Gaussian => include_bytes!(concat!(env!("OUT_DIR"), "/gaussian.spv")),
        }
    }
}

pub(crate) enum Slot {
    Input,
    Output,
    Scratch,
    Parameter(Arc<Buffer>),
}

pub(crate) struct Dispatch {
    kernel: Kernel,
    dims: [u32; 3],
    slots: [Option<Slot>; 4],
}

impl Dispatch {
    pub(crate) fn linear(rows: usize, layer: &Linear, input: Slot, output: Slot) -> Self {
        Self {
            kernel: Kernel::Linear,
            dims: [rows as u32, layer.cols as u32, layer.inner as u32],
            slots: [
                Some(input),
                Some(Slot::Parameter(layer.weights.buffer.clone())),
                Some(Slot::Parameter(layer.bias.buffer.clone())),
                Some(output),
            ],
        }
    }

    pub(crate) fn gaussian(rows: usize, layer: &GaussianRbf, output: Slot) -> Self {
        Self {
            kernel: Kernel::Gaussian,
            dims: [rows as u32, layer.cols as u32, layer.inner as u32],
            slots: [
                Some(Slot::Input),
                Some(Slot::Parameter(layer.centers.buffer.clone())),
                Some(Slot::Parameter(layer.beta.buffer.clone())),
                Some(output),
            ],
        }
    }

    pub(crate) fn relu(rows: usize, cols: usize) -> Self {
        Self {
            kernel: Kernel::Relu,
            dims: [rows as u32, cols as u32, 0],
            slots: [Some(Slot::Scratch), None, None, None],
        }
    }

    fn groups(&self) -> [u32; 2] {
        [self.dims[1].div_ceil(TILE), self.dims[0].div_ceil(TILE)]
    }
}

struct Resources {
    commands: Commands,
    scratch: Option<Arc<Buffer>>,
    stages: Vec<Dispatch>,
    sets: Vec<vk::DescriptorSet>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorPool,
    pipelines: [vk::Pipeline; 3],
}

impl Drop for Resources {
    fn drop(&mut self) {
        let raw = &self.commands.context.raw;
        unsafe {
            for pipeline in self.pipelines {
                raw.destroy_pipeline(pipeline, None);
            }
            raw.destroy_descriptor_pool(self.descriptors, None);
            raw.destroy_pipeline_layout(self.layout, None);
            raw.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl Resources {
    fn new(context: &Arc<Context>, scratch: Option<Shape>, stages: Vec<Dispatch>) -> Result<Self> {
        let mut resources = Self {
            commands: Commands::new(context)?,
            scratch: scratch.map(|s| Buffer::storage(context, s)).transpose()?,
            stages,
            sets: Vec::new(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            descriptors: vk::DescriptorPool::null(),
            pipelines: [vk::Pipeline::null(); 3],
        };
        let raw = &context.raw;
        let bindings: [_; 4] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        resources.set_layout = unsafe {
            raw.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| Error::vulkan("create descriptor set layout", e))?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(12)];
        let layout = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&resources.set_layout))
            .push_constant_ranges(&push);
        resources.layout = unsafe { raw.create_pipeline_layout(&layout, None) }
            .map_err(|e| Error::vulkan("create pipeline layout", e))?;
        let set_count = resources.stages.len();
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4 * set_count as u32)];
        resources.descriptors = unsafe {
            raw.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(set_count as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| Error::vulkan("create descriptor pool", e))?;
        let layouts = vec![resources.set_layout; set_count];
        resources.sets = unsafe {
            raw.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(resources.descriptors)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| Error::vulkan("allocate descriptor sets", e))?;
        for stage in &resources.stages {
            let pipeline = &mut resources.pipelines[stage.kernel as usize];
            if *pipeline == vk::Pipeline::null() {
                *pipeline = create_pipeline(context, resources.layout, stage.kernel)?;
            }
        }
        Ok(resources)
    }

    fn record(&self, input: &Buffer, output: &Buffer) -> Result<()> {
        let context = &self.commands.context;
        let cmd = self.commands.cmd;
        self.commands.begin()?;
        // Cover accesses from earlier submissions on this queue, including buffer reuse
        // by a different plan and transfers outside the forward pass.
        context.barrier(cmd, ALL_GPU_ACCESS, COMPUTE_ACCESS);
        for (index, (stage, &set)) in self.stages.iter().zip(&self.sets).enumerate() {
            let count = stage.slots.iter().flatten().count();
            let mut infos = [vk::DescriptorBufferInfo::default(); 4];
            for (info, slot) in infos.iter_mut().zip(stage.slots.iter().flatten()) {
                *info = match slot {
                    Slot::Input => input,
                    Slot::Output => output,
                    Slot::Scratch => self.scratch.as_ref().expect("scratch slot allocated"),
                    Slot::Parameter(buffer) => buffer,
                }
                .descriptor();
            }
            let writes: [_; 4] = std::array::from_fn(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&infos[i]))
            });
            let [x, y] = stage.groups();
            let constants = stage.dims.map(u32::to_ne_bytes);
            unsafe {
                let raw = &context.raw;
                raw.update_descriptor_sets(&writes[..count], &[]);
                raw.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines[stage.kernel as usize],
                );
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.layout,
                    0,
                    &[set],
                    &[],
                );
                raw.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    constants.as_flattened(),
                );
                raw.cmd_dispatch(cmd, x, y, 1);
            }
            if index + 1 != self.stages.len() {
                context.barrier(cmd, COMPUTE_ACCESS, COMPUTE_ACCESS);
            }
        }
        self.commands.end()
    }
}

fn create_pipeline(
    context: &Context,
    layout: vk::PipelineLayout,
    kernel: Kernel,
) -> Result<vk::Pipeline> {
    let words = ash::util::read_spv(&mut Cursor::new(kernel.code()))
        .expect("embedded SPIR-V written by build script");
    let raw = &context.raw;
    let shader = unsafe {
        raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| Error::vulkan("create shader module", e))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .layout(layout)
        .stage(stage);
    let pipeline =
        unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe { raw.destroy_shader_module(shader, None) };
    match pipeline {
        Ok(pipelines) => {
            context.metrics.pipelines.fetch_add(1, Relaxed);
            Ok(pipelines[0])
        }
        Err((pipelines, error)) => {
            for pipeline in pipelines {
                unsafe { raw.destroy_pipeline(pipeline, None) };
            }
            Err(Error::vulkan("create compute pipeline", error))
        }
    }
}

pub struct Plan {
    resources: Arc<Resources>,
    input: Shape,
    output: Shape,
    previous: Mutex<Option<Arc<Flight>>>,
}

impl Plan {
    pub(crate) fn new(
        device: &Device,
        input: Shape,
        output: Shape,
        scratch: Option<Shape>,
        stages: Vec<Dispatch>,
    ) -> Result<Self> {
        let limits = &device.0.limits;
        for shape in [Some(input), Some(output), scratch].into_iter().flatten() {
            if shape.bytes() > u64::from(limits.max_storage_buffer_range) {
                return Err(Error::ResourceLimit(
                    "plan tensor exceeds maxStorageBufferRange",
                ));
            }
            if shape.bytes() > device.0.max_buffer_size
                || shape.bytes() > device.0.max_allocation_size
            {
                return Err(Error::ResourceLimit(
                    "plan tensor exceeds Vulkan buffer or allocation limits",
                ));
            }
        }
        for stage in &stages {
            let [x, y] = stage.groups();
            if x > limits.max_compute_work_group_count[0]
                || y > limits.max_compute_work_group_count[1]
            {
                return Err(Error::ResourceLimit(
                    "dispatch exceeds maxComputeWorkGroupCount",
                ));
            }
        }
        Ok(Self {
            resources: Arc::new(Resources::new(&device.0, scratch, stages)?),
            input,
            output,
            previous: Mutex::new(None),
        })
    }

    pub fn input_shape(&self) -> Shape {
        self.input
    }

    pub fn output_shape(&self) -> Shape {
        self.output
    }

    pub fn submit(&self, input: &Tensor, output: &mut Tensor) -> Result<Submission> {
        let context = &self.resources.commands.context;
        input.on(context)?;
        output.on(context)?;
        if input.shape() != self.input || output.shape() != self.output {
            return Err(Error::Shape(
                "input and output must match the compiled plan",
            ));
        }
        let mut previous = self.previous.lock().expect("plan mutex poisoned");
        if let Some(flight) = &*previous {
            flight.require_complete()?;
        }
        input.input_ready()?;
        output.output_available()?;
        self.resources.record(&input.buffer, &output.buffer)?;
        let value = context.submit(self.resources.commands.cmd)?;
        context.metrics.compute.fetch_add(1, Relaxed);
        let flight = Arc::new(Flight {
            context: context.clone(),
            value,
            keepalive: Mutex::new(Some(KeepAlive {
                _resources: self.resources.clone(),
                _input: input.buffer.clone(),
                _output: output.buffer.clone(),
            })),
        });
        *previous = Some(flight.clone());
        output.state = State::Produced(flight.clone());
        Ok(Submission(flight))
    }
}

struct KeepAlive {
    _resources: Arc<Resources>,
    _input: Arc<Buffer>,
    _output: Arc<Buffer>,
}

pub(crate) struct Flight {
    context: Arc<Context>,
    value: u64,
    keepalive: Mutex<Option<KeepAlive>>,
}

impl Flight {
    pub(crate) fn require_complete(&self) -> Result<()> {
        let mut held = self.keepalive.lock().expect("completion mutex poisoned");
        if held.is_some() && !self.context.complete(self.value)? {
            return Err(Error::Busy);
        }
        *held = None;
        Ok(())
    }

    pub(crate) fn wait(&self) -> Result<()> {
        if self
            .keepalive
            .lock()
            .expect("completion mutex poisoned")
            .is_some()
        {
            self.context.wait(self.value)?;
            *self.keepalive.lock().expect("completion mutex poisoned") = None;
        }
        Ok(())
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        if let Some(held) = self
            .keepalive
            .get_mut()
            .expect("completion mutex poisoned")
            .take()
            && let Err(error) = self.context.wait(self.value)
        {
            eprintln!("Vulkan submission retirement failed: {error}");
            if !matches!(error, Error::DeviceLost) {
                // Without a completion proof these handles are still potentially in use.
                std::mem::forget(held);
            }
        }
    }
}

pub struct Submission(Arc<Flight>);

impl Submission {
    pub fn wait(&self) -> Result<()> {
        self.0.wait()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceOptions, Mlp};

    fn hardware() -> Device {
        let validation = std::env::var_os("VKTENSOR_VALIDATION").is_some();
        Device::new(DeviceOptions {
            validation,
            ..DeviceOptions::default()
        })
        .expect("an eligible physical GPU and the requested validation configuration")
    }

    fn check(
        device: &Device,
        name: &str,
        tensor: &Tensor,
        shape: [usize; 2],
        expected: &[f64],
    ) -> f64 {
        assert_eq!(tensor.shape().as_ref(), shape);
        let actual = tensor.download().unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut max_error = 0.0f64;
        for (index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            let error = (f64::from(value) - reference).abs();
            let tolerance = if name == "Gaussian" && index == 2 {
                1e-4 * reference.abs()
            } else {
                1e-6 + 1e-5 * reference.abs()
            };
            assert!(
                value.is_finite() && error <= tolerance,
                "{}: {name}[{index}]: expected {reference}, actual {value}, tolerance {tolerance}",
                device.info().name
            );
            max_error = max_error.max(error);
        }
        max_error
    }

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn isolated_kernels() {
        let device = hardware();
        let x = device
            .upload([3, 2], &[1.0, 2.0, -1.0, 0.0, 0.0, 0.0])
            .unwrap();
        let make_linear = |bias| {
            Linear::new(
                device
                    .upload([2, 3], &[1.0, -1.0, 2.0, 1.0, 1.0, -1.0])
                    .unwrap(),
                device.upload([3], bias).unwrap(),
            )
            .unwrap()
        };
        let shape = Shape::new(&[3, 3]).unwrap();
        let mut y = device.empty(shape).unwrap();
        for (bias, expected) in [
            (&[0.0, 0.0, 0.0][..], [3., 1., 0., -1., 1., -2., 0., 0., 0.]),
            (
                &[0.5, -0.5, 2.0][..],
                [3.5, 0.5, 2., -0.5, 0.5, 0., 0.5, -0.5, 2.],
            ),
        ] {
            let linear = make_linear(bias);
            let plan = Plan::new(
                &device,
                x.shape(),
                shape,
                None,
                vec![Dispatch::linear(3, &linear, Slot::Input, Slot::Output)],
            )
            .unwrap();
            plan.submit(&x, &mut y).unwrap();
            check(&device, "Linear", &y, [3, 3], &expected);
        }

        let mut y = device
            .upload(shape, &[3., 1., 0., -1., 1., -2., 0., 0., 0.])
            .unwrap();
        let mut relu = Dispatch::relu(3, 3);
        relu.slots[0] = Some(Slot::Output);
        let plan = Plan::new(&device, x.shape(), shape, None, vec![relu]).unwrap();
        plan.submit(&x, &mut y).unwrap();
        check(
            &device,
            "ReLU",
            &y,
            [3, 3],
            &[3., 1., 0., 0., 1., 0., 0., 0., 0.],
        );

        let expected = [
            1.,
            (-25.0f64 / 8.).exp(),
            (-25.0f64 / 2.).exp(),
            1.,
            (-8.0f64).exp(),
            (-9.0f64 / 8.).exp(),
        ];
        let mut max_error = 0.0f64;
        for shift in [0., 8192.] {
            let x = device
                .upload([3, 2], &[0., 0., 3., 4., 0., 4.].map(|v| v + shift))
                .unwrap();
            let centers = device
                .upload([2, 2], &[0., 0., 3., 4.].map(|v| v + shift))
                .unwrap();
            let gaussian = GaussianRbf::new(centers, &[1., 2.]).unwrap();
            let mut y = device.empty(x.shape()).unwrap();
            let plan = Plan::new(
                &device,
                x.shape(),
                y.shape(),
                None,
                vec![Dispatch::gaussian(3, &gaussian, Slot::Output)],
            )
            .unwrap();
            plan.submit(&x, &mut y).unwrap();
            max_error = max_error.max(check(&device, "Gaussian", &y, [3, 2], &expected));
        }
        println!(
            "{}: isolated Gaussian maximum absolute error {max_error:.9e}",
            device.info().name
        );
        assert_eq!(device.validation_errors(), 0);
    }

    struct QueueGate<'a> {
        context: &'a Context,
        semaphore: vk::Semaphore,
        value: u64,
    }

    impl<'a> QueueGate<'a> {
        fn close(context: &'a Context) -> Self {
            let mut timeline =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let semaphore = unsafe {
                context.raw.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                    None,
                )
            }
            .unwrap();
            let mut gate = Self {
                context,
                semaphore,
                value: 0,
            };
            let wait = vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            gate.value = context.enqueue(&[], &[wait]).unwrap();
            gate
        }
    }

    impl Drop for QueueGate<'_> {
        fn drop(&mut self) {
            if self.value != 0 {
                let signal = vk::SemaphoreSignalInfo::default()
                    .semaphore(self.semaphore)
                    .value(1);
                unsafe { self.context.raw.signal_semaphore(&signal) }
                    .expect("open test queue gate");
                self.context
                    .wait(self.value)
                    .expect("retire test queue gate");
            }
            unsafe { self.context.raw.destroy_semaphore(self.semaphore, None) };
        }
    }

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn controlled_busy_and_early_drop() {
        let device = hardware();
        let linear = || {
            Linear::new(
                device.upload([1, 1], &[1.]).unwrap(),
                device.upload([1], &[0.]).unwrap(),
            )
            .unwrap()
        };
        let model = Mlp::new(linear(), linear()).unwrap();
        let first = model.compile(&device, 1).unwrap();
        let next = model.compile(&device, 1).unwrap();
        let x = device.upload([1, 1], &[2.]).unwrap();
        let other = device.upload([1, 1], &[7.]).unwrap();
        let mut y = device.empty([1, 1]).unwrap();
        let mut other_y = device.empty([1, 1]).unwrap();
        let gate = QueueGate::close(&device.0);
        let ticket = first.submit(&x, &mut y).unwrap();
        drop(x);
        drop(ticket);
        assert!(matches!(
            first.submit(&other, &mut other_y),
            Err(Error::Busy)
        ));
        assert!(matches!(next.submit(&other, &mut y), Err(Error::Busy)));
        assert!(matches!(next.submit(&y, &mut other_y), Err(Error::Busy)));
        drop(gate);
        check(&device, "early drop", &y, [1, 1], &[2.]);
        first.submit(&other, &mut y).unwrap();
        drop(other);
        drop(first);
        drop(model);
        check(&device, "reuse after gate", &y, [1, 1], &[7.]);
        drop(y);
        drop(other_y);
        drop(next);
        assert_eq!(device.validation_errors(), 0);
    }
}
