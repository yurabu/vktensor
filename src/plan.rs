use crate::{
    Device, Error, GaussianRbf, Linear, Result, Shape, Tensor,
    device::{Commands, Context, TILE},
    tensor::{ALL_GPU_ACCESS, Buffer, State},
};
use ash::vk;
use std::{
    io::Cursor,
    ops::Range,
    sync::{Arc, Mutex, TryLockError, atomic::Ordering::Relaxed},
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
    Training,
    TrainingResident,
}

impl Kernel {
    fn code(self) -> &'static [u8] {
        match self {
            Self::Linear => include_bytes!(concat!(env!("OUT_DIR"), "/linear.spv")),
            Self::Relu => include_bytes!(concat!(env!("OUT_DIR"), "/relu.spv")),
            Self::Gaussian => include_bytes!(concat!(env!("OUT_DIR"), "/gaussian.spv")),
            Self::Training => include_bytes!(concat!(env!("OUT_DIR"), "/training.spv")),
            Self::TrainingResident => {
                include_bytes!(concat!(env!("OUT_DIR"), "/training_resident.spv"))
            }
        }
    }
}

pub(crate) enum Slot {
    Input,
    Output,
    Scratch,
    Target,
    Parameter(Arc<Buffer>),
}

pub(crate) struct Dispatch {
    kernel: Kernel,
    dims: [u32; 3],
    slots: [Option<Slot>; 4],
    training: Option<[u32; 12]>,
}

impl Dispatch {
    pub(crate) fn linear(rows: usize, layer: &Linear, input: Slot, output: Slot) -> Self {
        Self {
            kernel: Kernel::Linear,
            training: None,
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
            training: None,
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
            training: None,
            dims: [rows as u32, cols as u32, 0],
            slots: [Some(Slot::Scratch), None, None, None],
        }
    }

    pub(crate) fn training(
        rows: usize,
        cols: usize,
        constants: [u32; 12],
        arena: &Tensor,
        resident: bool,
    ) -> Self {
        Self {
            kernel: if resident {
                Kernel::TrainingResident
            } else {
                Kernel::Training
            },
            dims: [rows as u32, cols as u32, 0],
            slots: [
                Some(Slot::Input),
                Some(Slot::Target),
                Some(Slot::Parameter(arena.buffer.clone())),
                Some(Slot::Output),
            ],
            training: Some(constants),
        }
    }

    fn groups(&self) -> [u32; 2] {
        [self.dims[1].div_ceil(TILE), self.dims[0].div_ceil(TILE)]
    }
}

struct Resources {
    commands: Commands,
    tail: Option<Commands>,
    scratch: Option<Arc<Buffer>>,
    stages: Vec<Dispatch>,
    sets: Vec<vk::DescriptorSet>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorPool,
    pipelines: [vk::Pipeline; 5],
    timestamps: vk::QueryPool,
}

impl Drop for Resources {
    fn drop(&mut self) {
        let raw = &self.commands.context.raw;
        unsafe {
            raw.destroy_query_pool(self.timestamps, None);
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
            tail: None,
            scratch: scratch.map(|s| Buffer::storage(context, s)).transpose()?,
            stages,
            sets: Vec::new(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            descriptors: vk::DescriptorPool::null(),
            pipelines: [vk::Pipeline::null(); 5],
            timestamps: vk::QueryPool::null(),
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
            .size(if resources.stages.iter().any(|s| s.training.is_some()) {
                88
            } else {
                12
            })];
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

    fn bind(&self, input: &Buffer, target: Option<&Buffer>, output: &Buffer, stages: Range<usize>) {
        let context = &self.commands.context;
        let mut descriptor_writes = 0;
        for index in stages {
            let stage = &self.stages[index];
            let set = self.sets[index];
            let count = stage.slots.iter().flatten().count();
            let mut infos = [vk::DescriptorBufferInfo::default(); 4];
            for (info, slot) in infos.iter_mut().zip(stage.slots.iter().flatten()) {
                *info = match slot {
                    Slot::Input => input,
                    Slot::Output => output,
                    Slot::Scratch => self.scratch.as_ref().expect("scratch slot allocated"),
                    Slot::Target => target.unwrap_or(input),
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
            unsafe { context.raw.update_descriptor_sets(&writes[..count], &[]) };
            descriptor_writes += count as u64;
        }
        context
            .metrics
            .descriptor_writes
            .fetch_add(descriptor_writes, Relaxed);
    }

    fn dispatch(&self, cmd: vk::CommandBuffer, index: usize, dynamic: [u32; 10]) -> u64 {
        let raw = &self.commands.context.raw;
        let stage = &self.stages[index];
        let set = self.sets[index];
        let [x, y] = stage.groups();
        unsafe {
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
            let push_bytes = if let Some(fixed) = stage.training {
                let mut training = [0; 22];
                training[..12].copy_from_slice(&fixed);
                training[12..].copy_from_slice(&dynamic);
                raw.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    training.map(u32::to_ne_bytes).as_flattened(),
                );
                size_of_val(&training)
            } else {
                raw.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    stage.dims.map(u32::to_ne_bytes).as_flattened(),
                );
                size_of_val(&stage.dims)
            };
            raw.cmd_dispatch(cmd, x, y, 1);
            push_bytes as u64
        }
    }

    fn record(
        &self,
        commands: &Commands,
        stages: Range<usize>,
        dynamic: [u32; 10],
        steps: u32,
        flags: vk::CommandBufferUsageFlags,
    ) -> Result<()> {
        let context = &commands.context;
        let cmd = commands.cmd;
        commands.begin_with(flags)?;
        let timed = self.timestamps != vk::QueryPool::null();
        if timed {
            unsafe {
                context.raw.cmd_reset_query_pool(
                    cmd,
                    self.timestamps,
                    0,
                    2 * self.stages.len() as u32,
                );
            }
        }
        context.barrier(cmd, ALL_GPU_ACCESS, COMPUTE_ACCESS);
        let mut push_constant_bytes = 0u64;
        for step in 0..steps {
            for index in stages.clone() {
                if timed {
                    unsafe {
                        context.raw.cmd_write_timestamp2(
                            cmd,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            self.timestamps,
                            2 * index as u32,
                        );
                    }
                }
                push_constant_bytes += self.dispatch(cmd, index, dynamic);
                if timed {
                    unsafe {
                        context.raw.cmd_write_timestamp2(
                            cmd,
                            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                            self.timestamps,
                            2 * index as u32 + 1,
                        );
                    }
                }
                if step + 1 != steps || index + 1 != stages.end {
                    context.barrier(cmd, COMPUTE_ACCESS, COMPUTE_ACCESS);
                }
            }
        }
        context
            .metrics
            .push_constant_bytes
            .fetch_add(push_constant_bytes, Relaxed);
        commands.end()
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

/// A compiled, fixed-shape compute plan over one input, an optional target and
/// one output. Submissions on one plan are serialized: a new submission fails
/// with [`crate::Error::Busy`] until the previous [`Submission`] completes.
pub struct Plan {
    work: Work,
    input: Shape,
    output: Shape,
}

pub(crate) struct Work {
    resources: Arc<Resources>,
    previous: Mutex<Option<Arc<Flight>>>,
}

impl Work {
    pub(crate) fn enable_timing(&mut self) -> Result<()> {
        let resources = Arc::get_mut(&mut self.resources).ok_or(Error::Busy)?;
        let ctx = &resources.commands.context;
        if ctx.timestamp_bits != 0 && resources.timestamps == vk::QueryPool::null() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                // One before/after pair per stage (OBS-06).
                .query_count(2 * resources.stages.len() as u32);
            resources.timestamps = unsafe { ctx.raw.create_query_pool(&info, None) }
                .map_err(|e| Error::vulkan("create timestamp pool", e))?;
        }
        Ok(())
    }

    /// Per-stage GPU durations, in stage order, for the last submitted window.
    /// Read after the one active submission has completed, before reusing its slot.
    /// Returns `None` when timestamps are unavailable or timing was not enabled.
    pub(crate) fn elapsed(&self) -> Result<Option<Vec<f64>>> {
        let pool = self.resources.timestamps;
        if pool == vk::QueryPool::null() {
            return Ok(None);
        }
        let ctx = &self.resources.commands.context;
        let stages = self.resources.stages.len();
        let mut ticks = vec![0_u64; 2 * stages];
        unsafe {
            ctx.raw
                .get_query_pool_results(pool, 0, &mut ticks, vk::QueryResultFlags::TYPE_64)
        }
        .map_err(|e| Error::vulkan("read timestamp pool", e))?;
        let mask = u64::MAX >> (64 - ctx.timestamp_bits);
        let period = f64::from(ctx.limits.timestamp_period) * 1e-9;
        let mut per_stage = Vec::with_capacity(stages);
        for index in 0..stages {
            let delta = ticks[2 * index + 1].wrapping_sub(ticks[2 * index]) & mask;
            per_stage.push(delta as f64 * period);
        }
        Ok(Some(per_stage))
    }

    pub(crate) fn stage_count(&self) -> usize {
        self.resources.stages.len()
    }

    pub(crate) fn new(
        device: &Device,
        scratch: Option<Shape>,
        stages: Vec<Dispatch>,
    ) -> Result<Self> {
        validate_dispatches(&device.0, &stages)?;
        Ok(Self {
            resources: Arc::new(Resources::new(&device.0, scratch, stages)?),
            previous: Mutex::new(None),
        })
    }

    pub(crate) fn wait(&self) -> Result<()> {
        if let Some(flight) = &*self.previous.lock().expect("plan mutex poisoned") {
            flight.wait()?;
        }
        Ok(())
    }

    pub(crate) fn submit(
        &self,
        input: &Tensor,
        target: Option<&Tensor>,
        output: &mut Tensor,
        stages: Range<usize>,
        dynamic: [u32; 10],
    ) -> Result<Submission> {
        let context = &self.resources.commands.context;
        input.on(context)?;
        output.on(context)?;
        if let Some(target) = target {
            target.on(context)?;
            target.input_ready()?;
        }
        let mut previous = self.previous.lock().expect("plan mutex poisoned");
        if let Some(flight) = &*previous {
            flight.require_complete()?;
        }
        input.input_ready()?;
        output.output_available()?;
        self.resources.bind(
            &input.buffer,
            target.map(|t| t.buffer.as_ref()),
            &output.buffer,
            stages.clone(),
        );
        self.resources.record(
            &self.resources.commands,
            stages,
            dynamic,
            1,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        )?;
        let value = context.submit(self.resources.commands.cmd)?;
        context.metrics.compute.fetch_add(1, Relaxed);
        let flight = Arc::new(Flight {
            context: context.clone(),
            value,
            keepalive: Mutex::new(Some(KeepAlive::Compute(Compute {
                resources: self.resources.clone(),
                _input: input.buffer.clone(),
                _target: target.map(|t| t.buffer.clone()),
                _output: output.buffer.clone(),
            }))),
        });
        *previous = Some(flight.clone());
        output.state = State::Produced(flight.clone());
        Ok(Submission(flight))
    }
}

fn validate_dispatches(context: &Context, stages: &[Dispatch]) -> Result<()> {
    let limits = context.limits.max_compute_work_group_count;
    if stages.iter().any(|stage| {
        let [x, y] = stage.groups();
        x > limits[0] || y > limits[1]
    }) {
        return Err(Error::ResourceLimit(
            "dispatch exceeds maxComputeWorkGroupCount",
        ));
    }
    Ok(())
}

pub(crate) struct Replay {
    held: Compute,
    previous: Option<Submission>,
    dynamic: [u32; 10],
    tail: u32,
}

impl Replay {
    pub(crate) fn new(
        input: &Tensor,
        target: &Tensor,
        output: &Tensor,
        stages: Vec<Dispatch>,
        dynamic: [u32; 10],
        block: u32,
    ) -> Result<Self> {
        let context = &input.buffer.context;
        validate_dispatches(context, &stages)?;
        let mut resources = Resources::new(context, None, stages)?;
        resources.tail = Some(Commands::new(context)?);
        let range = 0..resources.stages.len();
        resources.bind(
            &input.buffer,
            Some(&target.buffer),
            &output.buffer,
            range.clone(),
        );
        resources.record(
            &resources.commands,
            range,
            dynamic,
            block,
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE,
        )?;
        Ok(Self {
            held: Compute {
                resources: Arc::new(resources),
                _input: input.buffer.clone(),
                _target: Some(target.buffer.clone()),
                _output: output.buffer.clone(),
            },
            previous: None,
            dynamic,
            tail: 0,
        })
    }

    pub(crate) fn require_complete(&self) -> Result<()> {
        if let Some(previous) = &self.previous {
            previous.0.require_complete()?;
        }
        Ok(())
    }

    pub(crate) fn wait(&self) -> Result<()> {
        if let Some(previous) = &self.previous {
            previous.wait()?;
        }
        Ok(())
    }

    pub(crate) fn prepare_tail(&mut self, tail: u32) -> Result<()> {
        self.require_complete()?;
        if tail != 0 && tail != self.tail {
            let resources = &self.held.resources;
            self.tail = 0;
            resources.record(
                resources.tail.as_ref().expect("tail command buffer"),
                0..resources.stages.len(),
                self.dynamic,
                tail,
                vk::CommandBufferUsageFlags::empty(),
            )?;
            self.tail = tail;
        }
        Ok(())
    }

    pub(crate) fn submit<const N: usize>(&mut self, full: usize, tail: u32) -> Result<Submission> {
        self.require_complete()?;
        if tail != 0 && tail != self.tail {
            return Err(Error::InvalidTraining("resident tail is not prepared"));
        }
        let resources = &self.held.resources;
        let context = &resources.commands.context;
        let block = vk::CommandBufferSubmitInfo::default().command_buffer(resources.commands.cmd);
        let mut blocks = [block; N];
        if tail != 0 {
            blocks[full].command_buffer = resources.tail.as_ref().expect("tail command buffer").cmd;
        }
        let value = context.submit_replayed(&blocks, full + usize::from(tail != 0))?;
        let submission = Submission(Arc::new(Flight {
            context: Arc::clone(context),
            value,
            keepalive: Mutex::new(Some(KeepAlive::Compute(self.held.clone()))),
        }));
        self.previous = Some(Submission(Arc::clone(&submission.0)));
        Ok(submission)
    }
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
        for shape in [input, output] {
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
        Ok(Self {
            work: Work::new(device, scratch, stages)?,
            input,
            output,
        })
    }

    /// The fixed input shape the plan accepts.
    pub fn input_shape(&self) -> Shape {
        self.input
    }

    /// The fixed output shape the plan writes.
    pub fn output_shape(&self) -> Shape {
        self.output
    }

    /// Record and submit one pass. `input` must match [`Self::input_shape`] and
    /// `output` [`Self::output_shape`], both on the plan's device. The returned
    /// submission owns the completion; the output is valid after [`Submission::wait`].
    pub fn submit(&self, input: &Tensor, output: &mut Tensor) -> Result<Submission> {
        let context = &self.work.resources.commands.context;
        input.on(context)?;
        output.on(context)?;
        if input.shape() != self.input || output.shape() != self.output {
            return Err(Error::Shape(
                "input and output must match the compiled plan",
            ));
        }
        self.work.submit(
            input,
            None,
            output,
            0..self.work.resources.stages.len(),
            [0; 10],
        )
    }
}

/// Resources that must outlive a submission until the timeline proves it landed.
#[derive(Clone)]
struct Compute {
    resources: Arc<Resources>,
    _input: Arc<Buffer>,
    _target: Option<Arc<Buffer>>,
    _output: Arc<Buffer>,
}

#[derive(Clone)]
enum KeepAlive {
    /// Held only to keep the plan's resources and buffers alive until completion.
    #[allow(dead_code)]
    Compute(Compute),
    /// M7 SYNC-07a: a transfer's buffers stay alive until the copy lands.
    Transfer {
        _source: Arc<Buffer>,
        _destination: Arc<Buffer>,
    },
}

pub(crate) struct Flight {
    context: Arc<Context>,
    value: u64,
    keepalive: Mutex<Option<KeepAlive>>,
}

impl Flight {
    /// Ticket for a copy submitted on the shared timeline (M7 SYNC-07a).
    pub(crate) fn for_transfer(
        context: &Arc<Context>,
        value: u64,
        source: Arc<Buffer>,
        destination: Arc<Buffer>,
    ) -> Arc<Self> {
        Arc::new(Self {
            context: Arc::clone(context),
            value,
            keepalive: Mutex::new(Some(KeepAlive::Transfer {
                _source: source,
                _destination: destination,
            })),
        })
    }

    pub(crate) fn require_complete(&self) -> Result<()> {
        let mut held = match self.keepalive.try_lock() {
            Ok(held) => held,
            Err(TryLockError::WouldBlock) => return Err(Error::Busy),
            Err(TryLockError::Poisoned(_)) => panic!("completion mutex poisoned"),
        };
        if held.is_some() && !self.context.complete(self.value)? {
            return Err(Error::Busy);
        }
        *held = None;
        Ok(())
    }

    pub(crate) fn wait(&self) -> Result<()> {
        let mut held = self.keepalive.lock().expect("completion mutex poisoned");
        if held.is_some() {
            self.context.wait(self.value)?;
            *held = None;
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

/// A handle to one pending or completed queue submission. Waiting is idempotent;
/// dropping it does not cancel the work.
pub struct Submission(pub(crate) Arc<Flight>);

impl Submission {
    /// Block the host until the submission has completed on the queue.
    pub fn wait(&self) -> Result<()> {
        self.0.wait()
    }

    /// The shared-timeline value this submission signals; reaching it proves completion.
    pub(crate) fn value(&self) -> u64 {
        self.0.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Batch, DeviceOptions, Mlp, ResidentTraining, TrainingModel, TrainingPlan};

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

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn resident_early_ticket_drop_keeps_pending_window_and_blocks_reuse() {
        let device = hardware();
        let plan =
            TrainingPlan::new(&device, TrainingModel::Mlp, 1, 1, 1, 1, &[1., 0., 1., 0.]).unwrap();
        let state = plan.state().unwrap();
        let input = device.upload([1, 1], &[1.]).unwrap();
        let target = device.upload([1, 1], &[1.]).unwrap();
        let mut run = ResidentTraining::bind(&device, &state, &input, &target, 0..1, 0.01).unwrap();
        run.prepare_steps(33).unwrap();
        let gate = QueueGate::close(&device.0);
        let before = device.counters();
        drop(run.submit_steps(33).unwrap());
        assert!(matches!(run.submit_steps(33), Err(Error::Busy)));
        assert!(matches!(run.prepare_steps(34), Err(Error::Busy)));
        assert_eq!(device.counters().host_waits, before.host_waits);
        drop(gate);
        assert_eq!(run.status().unwrap().accepted_steps, 33);
        run.prepare_steps(34).unwrap();
        run.submit_steps(34).unwrap().wait().unwrap();
        assert_eq!(run.status().unwrap().accepted_steps, 67);
        assert_eq!(device.validation_errors(), 0);
    }

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn training_pending_step_retains_parameters_and_targets() {
        let device = hardware();
        let mut plan =
            TrainingPlan::new(&device, TrainingModel::Mlp, 1, 1, 1, 1, &[1., 0., 1., 0.]).unwrap();
        let input = device.upload([1, 1], &[1.]).unwrap();
        let target = device.upload([1, 1], &[3.]).unwrap();
        let mut loss = device.empty([1]).unwrap();
        let mut prediction = device.empty([1, 1]).unwrap();
        let batch = Batch {
            start: 0,
            stride: 1,
            valid: 1,
        };
        let gate = QueueGate::close(&device.0);
        drop(plan.step(&input, &target, batch, 0.125, &mut loss).unwrap());
        assert!(matches!(
            plan.step(&input, &target, batch, 0.125, &mut loss),
            Err(Error::Busy)
        ));
        assert!(matches!(
            plan.predict(&input, 0, 1, &mut prediction),
            Err(Error::Busy)
        ));
        drop(target);
        drop(gate);
        assert_eq!(loss.download().unwrap(), [4.]);
        drop(plan.predict(&input, 0, 1, &mut prediction).unwrap());
        drop(input);
        drop(plan);
        assert_eq!(prediction.download().unwrap(), [3.5]);
        assert_eq!(device.validation_errors(), 0);
    }
}
