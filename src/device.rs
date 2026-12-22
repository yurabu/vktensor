use crate::{Error, Result};
use ash::{Entry, vk};
use std::{
    ffi::{CStr, c_void},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

pub(crate) const TILE: u32 = 8;

#[derive(Debug, Default)]
pub struct DeviceOptions {
    /// Index in the loader's physical device enumeration. By default prefer a discrete GPU.
    pub device_index: Option<usize>,
    /// Allow a software device for debugging. The default requires a physical GPU.
    pub allow_software: bool,
    /// Require the Khronos validation layer and enable synchronization validation.
    pub validation: bool,
}

/// Metadata for the selected device and driver.
#[derive(Debug)]
pub struct DeviceInfo {
    /// Device name as reported by the driver.
    pub name: String,
    /// Vulkan physical device type.
    pub device_type: vk::PhysicalDeviceType,
    /// Driver name as reported by the driver.
    pub driver_name: String,
    /// Driver version info as reported by the driver.
    pub driver_info: String,
    /// Vulkan API version supported by the device.
    pub api_version: u32,
    /// Device features enabled by this library.
    pub enabled_features: &'static [&'static str],
    /// Whether synchronization validation was enabled (requires `validation`).
    pub synchronization_validation: bool,
}

/// Cumulative usage counters for one device, since creation.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Compute batches submitted to the queue (one per recorded block for replay).
    pub compute_submissions: u64,
    /// Transfer submissions (upload/download copies), reported separately from compute.
    pub transfer_submissions: u64,
    /// Vulkan device memory allocations issued.
    pub device_memory_allocations: u64,
    /// Compute pipelines created.
    pub pipeline_creations: u64,
    /// Bytes copied host-to-device through staging.
    pub uploaded_tensor_bytes: u64,
    /// Bytes copied device-to-host through staging.
    pub downloaded_tensor_bytes: u64,
    /// Host wait calls on the shared queue timeline, including transfer waits.
    pub host_waits: u64,
    /// Host time spent in timeline wait calls, in nanoseconds.
    pub host_wait_ns: u64,
    /// Non-blocking completion polls (`vkGetSemaphoreCounterValue`).
    pub completion_polls: u64,
    /// Command buffers recorded (successful `vkEndCommandBuffer`).
    pub command_recordings: u64,
    /// Descriptor bindings written through `vkUpdateDescriptorSets`.
    pub descriptor_writes: u64,
    /// Bytes passed to `vkCmdPushConstants`, separate from tensor transfers.
    pub push_constant_bytes: u64,
    /// Host waits recorded between kernels (always zero in this library).
    pub host_waits_between_kernels: u64,
    /// Device-wide idle calls (always zero in this library).
    pub device_idle_calls: u64,
}

#[derive(Default)]
pub(crate) struct Metrics {
    pub compute: AtomicU64,
    pub transfers: AtomicU64,
    pub allocations: AtomicU64,
    pub pipelines: AtomicU64,
    pub uploaded: AtomicU64,
    pub downloaded: AtomicU64,
    pub host_waits: AtomicU64,
    pub host_wait_ns: AtomicU64,
    pub completion_polls: AtomicU64,
    pub command_recordings: AtomicU64,
    pub descriptor_writes: AtomicU64,
    pub push_constant_bytes: AtomicU64,
}

#[derive(Default)]
struct Allocations {
    count: u32,
    bytes: u64,
    peak: u64,
}

#[derive(Clone)]
/// A handle to one Vulkan compute device and its shared timeline. Cloneable; all
/// clones submit on and wait on the same queue.
pub struct Device(pub(crate) Arc<Context>);

struct Instance {
    _entry: Entry,
    raw: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_errors: Box<AtomicU64>,
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe {
            if let Some((debug, messenger)) = &self.debug {
                debug.destroy_debug_utils_messenger(*messenger, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn validation_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    unsafe {
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            (*user.cast::<AtomicU64>()).fetch_add(1, Relaxed);
        }
        if !data.is_null() && !(*data).p_message.is_null() {
            eprintln!(
                "Vulkan validation {severity:?}: {}",
                CStr::from_ptr((*data).p_message).to_string_lossy()
            );
        }
    }
    vk::FALSE
}

pub(crate) struct Context {
    pub raw: ash::Device,
    instance: Instance,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    pub max_allocation_size: u64,
    pub max_buffer_size: u64,
    live_allocations: Mutex<Allocations>,
    pub family: u32,
    pub timestamp_bits: u32,
    pub timeline: vk::Semaphore,
    queue: vk::Queue,
    submitted: Mutex<u64>,
    info: DeviceInfo,
    pub metrics: Metrics,
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            self.raw.destroy_semaphore(self.timeline, None);
            self.raw.destroy_device(None);
        }
    }
}

impl Device {
    /// Select an eligible device and create the Vulkan instance and device.
    /// Prefers a discrete GPU over an integrated one; see [`DeviceOptions`].
    pub fn new(options: DeviceOptions) -> Result<Self> {
        let entry = unsafe { Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
        let version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| Error::vulkan("query loader version", e))?
            .unwrap_or(vk::API_VERSION_1_0);
        if version < vk::API_VERSION_1_3 {
            return Err(Error::Unsupported(
                "Vulkan loader 1.3 or newer is required".into(),
            ));
        }
        let mut validation_errors = Box::new(AtomicU64::new(0));
        let layer = c"VK_LAYER_KHRONOS_validation";
        let layers = [layer.as_ptr()];
        let extensions = [
            ash::ext::debug_utils::NAME.as_ptr(),
            ash::ext::validation_features::NAME.as_ptr(),
        ];
        let enabled = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled);
        let mut callback = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(validation_message))
            .user_data((&mut *validation_errors as *mut AtomicU64).cast());
        let app = vk::ApplicationInfo::default()
            .application_name(c"vktensor")
            .api_version(vk::API_VERSION_1_3);
        let mut create = vk::InstanceCreateInfo::default().application_info(&app);
        if options.validation {
            let available = unsafe { entry.enumerate_instance_layer_properties() }
                .map_err(|e| Error::vulkan("enumerate instance layers", e))?;
            if !available
                .iter()
                .any(|p| p.layer_name_as_c_str() == Ok(layer))
            {
                return Err(Error::Unsupported(
                    "VK_LAYER_KHRONOS_validation is not installed".into(),
                ));
            }
            create = create
                .enabled_layer_names(&layers)
                .enabled_extension_names(&extensions)
                .push_next(&mut validation)
                .push_next(&mut callback);
        }
        let raw = unsafe { entry.create_instance(&create, None) }
            .map_err(|e| Error::vulkan("create Vulkan instance", e))?;
        let mut instance = Instance {
            _entry: entry,
            raw,
            debug: None,
            validation_errors,
        };
        if options.validation {
            callback.p_next = std::ptr::null();
            let debug = ash::ext::debug_utils::Instance::new(&instance._entry, &instance.raw);
            let messenger = unsafe { debug.create_debug_utils_messenger(&callback, None) }
                .map_err(|e| Error::vulkan("create debug messenger", e))?;
            instance.debug = Some((debug, messenger));
        }
        let vk_instance = &instance.raw;
        let devices = unsafe { vk_instance.enumerate_physical_devices() }
            .map_err(|e| Error::vulkan("enumerate physical devices", e))?;
        let mut candidates = Vec::new();
        for (index, physical) in devices.into_iter().enumerate() {
            if options
                .device_index
                .is_some_and(|selected| selected != index)
            {
                continue;
            }
            let props = unsafe { vk_instance.get_physical_device_properties(physical) };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU
                | vk::PhysicalDeviceType::CPU
                | vk::PhysicalDeviceType::OTHER
                    if options.allow_software =>
                {
                    1
                }
                _ => continue,
            };
            let limits = props.limits;
            if props.api_version < vk::API_VERSION_1_3
                || limits.max_compute_work_group_size[0] < TILE
                || limits.max_compute_work_group_size[1] < TILE
                || limits.max_compute_work_group_invocations < TILE * TILE
                || limits.max_per_stage_descriptor_storage_buffers < 4
                || limits.max_descriptor_set_storage_buffers < 4
                || limits.max_push_constants_size < 12
            {
                continue;
            }
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            unsafe {
                vk_instance.get_physical_device_features2(
                    physical,
                    &mut vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut v12)
                        .push_next(&mut v13),
                )
            };
            if v12.timeline_semaphore == vk::FALSE || v13.synchronization2 == vk::FALSE {
                continue;
            }
            let families =
                unsafe { vk_instance.get_physical_device_queue_family_properties(physical) };
            if let Some(family) = families
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                candidates.push((
                    score,
                    index,
                    physical,
                    props,
                    family as u32,
                    families[family].timestamp_valid_bits,
                ));
            }
        }
        let (_, _, physical, props, family, timestamp_bits) = candidates.into_iter()
            .max_by_key(|&(score, index, ..)| (score, std::cmp::Reverse(index)))
            .ok_or_else(|| Error::Unsupported(format!(
                "no eligible GPU (selected index {:?}); require Vulkan 1.3, a compute queue, timeline semaphores, synchronization2 and M1 kernel limits",
                options.device_index
            )))?;
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut maintenance = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut maintenance4 = vk::PhysicalDeviceMaintenance4Properties::default();
        unsafe {
            vk_instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default()
                    .push_next(&mut driver)
                    .push_next(&mut maintenance)
                    .push_next(&mut maintenance4),
            )
        };
        let name = |s: &[std::ffi::c_char]| {
            CStr::from_bytes_until_nul(unsafe {
                std::slice::from_raw_parts(s.as_ptr().cast(), s.len())
            })
            .map_or_else(
                |_| String::from("<unreported>"),
                |s| s.to_string_lossy().into_owned(),
            )
        };
        let info = DeviceInfo {
            name: name(&props.device_name),
            device_type: props.device_type,
            driver_name: name(&driver.driver_name),
            driver_info: name(&driver.driver_info),
            api_version: props.api_version,
            enabled_features: &["timelineSemaphore", "synchronization2"],
            synchronization_validation: options.validation,
        };
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut v12)
            .push_next(&mut v13);
        let raw = unsafe { vk_instance.create_device(physical, &create, None) }
            .map_err(|e| Error::vulkan("create Vulkan device", e))?;
        let queue = unsafe { raw.get_device_queue(family, 0) };
        let memory = unsafe { vk_instance.get_physical_device_memory_properties(physical) };
        let mut context = Context {
            raw,
            instance,
            memory,
            limits: props.limits,
            max_allocation_size: maintenance.max_memory_allocation_size,
            max_buffer_size: maintenance4.max_buffer_size,
            live_allocations: Mutex::new(Allocations::default()),
            family,
            timestamp_bits,
            timeline: vk::Semaphore::null(),
            queue,
            submitted: Mutex::new(0),
            info,
            metrics: Metrics::default(),
        };
        let mut timeline =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        context.timeline = unsafe {
            context.raw.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                None,
            )
        }
        .map_err(|e| Error::vulkan("create timeline semaphore", e))?;
        Ok(Self(Arc::new(context)))
    }

    /// Metadata for the selected device and driver.
    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    /// Vulkan validation errors observed since creation (zero unless `validation`).
    pub fn validation_errors(&self) -> u64 {
        self.0.instance.validation_errors.load(Relaxed)
    }

    /// A snapshot of the cumulative usage counters.
    pub fn counters(&self) -> Counters {
        let m = &self.0.metrics;
        Counters {
            compute_submissions: m.compute.load(Relaxed),
            transfer_submissions: m.transfers.load(Relaxed),
            device_memory_allocations: m.allocations.load(Relaxed),
            pipeline_creations: m.pipelines.load(Relaxed),
            uploaded_tensor_bytes: m.uploaded.load(Relaxed),
            downloaded_tensor_bytes: m.downloaded.load(Relaxed),
            host_waits: m.host_waits.load(Relaxed),
            host_wait_ns: m.host_wait_ns.load(Relaxed),
            completion_polls: m.completion_polls.load(Relaxed),
            command_recordings: m.command_recordings.load(Relaxed),
            descriptor_writes: m.descriptor_writes.load(Relaxed),
            push_constant_bytes: m.push_constant_bytes.load(Relaxed),
            // Neither device-wide idle nor waits between kernels are used.
            host_waits_between_kernels: 0,
            device_idle_calls: 0,
        }
    }

    /// Peak bytes in live Vulkan memory allocations, including staging buffers
    /// (not driver-internal memory). Reset applies to all clones of this device.
    pub fn peak_allocated_bytes(&self, reset: bool) -> u64 {
        let mut allocations = self
            .0
            .live_allocations
            .lock()
            .expect("allocation mutex poisoned");
        let peak = allocations.peak;
        if reset {
            allocations.peak = allocations.bytes;
        }
        peak
    }
}

impl Context {
    pub fn allocate(&self, info: &vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory> {
        let mut live = self
            .live_allocations
            .lock()
            .expect("allocation mutex poisoned");
        if live.count >= self.limits.max_memory_allocation_count {
            return Err(Error::ResourceLimit("maxMemoryAllocationCount reached"));
        }
        let bytes = live
            .bytes
            .checked_add(info.allocation_size)
            .ok_or(Error::ResourceLimit(
                "live Vulkan allocation bytes overflow",
            ))?;
        let memory = unsafe { self.raw.allocate_memory(info, None) }
            .map_err(|e| Error::vulkan("allocate Vulkan memory", e))?;
        live.count += 1;
        live.bytes = bytes;
        live.peak = live.peak.max(bytes);
        self.metrics.allocations.fetch_add(1, Relaxed);
        Ok(memory)
    }

    pub fn free(&self, memory: vk::DeviceMemory, bytes: u64) {
        let mut live = self
            .live_allocations
            .lock()
            .expect("allocation mutex poisoned");
        unsafe { self.raw.free_memory(memory, None) };
        live.count -= 1;
        live.bytes -= bytes;
    }

    pub fn submit(&self, cmd: vk::CommandBuffer) -> Result<u64> {
        self.enqueue(
            &[vk::CommandBufferSubmitInfo::default().command_buffer(cmd)],
            &[],
        )
    }

    pub(crate) fn enqueue(
        &self,
        cmds: &[vk::CommandBufferSubmitInfo<'_>],
        waits: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<u64> {
        self.enqueue_batches(&mut [vk::SubmitInfo2::default()
            .command_buffer_infos(cmds)
            .wait_semaphore_infos(waits)])
    }

    fn enqueue_batches(&self, batches: &mut [vk::SubmitInfo2<'_>]) -> Result<u64> {
        let mut submitted = self.submitted.lock().expect("queue mutex poisoned");
        let value = submitted
            .checked_add(1)
            .ok_or(Error::ResourceLimit("timeline semaphore exhausted"))?;
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let last = batches.last_mut().expect("nonempty submission");
        last.p_signal_semaphore_infos = signals.as_ptr();
        last.signal_semaphore_info_count = 1;
        let result = unsafe {
            self.raw
                .queue_submit2(self.queue, batches, vk::Fence::null())
        };
        let last = batches.last_mut().expect("nonempty submission");
        last.p_signal_semaphore_infos = std::ptr::null();
        last.signal_semaphore_info_count = 0;
        result.map_err(|e| Error::submission("submit Vulkan commands", e))?;
        *submitted = value;
        Ok(value)
    }

    pub(crate) fn submit_replayed<const N: usize>(
        &self,
        blocks: &[vk::CommandBufferSubmitInfo<'_>; N],
        count: usize,
    ) -> Result<u64> {
        // One queue call makes enqueue all-or-error; each batch is a bounded block.
        let mut batches = std::array::from_fn::<_, N, _>(|i| {
            vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(&blocks[i]))
        });
        let value = self.enqueue_batches(&mut batches[..count])?;
        self.metrics.compute.fetch_add(count as u64, Relaxed);
        Ok(value)
    }

    pub fn complete(&self, value: u64) -> Result<bool> {
        self.metrics.completion_polls.fetch_add(1, Relaxed);
        unsafe { self.raw.get_semaphore_counter_value(self.timeline) }
            .map(|done| done >= value)
            .map_err(|e| Error::submission("query timeline semaphore", e))
    }

    pub fn wait(&self, value: u64) -> Result<()> {
        self.metrics.host_waits.fetch_add(1, Relaxed);
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&self.timeline))
            .values(std::slice::from_ref(&value));
        let start = Instant::now();
        let result = unsafe { self.raw.wait_semaphores(&wait, u64::MAX) };
        self.metrics.host_wait_ns.fetch_add(
            start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            Relaxed,
        );
        result.map_err(|e| Error::submission("wait for timeline semaphore", e))
    }

    pub fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        src: (vk::PipelineStageFlags2, vk::AccessFlags2),
        dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1);
        unsafe {
            self.raw.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier]),
            )
        };
    }
}

pub(crate) struct Commands {
    pub context: Arc<Context>,
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
}

impl Commands {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let create = vk::CommandPoolCreateInfo::default()
            .queue_family_index(context.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { context.raw.create_command_pool(&create, None) }
            .map_err(|e| Error::vulkan("create command pool", e))?;
        let mut commands = Self {
            context: Arc::clone(context),
            pool,
            cmd: vk::CommandBuffer::null(),
        };
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        commands.cmd = unsafe { context.raw.allocate_command_buffers(&allocate) }
            .map_err(|e| Error::vulkan("allocate command buffer", e))?[0];
        Ok(commands)
    }

    pub fn begin(&self) -> Result<()> {
        self.begin_with(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
    }

    pub(crate) fn begin_with(&self, flags: vk::CommandBufferUsageFlags) -> Result<()> {
        let info = vk::CommandBufferBeginInfo::default().flags(flags);
        unsafe { self.context.raw.begin_command_buffer(self.cmd, &info) }
            .map_err(|e| Error::submission("begin command buffer", e))
    }

    pub fn end(&self) -> Result<()> {
        let result = unsafe { self.context.raw.end_command_buffer(self.cmd) };
        if result.is_ok() {
            self.context
                .metrics
                .command_recordings
                .fetch_add(1, Relaxed);
        }
        result.map_err(|e| Error::submission("end command buffer", e))
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        unsafe { self.context.raw.destroy_command_pool(self.pool, None) };
    }
}
