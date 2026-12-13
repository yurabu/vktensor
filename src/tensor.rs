use crate::{
    Device, Error, Result,
    device::{Commands, Context},
    plan::Flight,
};
use ash::vk;
use std::{
    ffi::c_void,
    ptr,
    sync::{Arc, atomic::Ordering::Relaxed},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape([usize; 2]);

impl Shape {
    pub fn new(dims: &[usize]) -> Result<Self> {
        let shape = match *dims {
            [n] if n != 0 => Self([n, 0]),
            [rows, cols] if rows != 0 && cols != 0 => Self([rows, cols]),
            _ => return Err(Error::Shape("expected one or two positive dimensions")),
        };
        let count = shape.0[0]
            .checked_mul(shape.0[1].max(1))
            .ok_or(Error::ResourceLimit("element count overflows"))?;
        if u32::try_from(count).is_err() || count > isize::MAX as usize / size_of::<f32>() {
            return Err(Error::ResourceLimit(
                "tensor exceeds index or address limits",
            ));
        }
        Ok(shape)
    }

    pub fn len(self) -> usize {
        self.0[0] * self.0[1].max(1)
    }

    pub fn is_empty(self) -> bool {
        false
    }

    pub(crate) fn bytes(self) -> u64 {
        self.len() as u64 * size_of::<f32>() as u64
    }

    pub(crate) fn matrix(self) -> Result<(usize, usize)> {
        match self.0 {
            [rows, cols] if cols != 0 => Ok((rows, cols)),
            _ => Err(Error::Shape("expected a rank-2 matrix")),
        }
    }
}

impl AsRef<[usize]> for Shape {
    fn as_ref(&self) -> &[usize] {
        &self.0[..if self.0[1] == 0 { 1 } else { 2 }]
    }
}

pub(crate) const ALL_GPU_ACCESS: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::ALL_COMMANDS,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
    ),
);

pub(crate) struct Buffer {
    pub context: Arc<Context>,
    pub raw: vk::Buffer,
    pub bytes: u64,
    memory: vk::DeviceMemory,
    allocation_bytes: u64,
    coherent: bool,
}

impl Buffer {
    pub fn storage(context: &Arc<Context>, shape: Shape) -> Result<Arc<Self>> {
        if shape.bytes() > u64::from(context.limits.max_storage_buffer_range) {
            return Err(Error::ResourceLimit("tensor exceeds maxStorageBufferRange"));
        }
        Ok(Arc::new(Self::new(
            context,
            shape.bytes(),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?))
    }

    fn new(
        context: &Arc<Context>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        if bytes > context.max_buffer_size || bytes > context.max_allocation_size {
            return Err(Error::ResourceLimit(
                "requested buffer exceeds Vulkan buffer or allocation limits",
            ));
        }
        let create = vk::BufferCreateInfo::default().size(bytes).usage(usage);
        let raw = unsafe { context.raw.create_buffer(&create, None) }
            .map_err(|e| Error::vulkan("create tensor or staging buffer", e))?;
        let mut buffer = Self {
            context: Arc::clone(context),
            raw,
            bytes,
            memory: vk::DeviceMemory::null(),
            allocation_bytes: 0,
            coherent: false,
        };
        let needs = unsafe { context.raw.get_buffer_memory_requirements(raw) };
        if needs.size > context.max_allocation_size {
            return Err(Error::ResourceLimit(
                "buffer exceeds maxMemoryAllocationSize",
            ));
        }
        let (index, kind) = context
            .memory
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                needs.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(required)
            })
            .max_by_key(|(_, t)| t.property_flags.contains(preferred))
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "no compatible Vulkan memory type with {required:?}"
                ))
            })?;
        buffer.coherent = kind
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index as u32);
        buffer.memory = context.allocate(&allocate)?;
        buffer.allocation_bytes = needs.size;
        unsafe { context.raw.bind_buffer_memory(raw, buffer.memory, 0) }
            .map_err(|e| Error::vulkan("bind buffer memory", e))?;
        Ok(buffer)
    }

    fn staging(context: &Arc<Context>, bytes: u64, usage: vk::BufferUsageFlags) -> Result<Self> {
        Self::new(
            context,
            bytes,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    fn map(&self) -> Result<Mapping<'_>> {
        let data = unsafe {
            self.context
                .raw
                .map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| Error::vulkan("map staging memory", e))?;
        Ok(Mapping { buffer: self, data })
    }

    pub fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.raw)
            .range(self.bytes)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { self.context.raw.destroy_buffer(self.raw, None) };
        if self.memory != vk::DeviceMemory::null() {
            self.context.free(self.memory, self.allocation_bytes);
        }
    }
}

struct Mapping<'a> {
    buffer: &'a Buffer,
    data: *mut c_void,
}

impl Mapping<'_> {
    fn sync(&self, upload: bool) -> Result<()> {
        if self.buffer.coherent {
            return Ok(());
        }
        let raw = &self.buffer.context.raw;
        let range = [vk::MappedMemoryRange::default()
            .memory(self.buffer.memory)
            .size(vk::WHOLE_SIZE)];
        if upload {
            unsafe { raw.flush_mapped_memory_ranges(&range) }
                .map_err(|e| Error::vulkan("flush staging memory", e))
        } else {
            unsafe { raw.invalidate_mapped_memory_ranges(&range) }
                .map_err(|e| Error::vulkan("invalidate staging memory", e))
        }
    }
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        unsafe { self.buffer.context.raw.unmap_memory(self.buffer.memory) };
    }
}

fn copy(src: &Arc<Buffer>, dst: &Arc<Buffer>, download: bool) -> Result<()> {
    copy_region(src, dst, download, 0, src.bytes)
}

fn copy_region(
    src: &Arc<Buffer>,
    dst: &Arc<Buffer>,
    download: bool,
    src_offset: u64,
    bytes: u64,
) -> Result<()> {
    let context = &src.context;
    let commands = Commands::new(context)?;
    commands.begin()?;
    let cmd = commands.cmd;
    context.barrier(
        cmd,
        ALL_GPU_ACCESS,
        (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
        ),
    );
    unsafe {
        context.raw.cmd_copy_buffer(
            cmd,
            src.raw,
            dst.raw,
            &[vk::BufferCopy::default().src_offset(src_offset).size(bytes)],
        )
    };
    if download {
        context.barrier(
            cmd,
            (
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
        );
    }
    commands.end()?;
    let value = context.submit(cmd)?;
    let count = if download {
        &context.metrics.downloaded
    } else {
        &context.metrics.uploaded
    };
    count.fetch_add(bytes, Relaxed);
    let result = context.wait(value);
    if let Err(error) = &result
        && !matches!(error, Error::DeviceLost)
    {
        // A failed wait is not evidence that the queue has stopped using these handles.
        std::mem::forget((commands, src.clone(), dst.clone()));
    }
    result
}

pub struct Tensor {
    pub(crate) buffer: Arc<Buffer>,
    shape: Shape,
    pub(crate) state: State,
}

pub(crate) enum State {
    Empty,
    Ready,
    Produced(Arc<Flight>),
}

impl Tensor {
    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub(crate) fn on(&self, context: &Arc<Context>) -> Result<()> {
        if !Arc::ptr_eq(&self.buffer.context, context) {
            return Err(Error::DeviceMismatch);
        }
        Ok(())
    }

    pub(crate) fn input_ready(&self) -> Result<()> {
        match &self.state {
            State::Empty => Err(Error::Uninitialized),
            State::Ready => Ok(()),
            State::Produced(flight) => flight.require_complete(),
        }
    }

    pub(crate) fn output_available(&self) -> Result<()> {
        if let State::Produced(flight) = &self.state {
            flight.require_complete()?;
        }
        Ok(())
    }

    pub fn download(&self) -> Result<Vec<f32>> {
        self.download_range(0..self.shape.len())
    }

    pub(crate) fn download_range(&self, range: std::ops::Range<usize>) -> Result<Vec<f32>> {
        if range.is_empty() || range.end > self.shape.len() {
            return Err(Error::Shape(
                "download range must be nonempty and inside the tensor",
            ));
        }
        match &self.state {
            State::Empty => return Err(Error::Uninitialized),
            State::Ready => {}
            State::Produced(flight) => flight.wait()?,
        }
        let bytes = (range.len() * size_of::<f32>()) as u64;
        let staging = Arc::new(Buffer::staging(
            &self.buffer.context,
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
        )?);
        copy_region(
            &self.buffer,
            &staging,
            true,
            (range.start * size_of::<f32>()) as u64,
            bytes,
        )?;
        let mapped = staging.map()?;
        mapped.sync(false)?;
        let mut values = vec![0.0f32; range.len()];
        unsafe {
            ptr::copy_nonoverlapping(mapped.data.cast::<f32>(), values.as_mut_ptr(), values.len())
        };
        Ok(values)
    }
}

impl Device {
    pub fn empty(&self, dims: impl AsRef<[usize]>) -> Result<Tensor> {
        let shape = Shape::new(dims.as_ref())?;
        Ok(Tensor {
            buffer: Buffer::storage(&self.0, shape)?,
            shape,
            state: State::Empty,
        })
    }

    pub fn upload(&self, dims: impl AsRef<[usize]>, values: &[f32]) -> Result<Tensor> {
        let shape = Shape::new(dims.as_ref())?;
        if shape.len() != values.len() {
            return Err(Error::Shape("data length must match tensor element count"));
        }
        let buffer = Buffer::storage(&self.0, shape)?;
        let staging = Arc::new(Buffer::staging(
            &self.0,
            shape.bytes(),
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?);
        {
            let mapped = staging.map()?;
            unsafe {
                ptr::copy_nonoverlapping(values.as_ptr(), mapped.data.cast::<f32>(), values.len())
            };
            mapped.sync(true)?;
        }
        copy(&staging, &buffer, false)?;
        Ok(Tensor {
            buffer,
            shape,
            state: State::Ready,
        })
    }
}
