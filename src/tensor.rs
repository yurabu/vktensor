use crate::{
    Device, Error, Result,
    device::{Commands, Context},
    plan::{Flight, Submission},
};
use ash::vk;
use std::{
    collections::VecDeque,
    ffi::c_void,
    ptr,
    sync::{Arc, atomic::Ordering::Relaxed},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// A validated rank-1 (`[n]`) or rank-2 (`[rows, cols]`) FP32 layout.
/// Both dimensions are positive and the element count fits u32 and address limits.
pub struct Shape([usize; 2]);

impl Shape {
    /// Validate one or two positive dimensions.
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

    /// Element count: `n` for rank 1, `rows * cols` for rank 2.
    pub fn len(self) -> usize {
        self.0[0] * self.0[1].max(1)
    }

    /// Always false: every shape holds at least one element.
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
    fn storage_usage() -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::STORAGE_BUFFER | Staging::usage()
    }

    pub fn storage(context: &Arc<Context>, shape: Shape) -> Result<Arc<Self>> {
        Ok(Arc::new(Self::new(
            context,
            shape.bytes(),
            Self::storage_usage(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?))
    }

    pub(crate) fn storage_bytes(context: &Arc<Context>, shape: Shape) -> Result<usize> {
        let (_, bytes, _) = Self::requirements(
            context,
            shape.bytes(),
            Self::storage_usage(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        Ok(bytes as usize)
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.allocation_bytes as usize
    }

    fn new(
        context: &Arc<Context>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let (mut buffer, size, index) =
            Self::requirements(context, bytes, usage, required, preferred)?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(index);
        buffer.memory = context.allocate(&allocate)?;
        buffer.allocation_bytes = size;
        unsafe { context.raw.bind_buffer_memory(buffer.raw, buffer.memory, 0) }
            .map_err(|e| Error::vulkan("bind buffer memory", e))?;
        Ok(buffer)
    }

    // Query the exact padded allocation without allocating or binding memory.
    fn requirements(
        context: &Arc<Context>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<(Self, u64, u32)> {
        if usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            && bytes > u64::from(context.limits.max_storage_buffer_range)
        {
            return Err(Error::ResourceLimit("tensor exceeds maxStorageBufferRange"));
        }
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
        if usize::try_from(needs.size).is_err() {
            return Err(Error::ResourceLimit(
                "allocation size exceeds address limits",
            ));
        }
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
        Ok((buffer, needs.size, index as u32))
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

fn copy_region(
    commands: &Commands,
    src: &Arc<Buffer>,
    dst: &Arc<Buffer>,
    download: bool,
    src_offset: u64,
    bytes: u64,
) -> Result<Submission> {
    submit_copy(commands, src, dst, download, src_offset, bytes)
}

fn copy(src: &Arc<Buffer>, dst: &Arc<Buffer>, download: bool) -> Result<()> {
    let commands = Commands::new(&src.context)?;
    let ticket = copy_region(&commands, src, dst, download, 0, src.bytes)?;
    ticket.wait()
}

/// Record and submit one copy on the shared timeline. The returned ticket completes
/// when the copy lands; waiting is the caller's choice (M7 SYNC-07a).
fn submit_copy(
    commands: &Commands,
    src: &Arc<Buffer>,
    dst: &Arc<Buffer>,
    download: bool,
    src_offset: u64,
    bytes: u64,
) -> Result<Submission> {
    let context = &src.context;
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
    context.metrics.transfers.fetch_add(1, Relaxed);
    let count = if download {
        &context.metrics.downloaded
    } else {
        &context.metrics.uploaded
    };
    count.fetch_add(bytes, Relaxed);
    // Keep the copy's buffers alive until the timeline proves it landed.
    Ok(Submission(Flight::for_transfer(
        context,
        value,
        src.clone(),
        dst.clone(),
    )))
}

/// A bounded ring of `N` staging slots shared by uploads and readbacks.
///
/// M7 SYNC-07a: `upload_ticket`/`read` submit a copy on the shared timeline and
/// return a completion ticket instead of blocking; a slot may be reused only after
/// its ticket's timeline value is reached. With `N = 1` every ticket is waited
/// before the next transfer, so behavior matches the former synchronous slot.
pub(crate) struct Staging {
    slots: Vec<Slot>,
    in_flight: VecDeque<(u64, usize)>,
}

struct Slot {
    context: Arc<Context>,
    commands: Commands,
    buffer: Arc<Buffer>,
}

impl Slot {
    fn new(context: &Arc<Context>, bytes: u64) -> Result<Self> {
        Ok(Self {
            context: Arc::clone(context),
            commands: Commands::new(context)?,
            buffer: Arc::new(Buffer::staging(context, bytes, Staging::usage())?),
        })
    }

    fn submit_copy(
        &self,
        src: &Arc<Buffer>,
        dst: &Arc<Buffer>,
        download: bool,
        src_offset: u64,
        bytes: u64,
    ) -> Result<Submission> {
        submit_copy(&self.commands, src, dst, download, src_offset, bytes)
    }
}

impl Staging {
    fn usage() -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST
    }

    pub(crate) fn estimate(device: &Device, bytes: u64) -> Result<usize> {
        let (_, size, _) = Buffer::requirements(
            &device.0,
            bytes,
            Self::usage(),
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        Ok(size as usize)
    }

    pub(crate) fn new(device: &Device, bytes: u64) -> Result<Self> {
        Self::with_slots(device, bytes, 1)
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| slot.buffer.allocated_bytes())
            .sum()
    }

    pub(crate) fn with_slots(device: &Device, bytes: u64, slots: usize) -> Result<Self> {
        let slots = if (1..=8).contains(&slots) { slots } else { 1 };
        let slots = (0..slots)
            .map(|_| Slot::new(&device.0, bytes))
            .collect::<Result<_>>()?;
        Ok(Self {
            slots,
            in_flight: VecDeque::new(),
        })
    }
    /// Reclaim a slot whose transfer has completed (non-blocking timeline polls),
    /// else any idle slot, else `Busy` when all `N` copies are in flight.
    fn take_slot(&mut self) -> Result<usize> {
        let mut position = 0;
        while position < self.in_flight.len() {
            let (value, slot) = self.in_flight[position];
            let context = &self.slots[slot].context;
            if context.complete(value)? {
                self.in_flight.remove(position);
                return Ok(slot);
            }
            position += 1;
        }
        for index in 0..self.slots.len() {
            if !self.in_flight.iter().any(|(_, slot)| *slot == index) {
                return Ok(index);
            }
        }
        Err(Error::Busy)
    }

    pub(crate) fn upload(&mut self, dst: &mut Tensor, values: &[f32], labels: bool) -> Result<()> {
        let ticket = self.upload_ticket(dst, values, labels)?;
        let value = ticket.value();
        ticket.wait()?;
        // A successful wait proves the copy landed, so release the reservation:
        // the next take_slot can reuse this slot without a redundant poll.
        self.in_flight.retain(|(v, _)| *v != value);
        Ok(())
    }

    /// Asynchronous variant: the ticket completes on the shared timeline, and queue
    /// ordering makes the destination usable by later submissions without a host wait.
    /// The slot stays reserved until the timeline proves the copy landed.
    pub(crate) fn upload_ticket(
        &mut self,
        dst: &mut Tensor,
        values: &[f32],
        labels: bool,
    ) -> Result<Submission> {
        dst.on(&self.slots[0].context)?;
        dst.output_available()?;
        let bytes = size_of_val(values) as u64;
        if bytes == 0 || bytes > self.slots[0].buffer.bytes || bytes > dst.buffer.bytes {
            return Err(Error::Shape("upload must fit the transfer slot"));
        }
        let slot = self.take_slot()?;
        {
            let mapped = self.slots[slot].buffer.map()?;
            if labels {
                for (i, &label) in values.iter().enumerate() {
                    unsafe { mapped.data.cast::<u32>().add(i).write(label as u32) };
                }
            } else {
                unsafe {
                    ptr::copy_nonoverlapping(
                        values.as_ptr(),
                        mapped.data.cast::<f32>(),
                        values.len(),
                    )
                };
            }
            mapped.sync(true)?;
        }
        dst.state = State::Empty;
        let source = self.slots[slot].buffer.clone();
        let ticket = self.slots[slot].submit_copy(&source, &dst.buffer, false, 0, bytes)?;
        self.in_flight.push_back((ticket.value(), slot));
        dst.state = State::Ready;
        Ok(ticket)
    }

    pub(crate) fn read(&mut self, src: &Tensor, offset: usize, dst: &mut [f32]) -> Result<()> {
        src.on(&self.slots[0].context)?;
        let bytes = size_of_val(dst) as u64;
        if dst.is_empty()
            || bytes > self.slots[0].buffer.bytes
            || offset > src.shape.len()
            || dst.len() > src.shape.len() - offset
        {
            return Err(Error::Shape(
                "readback must fit the transfer slot and tensor",
            ));
        }
        src.wait_ready()?;
        let slot = self.take_slot()?;
        let source = src.buffer.clone();
        let destination = self.slots[slot].buffer.clone();
        let ticket = self.slots[slot].submit_copy(
            &source,
            &destination,
            true,
            (offset * size_of::<f32>()) as u64,
            bytes,
        )?;
        let value = ticket.value();
        self.in_flight.push_back((value, slot));
        // The host reads the slot, so this transfer waits for its ticket; the
        // reservation stays tracked so a failed wait keeps the slot out of use.
        ticket.wait()?;
        let mapped = self.slots[slot].buffer.map()?;
        mapped.sync(false)?;
        unsafe { ptr::copy_nonoverlapping(mapped.data.cast::<f32>(), dst.as_mut_ptr(), dst.len()) };
        // The host has read the slot and the copy has landed, so release the
        // reservation; the next take_slot reuses it without a redundant poll.
        self.in_flight
            .retain(|(v, used)| !(*v == value && *used == slot));
        Ok(())
    }
}

/// A GPU-resident FP32 tensor: a device-local buffer, a [`Shape`] and the
/// submission that last wrote it. Tensors are shared by reference; a tensor
/// from one device cannot be combined with a plan or buffer from another
/// ([`crate::Error::DeviceMismatch`]).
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
    /// The tensor layout.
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

    /// Wait for pending work and copy every element to the host, row-major.
    /// Fails with [`crate::Error::Uninitialized`] for an unwritten tensor.
    pub fn download(&self) -> Result<Vec<f32>> {
        self.download_range(0..self.shape.len())
    }

    fn wait_ready(&self) -> Result<()> {
        match &self.state {
            State::Empty => Err(Error::Uninitialized),
            State::Ready => Ok(()),
            State::Produced(flight) => flight.wait(),
        }
    }

    pub(crate) fn download_range(&self, range: std::ops::Range<usize>) -> Result<Vec<f32>> {
        if range.is_empty() || range.end > self.shape.len() {
            return Err(Error::Shape(
                "download range must be nonempty and inside the tensor",
            ));
        }
        self.wait_ready()?;
        let bytes = (range.len() * size_of::<f32>()) as u64;
        let staging = Arc::new(Buffer::staging(
            &self.buffer.context,
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
        )?);
        let commands = Commands::new(&self.buffer.context)?;
        let ticket = copy_region(
            &commands,
            &self.buffer,
            &staging,
            true,
            (range.start * size_of::<f32>()) as u64,
            bytes,
        )?;
        ticket.wait()?;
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
    /// Allocate an uninitialized device tensor of the given shape.
    /// Use it only as a plan output or after a write completes.
    pub fn empty(&self, dims: impl AsRef<[usize]>) -> Result<Tensor> {
        let shape = Shape::new(dims.as_ref())?;
        Ok(Tensor {
            buffer: Buffer::storage(&self.0, shape)?,
            shape,
            state: State::Empty,
        })
    }

    /// Copy host data to a new device tensor, waiting for the transfer.
    /// `values.len()` must equal the element count of `dims`.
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
