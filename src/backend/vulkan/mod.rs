pub mod shaders;

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Arc;
use std::time::Instant;

use ash::vk;

use crate::backend::common::{
    compute_dft_tables, compute_rope_tables, quantize_matrix_q4, quantize_matrix_q8, QuantMode,
};
use crate::backend::vulkan::shaders::*;
use crate::backend::{Backend, BackendKind, ChunkOutput, ChunkTiming, DeviceInfo};
use crate::error::{Error, Result};
use crate::model::Model;

const EPI_STORE: u32 = 0;
const EPI_SWIGLU: u32 = 1;
const EPI_GLU: u32 = 2;
const EPI_SILU: u32 = 3;
const EPI_RESIDUAL: u32 = 4;
const EPI_FLOAT: u32 = 5;

const MAX_ROWS: usize = 8;
const MAX_SLAB_BYTES: usize = 1024 * 1024 * 1024; // 1 GiB slabs stay within maxStorageBufferRange even for 2B

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
}

fn vendor_name(id: u32) -> &'static str {
    match id {
        0x10DE => "NVIDIA",
        0x1002 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        0x13B5 => "ARM",
        0x10005 => "Mesa",
        _ => "Unknown",
    }
}

fn device_type_label(ty: vk::PhysicalDeviceType) -> &'static str {
    match ty {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "software",
        _ => "other",
    }
}

fn device_type_rank(ty: vk::PhysicalDeviceType) -> u32 {
    match ty {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 3,
        _ => 4,
    }
}

fn vk_err(op: &str, e: vk::Result) -> Error {
    Error::Gpu {
        backend: "vulkan",
        message: format!("{op} failed: {e:?}"),
    }
}

pub fn enumerate_devices() -> Vec<DeviceInfo> {
    let Ok(entry) = (unsafe { ash::Entry::load() }) else {
        return Vec::new();
    };
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    let Ok(instance) = (unsafe { entry.create_instance(&info, None) }) else {
        return Vec::new();
    };
    let Ok(phys_devs) = (unsafe { instance.enumerate_physical_devices() }) else {
        unsafe { instance.destroy_instance(None) };
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, pd) in phys_devs.into_iter().enumerate() {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned() };
        let vram: u64 = mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();
        let api_maj = vk::api_version_major(props.api_version);
        let api_min = vk::api_version_minor(props.api_version);
        out.push(DeviceInfo {
            backend: BackendKind::Vulkan,
            index: idx,
            name,
            vendor: vendor_name(props.vendor_id).into(),
            vram_bytes: vram,
            details: format!("Vulkan {api_maj}.{api_min}, {}", device_type_label(props.device_type)),
        });
    }
    unsafe { instance.destroy_instance(None) };
    out
}

struct VkBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    mapped: *mut u8,
}

unsafe impl Send for VkBuf {}

struct PipelineBundle {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    module: vk::ShaderModule,
}

#[derive(Clone, Copy)]
struct SlabLoc {
    slab: usize,
    byte_off: usize,
}

#[derive(Clone, Copy)]
struct DecMatLoc {
    slab: Option<usize>, // Some(slab) for fp16 (in weights_slabs), None for packed buffer
    w_off_u32: u32,
    s_off_u32: u32,
    epi: u32,
    use_norm: u32,
}

struct DecLayerVk {
    qkv: DecMatLoc,
    self_o: DecMatLoc,
    cross_q: DecMatLoc,
    cross_o: DecMatLoc,
    gate_up: DecMatLoc,
    down: DecMatLoc,
    input_norm: SlabLoc,
    cross_norm: SlabLoc,
    mlp_norm: SlabLoc,
    q_norm: SlabLoc,
    k_norm: SlabLoc,
    cross_q_norm: SlabLoc,
    cache_off_u32: u32,
    ckv_off_u32: u32,
}

pub struct VulkanBackend {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    desc_pool: vk::DescriptorPool,

    model: Arc<Model>,
    quant: QuantMode,
    info: DeviceInfo,

    // Pipelines
    p_mel_frames: PipelineBundle,
    p_mel_stats: PipelineBundle,
    p_sub_conv0: PipelineBundle,
    p_sub_dw: PipelineBundle,
    p_rmsnorm: PipelineBundle,
    p_gemm: PipelineBundle,
    p_qk_norm_rope: PipelineBundle,
    p_attn_enc: PipelineBundle,
    p_dwconv_silu: PipelineBundle,
    p_gemv_q4: PipelineBundle,
    p_gemv_q8: PipelineBundle,
    p_gemv_f16: PipelineBundle,
    p_dec_embed: PipelineBundle,
    p_dec_prep: PipelineBundle,
    p_dec_self_attn: PipelineBundle,
    p_dec_cross_attn: PipelineBundle,
    p_dec_next: PipelineBundle,

    // Weight slabs (<= 1 GiB each) + tensor map
    weight_slabs: Vec<VkBuf>,
    tensor_locs: HashMap<String, SlabLoc>,
    packed_buf: VkBuf,

    // Runtime buffers
    b_audio: VkBuf,
    b_mel: VkBuf,
    b_mel_stats: VkBuf,
    b_mel_cos: VkBuf,
    b_mel_sin: VkBuf,
    b_sub0: VkBuf,
    b_sub1: VkBuf,
    b_sub1p: VkBuf,
    b_sub2: VkBuf,
    b_sub2p: VkBuf,
    b_x: VkBuf,
    b_xn: VkBuf,
    b_h: VkBuf,
    b_qkv: VkBuf,
    b_ah: VkBuf,
    b_g: VkBuf,
    b_g2: VkBuf,
    b_enc: VkBuf,
    b_enc_cos: VkBuf,
    b_enc_sin: VkBuf,
    b_dec_cos: VkBuf,
    b_dec_sin: VkBuf,
    b_cross_kv: VkBuf,
    b_xd: VkBuf,
    b_dqkv: VkBuf,
    b_dah: VkBuf,
    b_dq: VkBuf,
    b_dh: VkBuf,
    b_logits: VkBuf,
    b_cache_k: VkBuf,
    b_cache_v: VkBuf,
    b_tokens: VkBuf,
    b_state: VkBuf,

    dec_layers: Vec<DecLayerVk>,
    dec_head: DecMatLoc,
    dec_embed_loc: SlabLoc,
    dec_final_norm_loc: SlabLoc,

    #[allow(dead_code)]
    max_t3: usize,
    max_audio_samples: usize,
}

unsafe impl Send for VulkanBackend {}

impl VulkanBackend {
    pub fn new(model: Arc<Model>, quant: QuantMode, device_index: Option<usize>) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| Error::BackendUnavailable(format!("Vulkan loader unavailable: {e}")))?;

        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| Error::BackendUnavailable(format!("vkCreateInstance failed: {e:?}")))?;

        let phys_devs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| Error::BackendUnavailable(format!("vkEnumeratePhysicalDevices failed: {e:?}")))?;
        if phys_devs.is_empty() {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::BackendUnavailable("no Vulkan devices found".into()));
        }

        // Select physical device: explicit index or best available (Discrete > Integrated > Virtual > Software)
        let (chosen_idx, phys_dev) = if let Some(idx) = device_index {
            let pd = *phys_devs
                .get(idx)
                .ok_or_else(|| Error::BackendUnavailable(format!("Vulkan device #{idx} not found")))?;
            (idx, pd)
        } else {
            phys_devs
                .iter()
                .enumerate()
                .min_by_key(|(_, &pd)| {
                    let props = unsafe { instance.get_physical_device_properties(pd) };
                    device_type_rank(props.device_type)
                })
                .map(|(i, &pd)| (i, pd))
                .unwrap()
        };

        let props = unsafe { instance.get_physical_device_properties(phys_dev) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys_dev) };
        let dev_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned() };
        let vram: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();
        let api_maj = vk::api_version_major(props.api_version);
        let api_min = vk::api_version_minor(props.api_version);
        let info = DeviceInfo {
            backend: BackendKind::Vulkan,
            index: chosen_idx,
            name: dev_name,
            vendor: vendor_name(props.vendor_id).into(),
            vram_bytes: vram,
            details: format!("Vulkan {api_maj}.{api_min}, {}", device_type_label(props.device_type)),
        };

        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(phys_dev) };
        let qf_idx = queue_families
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| Error::BackendUnavailable("no Vulkan compute queue family".into()))?;

        let prio = [1.0f32];
        let q_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf_idx)
            .queue_priorities(&prio)];
        let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&q_infos);
        let device = unsafe { instance.create_device(phys_dev, &dev_info, None) }
            .map_err(|e| vk_err("vkCreateDevice", e))?;
        let queue = unsafe { device.get_device_queue(qf_idx, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qf_idx)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateCommandPool", e))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateCommandBuffers", e))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| vk_err("vkCreateFence", e))?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 32768,
        }];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4096)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;

        // Helper closures for buffer allocation & upload
        let find_mem = |req: vk::MemoryRequirements, flags: vk::MemoryPropertyFlags| -> Option<u32> {
            for i in 0..mem_props.memory_type_count {
                if (req.memory_type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize].property_flags.contains(flags)
                {
                    return Some(i);
                }
            }
            None
        };

        let alloc_buf = |size: usize, host_visible: bool| -> Result<VkBuf> {
            let sz = (size.max(64) + 15) & !15;
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let binfo = vk::BufferCreateInfo::default()
                .size(sz as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { device.create_buffer(&binfo, None) }.map_err(|e| vk_err("create_buffer", e))?;
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let mem_type = if host_visible {
                find_mem(req, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                    .or_else(|| find_mem(req, vk::MemoryPropertyFlags::HOST_VISIBLE))
            } else {
                find_mem(req, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .or_else(|| find_mem(req, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT))
            }
            .ok_or_else(|| Error::Gpu {
                backend: "vulkan",
                message: "no suitable Vulkan memory type".into(),
            })?;
            let ainfo = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = unsafe { device.allocate_memory(&ainfo, None) }.map_err(|e| vk_err("allocate_memory", e))?;
            unsafe { device.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| vk_err("bind_buffer_memory", e))?;
            let mapped = if host_visible {
                unsafe { device.map_memory(memory, 0, sz as u64, vk::MemoryMapFlags::empty()) }
                    .map_err(|e| vk_err("map_memory", e))? as *mut u8
            } else {
                std::ptr::null_mut()
            };
            Ok(VkBuf {
                buffer,
                memory,
                size: sz as u64,
                mapped,
            })
        };

        let upload_bytes = |data: &[u8]| -> Result<VkBuf> {
            let dev_buf = alloc_buf(data.len(), false)?;
            if data.is_empty() {
                return Ok(dev_buf);
            }
            let staging = alloc_buf(data.len(), true)?;
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped, data.len());
                device
                    .begin_command_buffer(
                        cmd_buf,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| vk_err("begin_cmd", e))?;
                let region = [vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: data.len() as u64,
                }];
                device.cmd_copy_buffer(cmd_buf, staging.buffer, dev_buf.buffer, &region);
                device.end_command_buffer(cmd_buf).map_err(|e| vk_err("end_cmd", e))?;
                let cbs = [cmd_buf];
                let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
                device.reset_fences(&[fence]).map_err(|e| vk_err("reset_fence", e))?;
                device.queue_submit(queue, &sub, fence).map_err(|e| vk_err("queue_submit", e))?;
                device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| vk_err("wait_fence", e))?;
                device.unmap_memory(staging.memory);
                device.destroy_buffer(staging.buffer, None);
                device.free_memory(staging.memory, None);
            }
            Ok(dev_buf)
        };

        let upload_f32 = |data: &[f32]| -> Result<VkBuf> {
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
            upload_bytes(bytes)
        };

        // Compile all WGSL compute shaders to SPIR-V pipelines
        let make_pipe = |name: &str, src: &str, num_bindings: u32, pc_bytes: u32| -> Result<PipelineBundle> {
            let spv = compile_wgsl_to_spv(name, src)?;
            let mod_info = vk::ShaderModuleCreateInfo::default().code(&spv);
            let module = unsafe { device.create_shader_module(&mod_info, None) }
                .map_err(|e| vk_err(&format!("create_shader_module({name})"), e))?;
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..num_bindings)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
                .map_err(|e| vk_err("create_dsl", e))?;
            let pc_range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: pc_bytes,
            }];
            let set_layouts = [set_layout];
            let pl_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&pc_range);
            let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
                .map_err(|e| vk_err("create_pipeline_layout", e))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let cp_info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) }
                .map_err(|(_, e)| vk_err(&format!("create_compute_pipeline({name})"), e))?[0];
            Ok(PipelineBundle {
                set_layout,
                layout,
                pipeline,
                module,
            })
        };

        let p_mel_frames = make_pipe("mel_frames", WGSL_MEL_FRAMES, 5, 20)?;
        let p_mel_stats = make_pipe("mel_stats", WGSL_MEL_STATS, 2, 8)?;
        let p_sub_conv0 = make_pipe("sub_conv0", WGSL_SUB_CONV0, 4, 24)?;
        let p_sub_dw = make_pipe("sub_dw", WGSL_SUB_DW, 3, 24)?;
        let p_rmsnorm = make_pipe("rmsnorm_rows", WGSL_RMSNORM_ROWS, 3, 12)?;
        let p_gemm = make_pipe("gemm", WGSL_GEMM, 5, 36)?;
        let p_qk_norm_rope = make_pipe("qk_norm_rope", WGSL_QK_NORM_ROPE, 4, 44)?;
        let p_attn_enc = make_pipe("attn_enc", WGSL_ATTN_ENC, 2, 12)?;
        let p_dwconv_silu = make_pipe("dwconv_silu", WGSL_DWCONV_SILU, 3, 20)?;
        let p_gemv_q4 = make_pipe("gemv_q4", WGSL_GEMV_Q4, 7, 40)?;
        let p_gemv_q8 = make_pipe("gemv_q8", WGSL_GEMV_Q8, 8, 40)?;
        let p_gemv_f16 = make_pipe("gemv_f16", WGSL_GEMV_F16, 7, 36)?;
        let p_dec_embed = make_pipe("dec_embed", WGSL_DEC_EMBED, 4, 12)?;
        let p_dec_prep = make_pipe("dec_prep", WGSL_DEC_PREP, 7, 28)?;
        let p_dec_self_attn = make_pipe("dec_self_attn", WGSL_DEC_SELF_ATTN, 5, 16)?;
        let p_dec_cross_attn = make_pipe("dec_cross_attn", WGSL_DEC_CROSS_ATTN, 5, 20)?;
        let p_dec_next = make_pipe("dec_next", WGSL_DEC_NEXT, 5, 12)?;

        // Pack model tensors into <= 1 GiB slabs grouped by layer prefix so paired tensors (w/b, qn/kn)
        // never cross a slab boundary even on 2B (~4.3 GB).
        let mut by_group: std::collections::BTreeMap<String, Vec<(&String, usize, usize)>> =
            std::collections::BTreeMap::new();
        for (n, e) in &model.entries {
            let parts: Vec<&str> = n.split('.').collect();
            let grp = if parts.len() >= 2 && (parts[0] == "enc" || parts[0] == "dec") && parts[1].chars().all(|c| c.is_ascii_digit()) {
                format!("{}.{}", parts[0], parts[1])
            } else {
                parts[0].to_string()
            };
            by_group.entry(grp).or_default().push((n, e.offset, e.byte_len()));
        }

        let mut weight_slabs: Vec<VkBuf> = Vec::new();
        let mut tensor_locs: HashMap<String, SlabLoc> = HashMap::new();
        let mut cur_slab_bytes: Vec<u8> = Vec::new();
        let all_bytes = model.weights_bytes();

        for (_grp, mut group_tensors) in by_group {
            group_tensors.sort_by_key(|t| t.1);
            let group_bytes: usize = group_tensors.iter().map(|t| (t.2 + 255) & !255).sum();
            if !cur_slab_bytes.is_empty() && cur_slab_bytes.len() + group_bytes > MAX_SLAB_BYTES {
                weight_slabs.push(upload_bytes(&cur_slab_bytes)?);
                cur_slab_bytes.clear();
            }
            let slab_idx = weight_slabs.len();
            for (name, file_off, len) in group_tensors {
                let aligned_len = (len + 255) & !255;
                let byte_off = cur_slab_bytes.len();
                cur_slab_bytes.extend_from_slice(&all_bytes[file_off..file_off + len]);
                cur_slab_bytes.resize(byte_off + aligned_len, 0);
                tensor_locs.insert(name.clone(), SlabLoc { slab: slab_idx, byte_off });
            }
        }
        if !cur_slab_bytes.is_empty() {
            weight_slabs.push(upload_bytes(&cur_slab_bytes)?);
        }

        // Quantize decoder weights once on CPU (Rayon parallel) and upload into one DEVICE_LOCAL packed buffer
        let dc = &model.config.decoder;
        let role_specs: [(&str, u32, u32); 6] = [
            ("self.qkv.w", EPI_STORE, 1),
            ("self.o.w", EPI_RESIDUAL, 0),
            ("cross.q.w", EPI_STORE, 1),
            ("cross.o.w", EPI_RESIDUAL, 0),
            ("mlp.gu.w", EPI_SWIGLU, 1),
            ("mlp.down.w", EPI_RESIDUAL, 0),
        ];
        let mut jobs: Vec<(String, u32, u32)> = vec![("dec.embed".into(), EPI_FLOAT, 1)];
        for i in 0..dc.layers {
            for &(suf, epi, norm) in &role_specs {
                jobs.push((format!("dec.{i}.{suf}"), epi, norm));
            }
        }

        let mut mat_locs: HashMap<String, DecMatLoc> = HashMap::new();
        let mut packed_host: Vec<u8> = Vec::new();
        for (name, epi, use_norm) in &jobs {
            if quant == QuantMode::Fp16 {
                let loc = tensor_locs[name];
                mat_locs.insert(
                    name.clone(),
                    DecMatLoc {
                        slab: Some(loc.slab),
                        w_off_u32: (loc.byte_off / 4) as u32,
                        s_off_u32: 0,
                        epi: *epi,
                        use_norm: *use_norm,
                    },
                );
            } else {
                let entry = model.entry(name)?;
                let rows = entry.shape[0];
                let k = entry.shape[1];
                let w16 = model.f16_slice(name)?;
                let w_off = packed_host.len();
                let s_off;
                if quant == QuantMode::Int4 {
                    let (q, sm) = quantize_matrix_q4(w16, rows, k);
                    packed_host.extend_from_slice(&q);
                    let aligned = (packed_host.len() + 15) & !15;
                    packed_host.resize(aligned, 0);
                    s_off = packed_host.len();
                    let sm_bytes = unsafe { std::slice::from_raw_parts(sm.as_ptr() as *const u8, sm.len() * 2) };
                    packed_host.extend_from_slice(sm_bytes);
                } else {
                    let (q, s) = quantize_matrix_q8(w16, rows, k);
                    let q_bytes = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len()) };
                    packed_host.extend_from_slice(q_bytes);
                    let aligned = (packed_host.len() + 15) & !15;
                    packed_host.resize(aligned, 0);
                    s_off = packed_host.len();
                    let s_bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
                    packed_host.extend_from_slice(s_bytes);
                }
                let end_aligned = (packed_host.len() + 255) & !255;
                packed_host.resize(end_aligned, 0);
                mat_locs.insert(
                    name.clone(),
                    DecMatLoc {
                        slab: None,
                        w_off_u32: (w_off / 4) as u32,
                        s_off_u32: (s_off / 4) as u32,
                        epi: *epi,
                        use_norm: *use_norm,
                    },
                );
            }
        }
        if packed_host.is_empty() {
            packed_host.resize(64, 0);
        }
        let packed_buf = upload_bytes(&packed_host)?;

        let cfg = &model.config;
        let max_audio_samples = (cfg.mel.max_clip_s * 16000.0) as usize + 16000;
        let max_frames = (cfg.mel.max_clip_s * 16000.0) as usize / cfg.mel.hop + 1;
        let max_t1 = (max_frames - 1) / 2 + 1;
        let max_t2 = (max_t1 - 1) / 2 + 1;
        let max_t3 = (max_t2 - 1) / 2 + 1;
        let max_len = cfg.max_length;
        let d_enc = cfg.encoder.dim;
        let f_enc = cfg.encoder.ffn;
        let sub_ch = cfg.encoder.sub_channels;
        let bins = cfg.mel.bins;
        let dd = cfg.decoder.dim;
        let l_dec = cfg.decoder.layers;
        let ckv_dim = cfg.decoder.cross_kv_heads() * cfg.decoder.head_dim;

        let (mel_cos, mel_sin) = compute_dft_tables(model.f32_slice("mel.window")?, cfg.mel.n_fft);
        let (enc_cos, enc_sin) = compute_rope_tables(max_t3 + 8, cfg.encoder.head_dim(), cfg.encoder.rope_theta);
        let (dec_cos, dec_sin) = compute_rope_tables(max_len + 8, cfg.decoder.head_dim, cfg.decoder.rope_theta);

        let b_audio = alloc_buf(max_audio_samples * 4, true)?;
        let b_mel = alloc_buf(max_frames * bins * 4, false)?;
        let b_mel_stats = alloc_buf(bins * 8, false)?;
        let b_mel_cos = upload_f32(&mel_cos)?;
        let b_mel_sin = upload_f32(&mel_sin)?;

        let b_sub0 = alloc_buf(max_t1 * (bins / 2) * sub_ch * 2, false)?;
        let b_sub1 = alloc_buf(max_t2 * (bins / 4) * sub_ch * 2, false)?;
        let b_sub1p = alloc_buf(max_t2 * (bins / 4) * sub_ch * 2, false)?;
        let b_sub2 = alloc_buf(max_t3 * (bins / 8) * sub_ch * 2, false)?;
        let b_sub2p = alloc_buf(max_t3 * (bins / 8) * sub_ch * 2, false)?;

        let b_x = alloc_buf(max_t3 * d_enc * 4, false)?;
        let b_xn = alloc_buf(max_t3 * d_enc * 2, false)?;
        let b_h = alloc_buf(max_t3 * f_enc * 2, false)?;
        let b_qkv = alloc_buf((max_t3 + 32) * 3 * d_enc * 2, false)?;
        let b_ah = alloc_buf(max_t3 * d_enc * 2, false)?;
        let b_g = alloc_buf(max_t3 * d_enc * 2, false)?;
        let b_g2 = alloc_buf(max_t3 * d_enc * 2, false)?;
        let b_enc = alloc_buf(max_t3 * d_enc * 2, false)?;
        let b_enc_cos = upload_f32(&enc_cos)?;
        let b_enc_sin = upload_f32(&enc_sin)?;
        let b_dec_cos = upload_f32(&dec_cos)?;
        let b_dec_sin = upload_f32(&dec_sin)?;

        let b_cross_kv = alloc_buf(l_dec * max_t3 * 2 * ckv_dim * 2, false)?;
        let b_xd = alloc_buf(MAX_ROWS * dd * 4, false)?;
        let qkv_dec_dim = (cfg.decoder.heads + 2 * cfg.decoder.kv_heads) * cfg.decoder.head_dim;
        let b_dqkv = alloc_buf(MAX_ROWS * qkv_dec_dim * 2, false)?;
        let b_dah = alloc_buf(MAX_ROWS * dd * 2, false)?;
        let b_dq = alloc_buf(MAX_ROWS * dd * 2, false)?;
        let b_dh = alloc_buf(MAX_ROWS * cfg.decoder.ffn * 2, false)?;
        let b_logits = alloc_buf(cfg.decoder.vocab * 4, false)?;
        let cache_layer_u32 = cfg.decoder.kv_heads * max_len * (cfg.decoder.head_dim / 2);
        let b_cache_k = alloc_buf(l_dec * cache_layer_u32 * 4, false)?;
        let b_cache_v = alloc_buf(l_dec * cache_layer_u32 * 4, false)?;
        let b_tokens = alloc_buf(max_len * 4, true)?;
        let b_state = alloc_buf(std::mem::size_of::<DecState>(), true)?;

        let mut dec_layers = Vec::with_capacity(l_dec);
        let ckv_layer_u32 = max_t3 * ckv_dim; // 2 * ckv_dim halves = ckv_dim u32s
        for i in 0..l_dec {
            let o = format!("dec.{i}.");
            dec_layers.push(DecLayerVk {
                qkv: mat_locs[&format!("{o}self.qkv.w")],
                self_o: mat_locs[&format!("{o}self.o.w")],
                cross_q: mat_locs[&format!("{o}cross.q.w")],
                cross_o: mat_locs[&format!("{o}cross.o.w")],
                gate_up: mat_locs[&format!("{o}mlp.gu.w")],
                down: mat_locs[&format!("{o}mlp.down.w")],
                input_norm: tensor_locs[&format!("{o}input_layernorm")],
                cross_norm: tensor_locs[&format!("{o}post_attention_layernorm")],
                mlp_norm: tensor_locs[&format!("{o}final_layernorm")],
                q_norm: tensor_locs[&format!("{o}self.qn")],
                k_norm: tensor_locs[&format!("{o}self.kn")],
                cross_q_norm: tensor_locs[&format!("{o}cross.qn")],
                cache_off_u32: (i * cache_layer_u32) as u32,
                ckv_off_u32: (i * ckv_layer_u32) as u32,
            });
        }
        let dec_head = mat_locs["dec.embed"];
        let dec_embed_loc = tensor_locs["dec.embed"];
        let dec_final_norm_loc = tensor_locs["dec.norm"];

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            desc_pool,
            model,
            quant,
            info,
            p_mel_frames,
            p_mel_stats,
            p_sub_conv0,
            p_sub_dw,
            p_rmsnorm,
            p_gemm,
            p_qk_norm_rope,
            p_attn_enc,
            p_dwconv_silu,
            p_gemv_q4,
            p_gemv_q8,
            p_gemv_f16,
            p_dec_embed,
            p_dec_prep,
            p_dec_self_attn,
            p_dec_cross_attn,
            p_dec_next,
            weight_slabs,
            tensor_locs,
            packed_buf,
            b_audio,
            b_mel,
            b_mel_stats,
            b_mel_cos,
            b_mel_sin,
            b_sub0,
            b_sub1,
            b_sub1p,
            b_sub2,
            b_sub2p,
            b_x,
            b_xn,
            b_h,
            b_qkv,
            b_ah,
            b_g,
            b_g2,
            b_enc,
            b_enc_cos,
            b_enc_sin,
            b_dec_cos,
            b_dec_sin,
            b_cross_kv,
            b_xd,
            b_dqkv,
            b_dah,
            b_dq,
            b_dh,
            b_logits,
            b_cache_k,
            b_cache_v,
            b_tokens,
            b_state,
            dec_layers,
            dec_head,
            dec_embed_loc,
            dec_final_norm_loc,
            max_t3,
            max_audio_samples,
        })
    }

    fn barrier(&self) {
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &b,
                &[],
                &[],
            );
        }
    }

    fn dispatch<T: Copy>(&self, pipe: &PipelineBundle, bufs: &[&VkBuf], pc: &T, gx: u32, gy: u32, gz: u32) -> Result<()> {
        let layouts = [pipe.set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        let set = unsafe { self.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| vk_err("alloc_desc_set", e))?[0];

        let infos: Vec<vk::DescriptorBufferInfo> = bufs
            .iter()
            .map(|b| vk::DescriptorBufferInfo {
                buffer: b.buffer,
                offset: 0,
                range: b.size,
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, bi)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(bi))
            })
            .collect();
        let pc_bytes = unsafe { std::slice::from_raw_parts(pc as *const T as *const u8, std::mem::size_of::<T>()) };
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
            self.device.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[set],
                &[],
            );
            self.device
                .cmd_push_constants(self.cmd_buf, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, pc_bytes);
            self.device.cmd_dispatch(self.cmd_buf, gx, gy, gz);
        }
        self.barrier();
        Ok(())
    }

    fn begin_batch(&self) -> Result<()> {
        unsafe {
            self.device
                .reset_descriptor_pool(self.desc_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| vk_err("reset_desc_pool", e))?;
            self.device
                .begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| vk_err("begin_cmd", e))?;
        }
        Ok(())
    }

    fn submit_and_wait(&self) -> Result<()> {
        unsafe {
            self.device.end_command_buffer(self.cmd_buf).map_err(|e| vk_err("end_cmd", e))?;
            let cbs = [self.cmd_buf];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device.reset_fences(&[self.fence]).map_err(|e| vk_err("reset_fence", e))?;
            self.device.queue_submit(self.queue, &sub, self.fence).map_err(|e| vk_err("queue_submit", e))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| vk_err("wait_fence", e))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_gemm(
        &self,
        x_buf: &VkBuf,
        w_name: &str,
        bias_name: Option<&str>,
        out_u32: &VkBuf,
        out_f32: &VkBuf,
        out_off_u32: u32,
        m: usize,
        n: usize,
        k: usize,
        epi: u32,
        scale: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Pc {
            m: u32,
            n: u32,
            k: u32,
            epi: u32,
            has_bias: u32,
            w_off_u32: u32,
            b_off_f32: u32,
            out_off_u32: u32,
            scale: f32,
        }
        let wloc = self.tensor_locs[w_name];
        let (b_buf, b_off, has_bias) = match bias_name {
            Some(bn) => {
                let bl = self.tensor_locs[bn];
                (&self.weight_slabs[bl.slab], (bl.byte_off / 4) as u32, 1u32)
            }
            None => (&self.weight_slabs[0], 0u32, 0u32),
        };
        let pc = Pc {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            epi,
            has_bias,
            w_off_u32: (wloc.byte_off / 4) as u32,
            b_off_f32: b_off,
            out_off_u32,
            scale,
        };
        self.dispatch(
            &self.p_gemm,
            &[x_buf, &self.weight_slabs[wloc.slab], b_buf, out_u32, out_f32],
            &pc,
            n.div_ceil(32) as u32,
            m.div_ceil(32) as u32,
            1,
        )
    }

    fn rec_rmsnorm(&self, x_buf: &VkBuf, w_name: &str, y_buf: &VkBuf, rows: usize, d: usize, eps: f32) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Pc {
            d: u32,
            w_off: u32,
            eps: f32,
        }
        let loc = self.tensor_locs[w_name];
        let pc = Pc {
            d: d as u32,
            w_off: (loc.byte_off / 4) as u32,
            eps,
        };
        self.dispatch(
            &self.p_rmsnorm,
            &[x_buf, &self.weight_slabs[loc.slab], y_buf],
            &pc,
            rows as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_gemv(
        &self,
        mat: DecMatLoc,
        xin_f32: &VkBuf,
        xin_u32: &VkBuf,
        out_u32: &VkBuf,
        out_f32: &VkBuf,
        n: usize,
        k: usize,
        rows: usize,
        norm: Option<SlabLoc>,
        x_off_elem: u32,
    ) -> Result<()> {
        let eps = self.model.config.decoder.eps as f32;
        let (norm_buf, norm_off) = match norm {
            Some(l) => (&self.weight_slabs[l.slab], (l.byte_off / 4) as u32),
            None => (&self.weight_slabs[0], 0u32),
        };
        let gx = n.div_ceil(16) as u32; // 8 groups * 2 rows = 16 rows per workgroup
        match self.quant {
            QuantMode::Int4 => {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    n: u32,
                    k: u32,
                    m: u32,
                    epi: u32,
                    use_norm: u32,
                    w_off_u32: u32,
                    s_off_u32: u32,
                    norm_off_f32: u32,
                    x_off_elem: u32,
                    eps: f32,
                }
                let pc = Pc {
                    n: n as u32,
                    k: k as u32,
                    m: rows as u32,
                    epi: mat.epi,
                    use_norm: mat.use_norm,
                    w_off_u32: mat.w_off_u32,
                    s_off_u32: mat.s_off_u32,
                    norm_off_f32: norm_off,
                    x_off_elem,
                    eps,
                };
                self.dispatch(
                    &self.p_gemv_q4,
                    &[&self.packed_buf, xin_f32, xin_u32, out_u32, out_f32, &self.b_state, norm_buf],
                    &pc,
                    gx,
                    1,
                    1,
                )
            }
            QuantMode::Int8 => {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    n: u32,
                    k: u32,
                    m: u32,
                    epi: u32,
                    use_norm: u32,
                    w_off_u32: u32,
                    s_off_f32: u32,
                    norm_off_f32: u32,
                    x_off_elem: u32,
                    eps: f32,
                }
                let pc = Pc {
                    n: n as u32,
                    k: k as u32,
                    m: rows as u32,
                    epi: mat.epi,
                    use_norm: mat.use_norm,
                    w_off_u32: mat.w_off_u32,
                    s_off_f32: mat.s_off_u32,
                    norm_off_f32: norm_off,
                    x_off_elem,
                    eps,
                };
                self.dispatch(
                    &self.p_gemv_q8,
                    &[
                        &self.packed_buf,
                        &self.packed_buf,
                        xin_f32,
                        xin_u32,
                        out_u32,
                        out_f32,
                        &self.b_state,
                        norm_buf,
                    ],
                    &pc,
                    gx,
                    1,
                    1,
                )
            }
            QuantMode::Fp16 => {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    n: u32,
                    k: u32,
                    m: u32,
                    epi: u32,
                    use_norm: u32,
                    w_off_u32: u32,
                    norm_off_f32: u32,
                    x_off_elem: u32,
                    eps: f32,
                }
                let w_buf = &self.weight_slabs[mat.slab.unwrap()];
                let pc = Pc {
                    n: n as u32,
                    k: k as u32,
                    m: rows as u32,
                    epi: mat.epi,
                    use_norm: mat.use_norm,
                    w_off_u32: mat.w_off_u32,
                    norm_off_f32: norm_off,
                    x_off_elem,
                    eps,
                };
                self.dispatch(
                    &self.p_gemv_f16,
                    &[w_buf, xin_f32, xin_u32, out_u32, out_f32, &self.b_state, norm_buf],
                    &pc,
                    gx,
                    1,
                    1,
                )
            }
        }
    }

    fn record_encoder(&self, n_samples: usize, t: usize, t1: usize, t2: usize, t3: usize, prompt_len: usize) -> Result<()> {
        let mc = &self.model.config.mel;
        let ec = &self.model.config.encoder;
        let dc = &self.model.config.decoder;
        let d = ec.dim;
        let f = ec.ffn;
        let hd = ec.head_dim();
        let sub_ch = ec.sub_channels;
        let bins = mc.bins;
        let eps = ec.eps as f32;

        // Mel
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Pc {
                n_samples: u32,
                t: u32,
                preemph: f32,
                log_guard: f32,
                filters_off: u32,
            }
            let floc = self.tensor_locs["mel.filters"];
            let pc = Pc {
                n_samples: n_samples as u32,
                t: t as u32,
                preemph: mc.preemphasis as f32,
                log_guard: mc.log_guard as f32,
                filters_off: (floc.byte_off / 4) as u32,
            };
            self.dispatch(
                &self.p_mel_frames,
                &[&self.b_audio, &self.b_mel_cos, &self.b_mel_sin, &self.weight_slabs[floc.slab], &self.b_mel],
                &pc,
                t.div_ceil(4) as u32,
                1,
                1,
            )?;
        }
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Pc {
                t: u32,
                eps: f32,
            }
            let pc = Pc {
                t: t as u32,
                eps: mc.norm_eps as f32,
            };
            self.dispatch(&self.p_mel_stats, &[&self.b_mel, &self.b_mel_stats], &pc, bins as u32, 1, 1)?;
        }

        // Subsampler
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Pc {
                t: u32,
                t1: u32,
                sub_ch: u32,
                bins: u32,
                w_off: u32,
                b_off: u32,
            }
            let wl = self.tensor_locs["sub.conv0.w"];
            let bl = self.tensor_locs["sub.conv0.b"];
            assert_eq!(wl.slab, bl.slab);
            let pc = Pc {
                t: t as u32,
                t1: t1 as u32,
                sub_ch: sub_ch as u32,
                bins: bins as u32,
                w_off: (wl.byte_off / 4) as u32,
                b_off: (bl.byte_off / 4) as u32,
            };
            self.dispatch(
                &self.p_sub_conv0,
                &[&self.b_mel, &self.weight_slabs[wl.slab], &self.b_sub0, &self.b_mel_stats],
                &pc,
                (sub_ch / 2).div_ceil(128) as u32,
                (bins / 2) as u32,
                t1 as u32,
            )?;
        }

        let rec_dw = |in_b: &VkBuf, out_b: &VkBuf, ti: usize, to: usize, fi: usize, wn: &str, bn: &str| -> Result<()> {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Pc {
                ti: u32,
                to: u32,
                fi: u32,
                sub_ch: u32,
                w_off: u32,
                b_off: u32,
            }
            let wl = self.tensor_locs[wn];
            let bl = self.tensor_locs[bn];
            assert_eq!(wl.slab, bl.slab);
            let pc = Pc {
                ti: ti as u32,
                to: to as u32,
                fi: fi as u32,
                sub_ch: sub_ch as u32,
                w_off: (wl.byte_off / 4) as u32,
                b_off: (bl.byte_off / 4) as u32,
            };
            self.dispatch(
                &self.p_sub_dw,
                &[in_b, &self.weight_slabs[wl.slab], out_b],
                &pc,
                (sub_ch / 2).div_ceil(128) as u32,
                (fi / 2) as u32,
                to as u32,
            )
        };

        rec_dw(&self.b_sub0, &self.b_sub1, t1, t2, bins / 2, "sub.dw1.w", "sub.dw1.b")?;
        self.rec_gemm(&self.b_sub1, "sub.pw1.w", Some("sub.pw1.b"), &self.b_sub1p, &self.b_x, 0, t2 * (bins / 4), sub_ch, sub_ch, EPI_SILU, 1.0)?;
        rec_dw(&self.b_sub1p, &self.b_sub2, t2, t3, bins / 4, "sub.dw2.w", "sub.dw2.b")?;
        self.rec_gemm(&self.b_sub2, "sub.pw2.w", Some("sub.pw2.b"), &self.b_sub2p, &self.b_x, 0, t3 * (bins / 8), sub_ch, sub_ch, EPI_SILU, 1.0)?;
        self.rec_gemm(&self.b_sub2p, "sub.out.w", Some("sub.out.b"), &self.b_xn, &self.b_x, 0, t3, d, ec.sub_freq_out * sub_ch, EPI_FLOAT, 1.0)?;

        // Encoder Conformer blocks
        for i in 0..ec.layers {
            let o = format!("enc.{i}.");
            self.rec_rmsnorm(&self.b_x, &format!("{o}norm_feed_forward1"), &self.b_xn, t3, d, eps)?;
            self.rec_gemm(&self.b_xn, &format!("{o}ff1.gu.w"), Some(&format!("{o}ff1.gu.b")), &self.b_h, &self.b_x, 0, t3, f, d, EPI_SWIGLU, 1.0)?;
            self.rec_gemm(&self.b_h, &format!("{o}ff1.down.w"), Some(&format!("{o}ff1.down.b")), &self.b_xn, &self.b_x, 0, t3, d, f, EPI_RESIDUAL, 0.5)?;

            self.rec_rmsnorm(&self.b_x, &format!("{o}norm_self_att"), &self.b_xn, t3, d, eps)?;
            self.rec_gemm(&self.b_xn, &format!("{o}attn.qkv.w"), None, &self.b_qkv, &self.b_x, 0, t3, 3 * d, d, EPI_STORE, 1.0)?;
            {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    hd: u32,
                    row_stride: u32,
                    q_heads: u32,
                    k_heads: u32,
                    q_off: u32,
                    k_off: u32,
                    buf_off_u32: u32,
                    qw_off: u32,
                    kw_off: u32,
                    do_rope: u32,
                    eps: f32,
                }
                let qwl = self.tensor_locs[&format!("{o}attn.qn")];
                let kwl = self.tensor_locs[&format!("{o}attn.kn")];
                assert_eq!(qwl.slab, kwl.slab);
                let pc = Pc {
                    hd: hd as u32,
                    row_stride: (3 * d) as u32,
                    q_heads: ec.heads as u32,
                    k_heads: ec.heads as u32,
                    q_off: 0,
                    k_off: d as u32,
                    buf_off_u32: 0,
                    qw_off: (qwl.byte_off / 4) as u32,
                    kw_off: (kwl.byte_off / 4) as u32,
                    do_rope: 1,
                    eps,
                };
                self.dispatch(
                    &self.p_qk_norm_rope,
                    &[&self.b_qkv, &self.weight_slabs[qwl.slab], &self.b_enc_cos, &self.b_enc_sin],
                    &pc,
                    t3 as u32,
                    (2 * ec.heads) as u32,
                    1,
                )?;
            }
            {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    t: u32,
                    d: u32,
                    hd: u32,
                }
                let pc = Pc {
                    t: t3 as u32,
                    d: d as u32,
                    hd: hd as u32,
                };
                self.dispatch(
                    &self.p_attn_enc,
                    &[&self.b_qkv, &self.b_ah],
                    &pc,
                    t3.div_ceil(4) as u32,
                    ec.heads as u32,
                    1,
                )?;
            }
            self.rec_gemm(&self.b_ah, &format!("{o}attn.o.w"), Some(&format!("{o}attn.o.b")), &self.b_xn, &self.b_x, 0, t3, d, d, EPI_RESIDUAL, 1.0)?;

            self.rec_rmsnorm(&self.b_x, &format!("{o}norm_conv"), &self.b_xn, t3, d, eps)?;
            self.rec_gemm(&self.b_xn, &format!("{o}conv.pw1.w"), Some(&format!("{o}conv.pw1.b")), &self.b_g, &self.b_x, 0, t3, d, d, EPI_GLU, 1.0)?;
            {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    t: u32,
                    c: u32,
                    ks: u32,
                    w_off: u32,
                    b_off: u32,
                }
                let wl = self.tensor_locs[&format!("{o}conv.dw.w")];
                let bl = self.tensor_locs[&format!("{o}conv.dw.b")];
                assert_eq!(wl.slab, bl.slab);
                let pc = Pc {
                    t: t3 as u32,
                    c: d as u32,
                    ks: ec.conv_kernel as u32,
                    w_off: (wl.byte_off / 4) as u32,
                    b_off: (bl.byte_off / 4) as u32,
                };
                self.dispatch(
                    &self.p_dwconv_silu,
                    &[&self.b_g, &self.weight_slabs[wl.slab], &self.b_g2],
                    &pc,
                    (d / 2).div_ceil(128) as u32,
                    t3 as u32,
                    1,
                )?;
            }
            self.rec_gemm(&self.b_g2, &format!("{o}conv.pw2.w"), Some(&format!("{o}conv.pw2.b")), &self.b_xn, &self.b_x, 0, t3, d, d, EPI_RESIDUAL, 1.0)?;

            self.rec_rmsnorm(&self.b_x, &format!("{o}norm_feed_forward2"), &self.b_xn, t3, d, eps)?;
            self.rec_gemm(&self.b_xn, &format!("{o}ff2.gu.w"), Some(&format!("{o}ff2.gu.b")), &self.b_h, &self.b_x, 0, t3, f, d, EPI_SWIGLU, 1.0)?;
            self.rec_gemm(&self.b_h, &format!("{o}ff2.down.w"), Some(&format!("{o}ff2.down.b")), &self.b_xn, &self.b_x, 0, t3, d, f, EPI_RESIDUAL, 0.5)?;
        }

        self.rec_rmsnorm(&self.b_x, "enc.out_norm", &self.b_enc, t3, d, eps)?;

        // Cross-attention KV once per clip
        let ckv_heads = dc.cross_kv_heads();
        let ckv_dim = ckv_heads * dc.head_dim;
        let dec_eps = dc.eps as f32;
        for i in 0..dc.layers {
            let out_off_u32 = self.dec_layers[i].ckv_off_u32;
            self.rec_gemm(&self.b_enc, &format!("dec.{i}.cross.kv.w"), None, &self.b_cross_kv, &self.b_x, out_off_u32, t3, 2 * ckv_dim, d, EPI_STORE, 1.0)?;
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Pc {
                hd: u32,
                row_stride: u32,
                q_heads: u32,
                k_heads: u32,
                q_off: u32,
                k_off: u32,
                buf_off_u32: u32,
                qw_off: u32,
                kw_off: u32,
                do_rope: u32,
                eps: f32,
            }
            let kwl = self.tensor_locs[&format!("dec.{i}.cross.kn")];
            let pc = Pc {
                hd: dc.head_dim as u32,
                row_stride: (2 * ckv_dim) as u32,
                q_heads: 0,
                k_heads: ckv_heads as u32,
                q_off: 0,
                k_off: 0,
                buf_off_u32: out_off_u32,
                qw_off: (kwl.byte_off / 4) as u32,
                kw_off: (kwl.byte_off / 4) as u32,
                do_rope: 0,
                eps: dec_eps,
            };
            self.dispatch(
                &self.p_qk_norm_rope,
                &[&self.b_cross_kv, &self.weight_slabs[kwl.slab], &self.b_dec_cos, &self.b_dec_sin],
                &pc,
                t3 as u32,
                ckv_heads as u32,
                1,
            )?;
        }

        // Embed prompt tokens into b_xd
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Pc {
                m: u32,
                dd: u32,
                embed_off_u32: u32,
            }
            let pc = Pc {
                m: prompt_len as u32,
                dd: dc.dim as u32,
                embed_off_u32: (self.dec_embed_loc.byte_off / 4) as u32,
            };
            self.dispatch(
                &self.p_dec_embed,
                &[&self.weight_slabs[self.dec_embed_loc.slab], &self.b_tokens, &self.b_xd, &self.b_state],
                &pc,
                ((prompt_len * dc.dim) / 2).div_ceil(256) as u32,
                1,
                1,
            )?;
        }
        Ok(())
    }

    fn record_decoder_steps(&self, count: usize, first_rows: usize) -> Result<()> {
        let dc = &self.model.config.decoder;
        let dd = dc.dim;
        let heads = dc.heads;
        let kv_heads = dc.kv_heads;
        let ckv_heads = dc.cross_kv_heads();
        let qkv_n = (heads + 2 * kv_heads) * dc.head_dim;
        let eps = dc.eps as f32;

        for step in 0..count {
            let rows = if step == 0 { first_rows } else { 1 };
            for l in &self.dec_layers {
                self.rec_gemv(l.qkv, &self.b_xd, &self.b_dqkv, &self.b_dqkv, &self.b_xd, qkv_n, dd, rows, Some(l.input_norm), 0)?;

                // dec_prep (handles both M > 1 and M == 1 cleanly)
                {
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct Pc {
                        m: u32,
                        heads: u32,
                        kv_heads: u32,
                        qw_off: u32,
                        kw_off: u32,
                        cache_off_u32: u32,
                        eps: f32,
                    }
                    assert_eq!(l.q_norm.slab, l.k_norm.slab);
                    let pc = Pc {
                        m: rows as u32,
                        heads: heads as u32,
                        kv_heads: kv_heads as u32,
                        qw_off: (l.q_norm.byte_off / 4) as u32,
                        kw_off: (l.k_norm.byte_off / 4) as u32,
                        cache_off_u32: l.cache_off_u32,
                        eps,
                    };
                    self.dispatch(
                        &self.p_dec_prep,
                        &[
                            &self.b_dqkv,
                            &self.weight_slabs[l.q_norm.slab],
                            &self.b_dec_cos,
                            &self.b_dec_sin,
                            &self.b_cache_k,
                            &self.b_cache_v,
                            &self.b_state,
                        ],
                        &pc,
                        (heads + kv_heads) as u32,
                        rows as u32,
                        1,
                    )?;
                }

                // dec_self_attn
                {
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct Pc {
                        m: u32,
                        heads: u32,
                        kv_heads: u32,
                        cache_off_u32: u32,
                    }
                    let pc = Pc {
                        m: rows as u32,
                        heads: heads as u32,
                        kv_heads: kv_heads as u32,
                        cache_off_u32: l.cache_off_u32,
                    };
                    self.dispatch(
                        &self.p_dec_self_attn,
                        &[&self.b_dqkv, &self.b_cache_k, &self.b_cache_v, &self.b_dah, &self.b_state],
                        &pc,
                        heads as u32,
                        rows as u32,
                        1,
                    )?;
                }

                self.rec_gemv(l.self_o, &self.b_xd, &self.b_dah, &self.b_dah, &self.b_xd, dd, dd, rows, None, 0)?;
                self.rec_gemv(l.cross_q, &self.b_xd, &self.b_dq, &self.b_dq, &self.b_xd, dd, dd, rows, Some(l.cross_norm), 0)?;

                // dec_cross_attn
                {
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct Pc {
                        heads: u32,
                        cross_kv_heads: u32,
                        qw_off: u32,
                        ckv_off_u32: u32,
                        eps: f32,
                    }
                    let pc = Pc {
                        heads: heads as u32,
                        cross_kv_heads: ckv_heads as u32,
                        qw_off: (l.cross_q_norm.byte_off / 4) as u32,
                        ckv_off_u32: l.ckv_off_u32,
                        eps,
                    };
                    self.dispatch(
                        &self.p_dec_cross_attn,
                        &[
                            &self.b_dq,
                            &self.weight_slabs[l.cross_q_norm.slab],
                            &self.b_cross_kv,
                            &self.b_dah,
                            &self.b_state,
                        ],
                        &pc,
                        heads as u32,
                        rows as u32,
                        1,
                    )?;
                }

                self.rec_gemv(l.cross_o, &self.b_xd, &self.b_dah, &self.b_dah, &self.b_xd, dd, dd, rows, None, 0)?;
                self.rec_gemv(l.gate_up, &self.b_xd, &self.b_dh, &self.b_dh, &self.b_xd, dc.ffn, dd, rows, Some(l.mlp_norm), 0)?;
                self.rec_gemv(l.down, &self.b_xd, &self.b_dh, &self.b_dh, &self.b_xd, dd, dc.ffn, rows, None, 0)?;
            }

            self.rec_gemv(
                self.dec_head,
                &self.b_xd,
                &self.b_dq,
                &self.b_dq,
                &self.b_logits,
                dc.vocab,
                dd,
                1,
                Some(self.dec_final_norm_loc),
                ((rows - 1) * dd) as u32,
            )?;

            // dec_next
            {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct Pc {
                    v: u32,
                    dd: u32,
                    embed_off_u32: u32,
                }
                let pc = Pc {
                    v: dc.vocab as u32,
                    dd: dd as u32,
                    embed_off_u32: (self.dec_embed_loc.byte_off / 4) as u32,
                };
                self.dispatch(
                    &self.p_dec_next,
                    &[
                        &self.b_logits,
                        &self.b_tokens,
                        &self.b_state,
                        &self.weight_slabs[self.dec_embed_loc.slab],
                        &self.b_xd,
                    ],
                    &pc,
                    1,
                    1,
                    1,
                )?;
            }
        }
        Ok(())
    }

    fn read_state(&self) -> DecState {
        unsafe { std::ptr::read_volatile(self.b_state.mapped as *const DecState) }
    }
}

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    fn transcribe_chunk(&mut self, audio: &[f32], prompt: &[i32]) -> Result<ChunkOutput> {
        let t0 = Instant::now();
        let mc = &self.model.config.mel;
        let t_frames = audio.len() / mc.hop;
        if t_frames < 2 {
            return Ok(ChunkOutput {
                token_ids: Vec::new(),
                timing: ChunkTiming::default(),
            });
        }
        if audio.len() > self.max_audio_samples {
            return Err(Error::Audio("audio chunk exceeds max_clip_s buffer".into()));
        }
        if prompt.len() > MAX_ROWS {
            return Err(Error::InvalidModel(format!("prompt length {} exceeds MAX_ROWS ({MAX_ROWS})", prompt.len())));
        }

        let t1 = (t_frames - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;

        unsafe {
            std::ptr::copy_nonoverlapping(audio.as_ptr(), self.b_audio.mapped as *mut f32, audio.len());
            std::ptr::copy_nonoverlapping(prompt.as_ptr(), self.b_tokens.mapped as *mut i32, prompt.len());
            *(self.b_state.mapped as *mut DecState) = DecState {
                pos: (prompt.len() - 1) as i32,
                done: 0,
                prompt_len: prompt.len() as i32,
                max_len: self.model.config.max_length as i32,
                eos: self.model.config.eos,
                enc_len: t3 as i32,
                pad0: 0,
                pad1: 0,
            };
        }

        // Single command buffer for full encoder + crossKV + prompt embedding
        self.begin_batch()?;
        self.record_encoder(audio.len(), t_frames, t1, t2, t3, prompt.len())?;
        self.submit_and_wait()?;
        let t_enc = Instant::now();

        // Batched decoder steps (8 steps per command buffer up to estimate, then 4 steps)
        let max_steps = self.model.config.max_length - prompt.len();
        let estimate = (1 + ((audio.len() as f64 / 16000.0) * 5.0) as usize + 4).min(max_steps);
        let mut encoded_steps = 0usize;

        while encoded_steps < max_steps && self.read_state().done == 0 {
            let chunk = if encoded_steps < estimate {
                (estimate - encoded_steps).min(8)
            } else {
                4
            }
            .min(max_steps - encoded_steps);
            self.begin_batch()?;
            self.record_decoder_steps(chunk, if encoded_steps == 0 { prompt.len() } else { 1 })?;
            self.submit_and_wait()?;
            encoded_steps += chunk;
        }
        let t_end = Instant::now();

        let st = self.read_state();
        let count = ((st.pos + 2) as usize).min(self.model.config.max_length);
        let gen_len = count.saturating_sub(prompt.len());
        let mut token_ids = vec![0i32; gen_len];
        if gen_len > 0 {
            unsafe {
                let src = (self.b_tokens.mapped as *const i32).add(prompt.len());
                std::ptr::copy_nonoverlapping(src, token_ids.as_mut_ptr(), gen_len);
            }
        }

        Ok(ChunkOutput {
            timing: ChunkTiming {
                mel_s: 0.0,
                encoder_s: (t_enc - t0).as_secs_f64(),
                decoder_s: (t_end - t_enc).as_secs_f64(),
                total_s: (t_end - t0).as_secs_f64(),
                tokens: token_ids.len(),
                steps: encoded_steps,
            },
            token_ids,
        })
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            let destroy_buf = |b: &VkBuf| {
                if !b.mapped.is_null() {
                    self.device.unmap_memory(b.memory);
                }
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            };
            for s in &self.weight_slabs {
                destroy_buf(s);
            }
            let bufs = [
                &self.packed_buf, &self.b_audio, &self.b_mel, &self.b_mel_stats, &self.b_mel_cos, &self.b_mel_sin,
                &self.b_sub0, &self.b_sub1, &self.b_sub1p, &self.b_sub2, &self.b_sub2p, &self.b_x, &self.b_xn,
                &self.b_h, &self.b_qkv, &self.b_ah, &self.b_g, &self.b_g2, &self.b_enc, &self.b_enc_cos, &self.b_enc_sin,
                &self.b_dec_cos, &self.b_dec_sin, &self.b_cross_kv, &self.b_xd, &self.b_dqkv, &self.b_dah, &self.b_dq,
                &self.b_dh, &self.b_logits, &self.b_cache_k, &self.b_cache_v, &self.b_tokens, &self.b_state,
            ];
            for b in bufs {
                destroy_buf(b);
            }
            let pipes = [
                &self.p_mel_frames, &self.p_mel_stats, &self.p_sub_conv0, &self.p_sub_dw, &self.p_rmsnorm,
                &self.p_gemm, &self.p_qk_norm_rope, &self.p_attn_enc, &self.p_dwconv_silu, &self.p_gemv_q4,
                &self.p_gemv_q8, &self.p_gemv_f16, &self.p_dec_embed, &self.p_dec_prep, &self.p_dec_self_attn,
                &self.p_dec_cross_attn, &self.p_dec_next,
            ];
            for p in pipes {
                self.device.destroy_pipeline(p.pipeline, None);
                self.device.destroy_pipeline_layout(p.layout, None);
                self.device.destroy_descriptor_set_layout(p.set_layout, None);
                self.device.destroy_shader_module(p.module, None);
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
