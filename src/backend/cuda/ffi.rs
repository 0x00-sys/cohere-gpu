#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

use libloading::Library;

use crate::error::{Error, Result};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUgraphConditionalHandle = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_GRAPH_COND_ASSIGN_DEFAULT: c_uint = 0x01;
pub const CU_GRAPH_COND_TYPE_WHILE: c_int = 1;
pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: c_int = 13;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUDA_CONDITIONAL_NODE_PARAMS {
    pub handle: CUgraphConditionalHandle,
    pub node_type: c_int,
    pub size: c_uint,
    pub ph_graph_out: *mut CUgraph,
    pub ctx: CUcontext,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUgraphNodeParamsConditional {
    pub node_type: c_int,
    pub reserved0: [c_int; 3],
    pub conditional: CUDA_CONDITIONAL_NODE_PARAMS,
    pub pad: [u8; 232 - std::mem::size_of::<CUDA_CONDITIONAL_NODE_PARAMS>()],
    pub reserved2: i64,
}

const _: () = assert!(std::mem::size_of::<CUgraphNodeParamsConditional>() == 256);

pub struct CudaDriver {
    _lib: Library,
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuMemHostGetDevicePointer_v2: unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyDtoD_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyHtoDAsync_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    // Optional CUDA 12.4+ conditional graph APIs
    pub cuGraphCreate: Option<unsafe extern "C" fn(*mut CUgraph, c_uint) -> CUresult>,
    pub cuGraphConditionalHandleCreate:
        Option<unsafe extern "C" fn(*mut CUgraphConditionalHandle, CUgraph, CUcontext, c_uint, c_uint) -> CUresult>,
    pub cuGraphAddNode: Option<
        unsafe extern "C" fn(
            *mut CUgraphNode,
            CUgraph,
            *const CUgraphNode,
            usize,
            *mut CUgraphNodeParamsConditional,
        ) -> CUresult,
    >,
    pub cuGraphAddChildGraphNode: Option<
        unsafe extern "C" fn(*mut CUgraphNode, CUgraph, *const CUgraphNode, usize, CUgraph) -> CUresult,
    >,
    pub cuStreamBeginCaptureToGraph: Option<
        unsafe extern "C" fn(
            CUstream,
            CUgraph,
            *const CUgraphNode,
            *const c_void,
            usize,
            c_int,
        ) -> CUresult,
    >,
    pub cuGetErrorString: Option<unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult>,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

static DRIVER: OnceLock<std::result::Result<CudaDriver, String>> = OnceLock::new();

impl CudaDriver {
    pub fn get() -> Result<&'static Self> {
        let res = DRIVER.get_or_init(Self::load_internal);
        match res {
            Ok(d) => Ok(d),
            Err(msg) => Err(Error::BackendUnavailable(msg.clone())),
        }
    }

    fn load_internal() -> std::result::Result<Self, String> {
        #[cfg(target_os = "windows")]
        let candidates = ["nvcuda.dll"];
        #[cfg(not(target_os = "windows"))]
        let candidates = [
            "libcuda.so.1",
            "/usr/lib/wsl/lib/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "libcuda.so",
        ];

        let mut last_err = String::from("CUDA driver library not found");
        let mut lib_opt = None;
        for path in candidates {
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    lib_opt = Some(lib);
                    break;
                }
                Err(e) => last_err = format!("{path}: {e}"),
            }
        }
        let lib = lib_opt.ok_or(last_err)?;

        macro_rules! sym {
            ($name:literal) => {
                unsafe {
                    *lib.get($name)
                        .map_err(|e| format!("missing symbol {}: {e}", String::from_utf8_lossy($name)))?
                }
            };
        }

        let drv = Self {
            cuInit: sym!(b"cuInit\0"),
            cuDeviceGetCount: sym!(b"cuDeviceGetCount\0"),
            cuDeviceGet: sym!(b"cuDeviceGet\0"),
            cuDeviceGetName: sym!(b"cuDeviceGetName\0"),
            cuDeviceTotalMem_v2: sym!(b"cuDeviceTotalMem_v2\0"),
            cuDeviceGetAttribute: sym!(b"cuDeviceGetAttribute\0"),
            cuDevicePrimaryCtxRetain: sym!(b"cuDevicePrimaryCtxRetain\0"),
            cuDevicePrimaryCtxRelease_v2: sym!(b"cuDevicePrimaryCtxRelease_v2\0"),
            cuCtxSetCurrent: sym!(b"cuCtxSetCurrent\0"),
            cuMemAlloc_v2: sym!(b"cuMemAlloc_v2\0"),
            cuMemFree_v2: sym!(b"cuMemFree_v2\0"),
            cuMemHostAlloc: sym!(b"cuMemHostAlloc\0"),
            cuMemFreeHost: sym!(b"cuMemFreeHost\0"),
            cuMemHostGetDevicePointer_v2: sym!(b"cuMemHostGetDevicePointer_v2\0"),
            cuMemcpyHtoD_v2: sym!(b"cuMemcpyHtoD_v2\0"),
            cuMemcpyDtoH_v2: sym!(b"cuMemcpyDtoH_v2\0"),
            cuMemcpyDtoD_v2: sym!(b"cuMemcpyDtoD_v2\0"),
            cuMemcpyHtoDAsync_v2: sym!(b"cuMemcpyHtoDAsync_v2\0"),
            cuMemcpyDtoHAsync_v2: sym!(b"cuMemcpyDtoHAsync_v2\0"),
            cuModuleLoadData: sym!(b"cuModuleLoadData\0"),
            cuModuleUnload: sym!(b"cuModuleUnload\0"),
            cuModuleGetFunction: sym!(b"cuModuleGetFunction\0"),
            cuStreamCreate: sym!(b"cuStreamCreate\0"),
            cuStreamDestroy_v2: sym!(b"cuStreamDestroy_v2\0"),
            cuStreamSynchronize: sym!(b"cuStreamSynchronize\0"),
            cuEventCreate: sym!(b"cuEventCreate\0"),
            cuEventDestroy_v2: sym!(b"cuEventDestroy_v2\0"),
            cuEventRecord: sym!(b"cuEventRecord\0"),
            cuEventSynchronize: sym!(b"cuEventSynchronize\0"),
            cuEventElapsedTime: sym!(b"cuEventElapsedTime\0"),
            cuLaunchKernel: sym!(b"cuLaunchKernel\0"),
            cuStreamBeginCapture_v2: sym!(b"cuStreamBeginCapture_v2\0"),
            cuStreamEndCapture: sym!(b"cuStreamEndCapture\0"),
            cuGraphInstantiateWithFlags: sym!(b"cuGraphInstantiateWithFlags\0"),
            cuGraphLaunch: sym!(b"cuGraphLaunch\0"),
            cuGraphExecDestroy: sym!(b"cuGraphExecDestroy\0"),
            cuGraphDestroy: sym!(b"cuGraphDestroy\0"),
            cuGraphCreate: unsafe { lib.get(b"cuGraphCreate\0").ok().map(|s| *s) },
            cuGraphConditionalHandleCreate: unsafe { lib.get(b"cuGraphConditionalHandleCreate\0").ok().map(|s| *s) },
            cuGraphAddNode: unsafe { lib.get(b"cuGraphAddNode\0").ok().map(|s| *s) },
            cuGraphAddChildGraphNode: unsafe { lib.get(b"cuGraphAddChildGraphNode\0").ok().map(|s| *s) },
            cuStreamBeginCaptureToGraph: unsafe { lib.get(b"cuStreamBeginCaptureToGraph\0").ok().map(|s| *s) },
            cuGetErrorString: unsafe { lib.get(b"cuGetErrorString\0").ok().map(|s| *s) },
            _lib: lib,
        };

        let rc = unsafe { (drv.cuInit)(0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit failed with code {rc}"));
        }
        Ok(drv)
    }

    pub fn check(&self, rc: CUresult, op: &str) -> Result<()> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        let desc = self
            .cuGetErrorString
            .and_then(|f| {
                let mut p: *const c_char = std::ptr::null();
                if unsafe { f(rc, &mut p) } == CUDA_SUCCESS && !p.is_null() {
                    Some(unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() })
                } else {
                    None
                }
            })
            .unwrap_or_else(|| format!("error code {rc}"));
        Err(Error::Gpu {
            backend: "cuda",
            message: format!("{op} failed: {desc}"),
        })
    }

    pub fn get_function(&self, module: CUmodule, name: &str) -> Result<CUfunction> {
        let cname = CString::new(name).unwrap();
        let mut func: CUfunction = std::ptr::null_mut();
        self.check(unsafe { (self.cuModuleGetFunction)(&mut func, module, cname.as_ptr()) }, name)?;
        Ok(func)
    }
}
