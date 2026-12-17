//! Dynamic runtime bridge to NVIDIA OptiX 7.4+ (ABI 55) AI Denoiser via CUDA Driver API.
//!
//! Zero compile-time CUDA/OptiX SDK dependency: loads `libcuda.so.1` and `libnvoptix.so.1`
//! (or `nvcuda.dll` / `nvoptix.dll` on Windows) dynamically at runtime via `libloading` and
//! falls back cleanly when an NVIDIA GPU or OptiX runtime is absent.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use glam::Vec3;
use libloading::{Library, Symbol};

const OPTIX_ABI_VERSION: c_int = 55;
const OPTIX_FN_TABLE_LEN: usize = 43;
const OPTIX_SUCCESS: c_int = 0;
const CUDA_SUCCESS: c_int = 0;

const OPTIX_DENOISER_MODEL_KIND_HDR: c_uint = 0x2323;
const OPTIX_DENOISER_ALPHA_MODE_COPY: c_uint = 0;
const OPTIX_PIXEL_FORMAT_FLOAT4: c_uint = 0x2204;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuStream = *mut c_void;
type CuDevicePtr = u64;

type OptixResult = c_int;
type OptixDeviceContext = *mut c_void;
type OptixDenoiser = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct OptixDenoiserOptions {
    guide_albedo: c_uint,
    guide_normal: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OptixDenoiserSizes {
    state_size_in_bytes: usize,
    with_overlap_scratch_size_in_bytes: usize,
    without_overlap_scratch_size_in_bytes: usize,
    overlap_window_size_in_pixels: c_uint,
    _pad: c_uint,
    compute_average_color_size_in_bytes: usize,
    compute_intensity_size_in_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OptixImage2D {
    data: CuDevicePtr,
    width: c_uint,
    height: c_uint,
    row_stride_in_bytes: c_uint,
    pixel_stride_in_bytes: c_uint,
    format: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OptixDenoiserGuideLayer {
    albedo: OptixImage2D,
    normal: OptixImage2D,
    flow: OptixImage2D,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OptixDenoiserLayer {
    input: OptixImage2D,
    previous_output: OptixImage2D,
    output: OptixImage2D,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OptixDenoiserParams {
    denoise_alpha: c_uint,
    _pad0: c_uint,
    hdr_intensity: CuDevicePtr,
    blend_factor: f32,
    _pad1: c_uint,
    hdr_average_color: CuDevicePtr,
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type FnCuCtxDestroy = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxPushCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxPopCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;

type FnOptixQueryFunctionTable = unsafe extern "C" fn(
    c_int,
    c_uint,
    *const c_void,
    *const c_void,
    *mut *const c_void,
    usize,
) -> OptixResult;
type FnOptixGetErrorName = unsafe extern "C" fn(OptixResult) -> *const c_char;
type FnOptixDeviceContextCreate =
    unsafe extern "C" fn(CuContext, *const c_void, *mut OptixDeviceContext) -> OptixResult;
type FnOptixDeviceContextDestroy = unsafe extern "C" fn(OptixDeviceContext) -> OptixResult;
type FnOptixDenoiserCreate = unsafe extern "C" fn(
    OptixDeviceContext,
    c_uint,
    *const OptixDenoiserOptions,
    *mut OptixDenoiser,
) -> OptixResult;
type FnOptixDenoiserDestroy = unsafe extern "C" fn(OptixDenoiser) -> OptixResult;
type FnOptixDenoiserComputeMemoryResources = unsafe extern "C" fn(
    OptixDenoiser,
    c_uint,
    c_uint,
    *mut OptixDenoiserSizes,
) -> OptixResult;
type FnOptixDenoiserSetup = unsafe extern "C" fn(
    OptixDenoiser,
    CuStream,
    c_uint,
    c_uint,
    CuDevicePtr,
    usize,
    CuDevicePtr,
    usize,
) -> OptixResult;
type FnOptixDenoiserInvoke = unsafe extern "C" fn(
    OptixDenoiser,
    CuStream,
    *const OptixDenoiserParams,
    CuDevicePtr,
    usize,
    *const OptixDenoiserGuideLayer,
    *const OptixDenoiserLayer,
    c_uint,
    c_uint,
    c_uint,
    CuDevicePtr,
    usize,
) -> OptixResult;
type FnOptixDenoiserComputeIntensity = unsafe extern "C" fn(
    OptixDenoiser,
    CuStream,
    *const OptixImage2D,
    CuDevicePtr,
    CuDevicePtr,
    usize,
) -> OptixResult;

#[derive(Clone, Copy)]
struct CudaApi {
    ctx_destroy: FnCuCtxDestroy,
    ctx_push: FnCuCtxPushCurrent,
    ctx_pop: FnCuCtxPopCurrent,
    stream_create: FnCuStreamCreate,
    stream_destroy: FnCuStreamDestroy,
    stream_sync: FnCuStreamSynchronize,
    mem_alloc: FnCuMemAlloc,
    mem_free: FnCuMemFree,
    memcpy_htod: FnCuMemcpyHtoD,
    memcpy_dtoh: FnCuMemcpyDtoH,
}

struct OptixApi {
    get_error_name: FnOptixGetErrorName,
    dev_ctx_destroy: FnOptixDeviceContextDestroy,
    denoiser_destroy: FnOptixDenoiserDestroy,
    denoiser_mem: FnOptixDenoiserComputeMemoryResources,
    denoiser_setup: FnOptixDenoiserSetup,
    denoiser_invoke: FnOptixDenoiserInvoke,
    denoiser_intensity: FnOptixDenoiserComputeIntensity,
}

struct CtxGuard {
    api: CudaApi,
    active: bool,
}

impl CtxGuard {
    fn push(api: CudaApi, ctx: CuContext) -> Result<Self, String> {
        let rc = unsafe { (api.ctx_push)(ctx) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuCtxPushCurrent failed with code {rc}"));
        }
        Ok(Self { api, active: true })
    }
}

impl Drop for CtxGuard {
    fn drop(&mut self) {
        if self.active {
            let mut popped: CuContext = null_mut();
            unsafe {
                let _ = (self.api.ctx_pop)(&mut popped);
            }
        }
    }
}

/// Checks once whether NVIDIA CUDA + OptiX AI Denoiser runtime libraries are loadable.
pub fn is_optix_runtime_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| probe_optix_runtime().is_ok())
}

fn load_cuda_library() -> Result<Library, String> {
    #[cfg(target_os = "windows")]
    let candidates = ["nvcuda.dll"];
    #[cfg(not(target_os = "windows"))]
    let candidates = ["libcuda.so.1", "libcuda.so"];

    for name in candidates {
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Ok(lib);
        }
    }
    Err("NVIDIA CUDA driver library (libcuda) not found".to_string())
}

fn load_optix_library() -> Result<Library, String> {
    #[cfg(target_os = "windows")]
    let candidates = ["nvoptix.dll"];
    #[cfg(not(target_os = "windows"))]
    let candidates = ["libnvoptix.so.1", "libnvoptix.so"];

    for name in candidates {
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Ok(lib);
        }
    }
    Err("NVIDIA OptiX runtime library (libnvoptix) not found".to_string())
}

fn query_optix_table(optix_lib: &Library) -> Result<[*const c_void; OPTIX_FN_TABLE_LEN], String> {
    let query: Symbol<FnOptixQueryFunctionTable> = unsafe {
        optix_lib
            .get(b"optixQueryFunctionTable\0")
            .map_err(|e| format!("optixQueryFunctionTable missing: {e}"))?
    };
    let mut table: [*const c_void; OPTIX_FN_TABLE_LEN] = [null(); OPTIX_FN_TABLE_LEN];
    let rc = unsafe {
        query(
            OPTIX_ABI_VERSION,
            0,
            null(),
            null(),
            table.as_mut_ptr(),
            std::mem::size_of_val(&table),
        )
    };
    if rc != OPTIX_SUCCESS {
        return Err(format!("optixQueryFunctionTable(ABI {OPTIX_ABI_VERSION}) failed: {rc}"));
    }
    Ok(table)
}

fn probe_optix_runtime() -> Result<(), String> {
    let cuda_lib = load_cuda_library()?;
    let optix_lib = load_optix_library()?;

    let cu_init: Symbol<FnCuInit> = unsafe {
        cuda_lib
            .get(b"cuInit\0")
            .map_err(|e| format!("cuInit missing: {e}"))?
    };
    let rc = unsafe { cu_init(0) };
    if rc != CUDA_SUCCESS {
        return Err(format!("cuInit(0) failed with CUDA error {rc}"));
    }
    let _table = query_optix_table(&optix_lib)?;
    Ok(())
}

unsafe fn table_fn<F: Copy>(table: &[*const c_void; OPTIX_FN_TABLE_LEN], idx: usize) -> Result<F, String> {
    let ptr = *table
        .get(idx)
        .ok_or_else(|| format!("OptiX table index {idx} out of bounds"))?;
    if ptr.is_null() {
        return Err(format!("OptiX table slot {idx} is null"));
    }
    Ok(std::mem::transmute_copy::<*const c_void, F>(&ptr))
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    let sym: Symbol<T> = lib
        .get(name)
        .map_err(|e| format!("CUDA symbol missing: {e}"))?;
    Ok(*sym)
}

fn optix_err_msg(api: &OptixApi, label: &str, code: OptixResult) -> String {
    let name = unsafe {
        let ptr = (api.get_error_name)(code);
        if ptr.is_null() {
            "UNKNOWN_OPTIX_ERROR".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    format!("{label} failed: {name} ({code})")
}

/// Persistent GPU context and buffers for hardware NVIDIA OptiX AI Denoiser.
pub struct OptixDenoiserBackend {
    width: u32,
    height: u32,
    padded_bpr: u32,
    img_bytes: usize,
    state_size: usize,
    scratch_size: usize,

    cuda_api: CudaApi,
    optix_api: OptixApi,
    cu_ctx: CuContext,
    cu_stream: CuStream,
    optix_ctx: OptixDeviceContext,
    denoiser: OptixDenoiser,

    state_buf: CuDevicePtr,
    scratch_buf: CuDevicePtr,
    intensity_buf: CuDevicePtr,
    in_buf: CuDevicePtr,
    albedo_buf: CuDevicePtr,
    normal_buf: CuDevicePtr,
    out_buf: CuDevicePtr,

    cam_normals_scratch: Vec<u8>,

    // Keep libraries LAST so CUDA/OptiX handles are always destroyed before unloading.
    _optix_lib: Library,
    _cuda_lib: Library,
}

impl OptixDenoiserBackend {
    /// Initializes CUDA + OptiX AI Denoiser (`HDR` model with Albedo & Normal guides).
    pub fn new(width: u32, height: u32, padded_bpr: u32) -> Result<Self, String> {
        let cuda_lib = load_cuda_library()?;
        let optix_lib = load_optix_library()?;

        let cu_init: FnCuInit = unsafe { load_sym(&cuda_lib, b"cuInit\0")? };
        let cu_dev_get: FnCuDeviceGet = unsafe { load_sym(&cuda_lib, b"cuDeviceGet\0")? };
        let cu_ctx_create: FnCuCtxCreate = unsafe { load_sym(&cuda_lib, b"cuCtxCreate_v2\0")? };
        let cuda_api = CudaApi {
            ctx_destroy: unsafe { load_sym(&cuda_lib, b"cuCtxDestroy_v2\0")? },
            ctx_push: unsafe { load_sym(&cuda_lib, b"cuCtxPushCurrent_v2\0")? },
            ctx_pop: unsafe { load_sym(&cuda_lib, b"cuCtxPopCurrent_v2\0")? },
            stream_create: unsafe { load_sym(&cuda_lib, b"cuStreamCreate\0")? },
            stream_destroy: unsafe { load_sym(&cuda_lib, b"cuStreamDestroy_v2\0")? },
            stream_sync: unsafe { load_sym(&cuda_lib, b"cuStreamSynchronize\0")? },
            mem_alloc: unsafe { load_sym(&cuda_lib, b"cuMemAlloc_v2\0")? },
            mem_free: unsafe { load_sym(&cuda_lib, b"cuMemFree_v2\0")? },
            memcpy_htod: unsafe { load_sym(&cuda_lib, b"cuMemcpyHtoD_v2\0")? },
            memcpy_dtoh: unsafe { load_sym(&cuda_lib, b"cuMemcpyDtoH_v2\0")? },
        };

        let rc = unsafe { cu_init(0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit(0) failed: {rc}"));
        }

        let mut cu_dev: CuDevice = 0;
        let rc = unsafe { cu_dev_get(&mut cu_dev, 0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuDeviceGet(0) failed: {rc}"));
        }

        let mut cu_ctx: CuContext = null_mut();
        let rc = unsafe { cu_ctx_create(&mut cu_ctx, 0, cu_dev) };
        if rc != CUDA_SUCCESS || cu_ctx.is_null() {
            return Err(format!("cuCtxCreate_v2 failed: {rc}"));
        }

        // Balance `cuCtxCreate_v2`'s push so the thread isn't left bound to a new context.
        let mut initial_pop: CuContext = null_mut();
        unsafe {
            let _ = (cuda_api.ctx_pop)(&mut initial_pop);
        }

        let table = query_optix_table(&optix_lib)?;
        let dev_ctx_create: FnOptixDeviceContextCreate = unsafe { table_fn(&table, 2)? };
        let denoiser_create: FnOptixDenoiserCreate = unsafe { table_fn(&table, 35)? };

        let optix_api = OptixApi {
            get_error_name: unsafe { table_fn(&table, 0)? },
            dev_ctx_destroy: unsafe { table_fn(&table, 3)? },
            denoiser_destroy: unsafe { table_fn(&table, 36)? },
            denoiser_mem: unsafe { table_fn(&table, 37)? },
            denoiser_setup: unsafe { table_fn(&table, 38)? },
            denoiser_invoke: unsafe { table_fn(&table, 39)? },
            denoiser_intensity: unsafe { table_fn(&table, 40)? },
        };

        let (cu_stream, optix_ctx, denoiser) = {
            let _guard = match CtxGuard::push(cuda_api, cu_ctx) {
                Ok(g) => g,
                Err(e) => {
                    unsafe {
                        let _ = (cuda_api.ctx_destroy)(cu_ctx);
                    }
                    return Err(e);
                }
            };

            let mut stream: CuStream = null_mut();
            let rc = unsafe { (cuda_api.stream_create)(&mut stream, 0) };
            if rc != CUDA_SUCCESS {
                unsafe {
                    let _ = (cuda_api.ctx_destroy)(cu_ctx);
                }
                return Err(format!("cuStreamCreate failed: {rc}"));
            }

            let mut octx: OptixDeviceContext = null_mut();
            let rc = unsafe { dev_ctx_create(cu_ctx, null(), &mut octx) };
            if rc != OPTIX_SUCCESS {
                unsafe {
                    let _ = (cuda_api.stream_destroy)(stream);
                    let _ = (cuda_api.ctx_destroy)(cu_ctx);
                }
                return Err(optix_err_msg(&optix_api, "optixDeviceContextCreate", rc));
            }

            let opts = OptixDenoiserOptions {
                guide_albedo: 1,
                guide_normal: 1,
            };
            let mut den: OptixDenoiser = null_mut();
            let rc = unsafe { denoiser_create(octx, OPTIX_DENOISER_MODEL_KIND_HDR, &opts, &mut den) };
            if rc != OPTIX_SUCCESS {
                unsafe {
                    let _ = (optix_api.dev_ctx_destroy)(octx);
                    let _ = (cuda_api.stream_destroy)(stream);
                    let _ = (cuda_api.ctx_destroy)(cu_ctx);
                }
                return Err(optix_err_msg(&optix_api, "optixDenoiserCreate", rc));
            }
            (stream, octx, den)
        };

        let mut backend = Self {
            width: 0,
            height: 0,
            padded_bpr: 0,
            img_bytes: 0,
            state_size: 0,
            scratch_size: 0,
            cuda_api,
            optix_api,
            cu_ctx,
            cu_stream,
            optix_ctx,
            denoiser,
            state_buf: 0,
            scratch_buf: 0,
            intensity_buf: 0,
            in_buf: 0,
            albedo_buf: 0,
            normal_buf: 0,
            out_buf: 0,
            cam_normals_scratch: Vec::new(),
            _optix_lib: optix_lib,
            _cuda_lib: cuda_lib,
        };

        backend.resize(width, height, padded_bpr)?;
        Ok(backend)
    }

    fn alloc_dev(&self, size: usize) -> Result<CuDevicePtr, String> {
        let mut ptr: CuDevicePtr = 0;
        let rc = unsafe { (self.cuda_api.mem_alloc)(&mut ptr, size.max(16)) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemAlloc_v2({size} bytes) failed: {rc}"));
        }
        Ok(ptr)
    }

    fn free_dev(&self, ptr: &mut CuDevicePtr) {
        if *ptr != 0 {
            unsafe {
                let _ = (self.cuda_api.mem_free)(*ptr);
            }
            *ptr = 0;
        }
    }

    fn free_all_buffers(&mut self) {
        let mut s = self.state_buf;
        let mut sc = self.scratch_buf;
        let mut int = self.intensity_buf;
        let mut ib = self.in_buf;
        let mut ab = self.albedo_buf;
        let mut nb = self.normal_buf;
        let mut ob = self.out_buf;
        self.free_dev(&mut s);
        self.free_dev(&mut sc);
        self.free_dev(&mut int);
        self.free_dev(&mut ib);
        self.free_dev(&mut ab);
        self.free_dev(&mut nb);
        self.free_dev(&mut ob);
        self.state_buf = 0;
        self.scratch_buf = 0;
        self.intensity_buf = 0;
        self.in_buf = 0;
        self.albedo_buf = 0;
        self.normal_buf = 0;
        self.out_buf = 0;
    }

    /// Reallocates denoiser scratch/state/image buffers and invokes `optixDenoiserSetup` when needed.
    pub fn resize(&mut self, width: u32, height: u32, padded_bpr: u32) -> Result<(), String> {
        if self.width == width && self.height == height && self.padded_bpr == padded_bpr {
            return Ok(());
        }

        let _guard = CtxGuard::push(self.cuda_api, self.cu_ctx)?;
        self.free_all_buffers();

        let mut sizes = OptixDenoiserSizes::default();
        let rc = unsafe { (self.optix_api.denoiser_mem)(self.denoiser, width, height, &mut sizes) };
        if rc != OPTIX_SUCCESS {
            return Err(optix_err_msg(
                &self.optix_api,
                "optixDenoiserComputeMemoryResources",
                rc,
            ));
        }

        let state_size = sizes.state_size_in_bytes.max(16);
        let scratch_size = sizes
            .without_overlap_scratch_size_in_bytes
            .max(sizes.compute_intensity_size_in_bytes)
            .max(16);
        let img_bytes = (padded_bpr as usize) * (height as usize);

        self.state_buf = self.alloc_dev(state_size)?;
        self.scratch_buf = self.alloc_dev(scratch_size)?;
        self.intensity_buf = self.alloc_dev(16)?;
        self.in_buf = self.alloc_dev(img_bytes)?;
        self.albedo_buf = self.alloc_dev(img_bytes)?;
        self.normal_buf = self.alloc_dev(img_bytes)?;
        self.out_buf = self.alloc_dev(img_bytes)?;

        let rc = unsafe {
            (self.optix_api.denoiser_setup)(
                self.denoiser,
                self.cu_stream,
                width,
                height,
                self.state_buf,
                state_size,
                self.scratch_buf,
                scratch_size,
            )
        };
        if rc != OPTIX_SUCCESS {
            return Err(optix_err_msg(&self.optix_api, "optixDenoiserSetup", rc));
        }

        self.width = width;
        self.height = height;
        self.padded_bpr = padded_bpr;
        self.img_bytes = img_bytes;
        self.state_size = state_size;
        self.scratch_size = scratch_size;
        self.cam_normals_scratch.resize(img_bytes, 0);
        Ok(())
    }

    fn make_image(&self, data: CuDevicePtr) -> OptixImage2D {
        OptixImage2D {
            data,
            width: self.width,
            height: self.height,
            row_stride_in_bytes: self.padded_bpr,
            pixel_stride_in_bytes: 16,
            format: OPTIX_PIXEL_FORMAT_FLOAT4,
        }
    }

    /// Executes NVIDIA OptiX AI Denoising (`HDR` + Albedo + Camera-Space Normal guides)
    /// on `Rgba32Float` staging buffers with `padded_bpr` row stride.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_rgba32f(
        &mut self,
        beauty_bytes: &[u8],
        albedo_bytes: &[u8],
        normal_bytes: &[u8],
        cam_right: Vec3,
        cam_up: Vec3,
        cam_fwd: Vec3,
        out_bytes: &mut [u8],
    ) -> Result<(), String> {
        if beauty_bytes.len() < self.img_bytes
            || albedo_bytes.len() < self.img_bytes
            || normal_bytes.len() < self.img_bytes
            || out_bytes.len() < self.img_bytes
        {
            return Err("OptiX staging buffer smaller than image byte size".to_string());
        }

        // Convert world-space normals into camera-space normals as expected by OptiX Denoiser.
        let w = self.width as usize;
        let h = self.height as usize;
        let bpr = self.padded_bpr as usize;
        self.cam_normals_scratch.fill(0);
        for row in 0..h {
            let row_off = row * bpr;
            let src_row = &normal_bytes[row_off..row_off + w * 16];
            let dst_row = &mut self.cam_normals_scratch[row_off..row_off + w * 16];
            let src_f32: &[f32] = bytemuck::cast_slice(src_row);
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst_row);
            for p in 0..w {
                let i = p * 4;
                let nx = src_f32[i];
                let ny = src_f32[i + 1];
                let nz = src_f32[i + 2];
                if nx.is_finite() && ny.is_finite() && nz.is_finite() {
                    let wn = Vec3::new(nx, ny, nz);
                    dst_f32[i] = wn.dot(cam_right);
                    dst_f32[i + 1] = wn.dot(cam_up);
                    dst_f32[i + 2] = -wn.dot(cam_fwd);
                }
                dst_f32[i + 3] = 0.0;
            }
        }

        let _guard = CtxGuard::push(self.cuda_api, self.cu_ctx)?;

        for (dev_ptr, src) in [
            (self.in_buf, beauty_bytes),
            (self.albedo_buf, albedo_bytes),
            (self.normal_buf, self.cam_normals_scratch.as_slice()),
        ] {
            let rc = unsafe {
                (self.cuda_api.memcpy_htod)(dev_ptr, src.as_ptr().cast(), self.img_bytes)
            };
            if rc != CUDA_SUCCESS {
                return Err(format!("cuMemcpyHtoD_v2 failed: {rc}"));
            }
        }

        let in_img = self.make_image(self.in_buf);
        let rc = unsafe {
            (self.optix_api.denoiser_intensity)(
                self.denoiser,
                self.cu_stream,
                &in_img,
                self.intensity_buf,
                self.scratch_buf,
                self.scratch_size,
            )
        };
        if rc != OPTIX_SUCCESS {
            return Err(optix_err_msg(
                &self.optix_api,
                "optixDenoiserComputeIntensity",
                rc,
            ));
        }

        let guide = OptixDenoiserGuideLayer {
            albedo: self.make_image(self.albedo_buf),
            normal: self.make_image(self.normal_buf),
            flow: OptixImage2D::default(),
        };
        let layer = OptixDenoiserLayer {
            input: in_img,
            previous_output: OptixImage2D::default(),
            output: self.make_image(self.out_buf),
        };
        let params = OptixDenoiserParams {
            denoise_alpha: OPTIX_DENOISER_ALPHA_MODE_COPY,
            _pad0: 0,
            hdr_intensity: self.intensity_buf,
            blend_factor: 0.0,
            _pad1: 0,
            hdr_average_color: 0,
        };

        let rc = unsafe {
            (self.optix_api.denoiser_invoke)(
                self.denoiser,
                self.cu_stream,
                &params,
                self.state_buf,
                self.state_size,
                &guide,
                &layer,
                1,
                0,
                0,
                self.scratch_buf,
                self.scratch_size,
            )
        };
        if rc != OPTIX_SUCCESS {
            return Err(optix_err_msg(&self.optix_api, "optixDenoiserInvoke", rc));
        }

        let rc = unsafe { (self.cuda_api.stream_sync)(self.cu_stream) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuStreamSynchronize failed: {rc}"));
        }

        let rc = unsafe {
            (self.cuda_api.memcpy_dtoh)(
                out_bytes.as_mut_ptr().cast(),
                self.out_buf,
                self.img_bytes,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemcpyDtoH_v2 failed: {rc}"));
        }

        // Sanitize denoised HDR channels against negative or non-finite values.
        for row in 0..h {
            let row_off = row * bpr;
            let row_slice = &mut out_bytes[row_off..row_off + w * 16];
            let f32s: &mut [f32] = bytemuck::cast_slice_mut(row_slice);
            for p in 0..w {
                let i = p * 4;
                for c in 0..3 {
                    let v = f32s[i + c];
                    f32s[i + c] = if v.is_finite() { v.max(0.0) } else { 0.0 };
                }
                f32s[i + 3] = 1.0;
            }
        }

        Ok(())
    }
}

impl Drop for OptixDenoiserBackend {
    fn drop(&mut self) {
        if let Ok(_guard) = CtxGuard::push(self.cuda_api, self.cu_ctx) {
            self.free_all_buffers();
            unsafe {
                if !self.denoiser.is_null() {
                    let _ = (self.optix_api.denoiser_destroy)(self.denoiser);
                }
                if !self.optix_ctx.is_null() {
                    let _ = (self.optix_api.dev_ctx_destroy)(self.optix_ctx);
                }
                if !self.cu_stream.is_null() {
                    let _ = (self.cuda_api.stream_destroy)(self.cu_stream);
                }
            }
        }
        unsafe {
            if !self.cu_ctx.is_null() {
                let _ = (self.cuda_api.ctx_destroy)(self.cu_ctx);
            }
        }
    }
}
