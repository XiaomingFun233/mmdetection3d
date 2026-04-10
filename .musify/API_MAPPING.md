# CUDA-to-MUSA API Mapping Reference

> **Project:** mmdetection3d v1.0.0rc6
> **Generated:** 2026/04/10

---

## 1. Python API Mapping

### 1.1 torch.cuda → torch.musa

| CUDA API | MUSA API | Notes |
|----------|----------|-------|
| `torch.cuda.is_available()` | `torch.musa.is_available()` | Device availability check |
| `torch.cuda.device_count()` | `torch.musa.device_count()` | Device count |
| `torch.cuda.current_device()` | `torch.musa.current_device()` | Current device index |
| `torch.cuda.set_device(idx)` | `torch.musa.set_device(idx)` | Set active device |
| `torch.cuda.get_device_name(idx)` | `torch.musa.get_device_name(idx)` | Device name |
| `torch.cuda.get_device_properties(idx)` | `torch.musa.get_device_properties(idx)` | Device properties |
| `torch.cuda.synchronize()` | `torch.musa.synchronize()` | Synchronize device |
| `torch.cuda.empty_cache()` | `torch.musa.empty_cache()` | Clear memory cache |
| `torch.cuda.memory_allocated()` | `torch.musa.memory_allocated()` | Memory stats |
| `torch.cuda.memory_reserved()` | `torch.musa.memory_reserved()` | Memory stats |
| `torch.cuda.max_memory_allocated()` | `torch.musa.max_memory_allocated()` | Memory stats |
| `torch.cuda.Stream()` | `torch.musa.Stream()` | CUDA stream |
| `torch.cuda.Event()` | `torch.musa.Event()` | CUDA event |

### 1.2 Tensor Device Methods

| CUDA Pattern | MUSA Pattern | Notes |
|--------------|--------------|-------|
| `.cuda()` | `.musa()` | Move tensor to GPU |
| `.to('cuda')` | `.to('musa')` | Device string |
| `.to('cuda:0')` | `.to('musa:0')` | Device string with index |
| `.to(device='cuda')` | `.to(device='musa')` | Device argument |
| `torch.device('cuda')` | `torch.device('musa')` | Device object |
| `torch.device('cuda:0')` | `torch.device('musa:0')` | Device object with index |

### 1.3 Module Device Methods

| CUDA Pattern | MUSA Pattern | Notes |
|--------------|--------------|-------|
| `model.cuda()` | `model.musa()` | Move model to GPU |
| `model.to('cuda')` | `model.to('musa')` | Device string |

---

## 2. C++ API Mapping

### 2.1 ATen CUDA Namespace

| CUDA API | MUSA API | Notes |
|----------|----------|-------|
| `at::cuda::getCurrentCUDAStream()` | `at::musa::getCurrentMUSAStream()` | Get current stream |
| `at::cuda::getCurrentCUDAStreamGuard()` | `at::musa::getCurrentMUSAStreamGuard()` | Stream guard |
| `at::cuda::getDeviceProperties()` | `at::musa::getDeviceProperties()` | Device properties |
| `at::cuda::getCurrentDevice()` | `at::musa::getCurrentDevice()` | Current device |
| `at::cuda::setDevice()` | `at::musa::setDevice()` | Set device |
| `at::cuda::device_count()` | `at::musa::device_count()` | Device count |
| `at::cuda::is_available()` | `at::musa::is_available()` | Availability check |
| `at::cuda::Atomic.cuh` | `at::musa/Atomic.muh` | Atomic operations |

### 2.2 c10 CUDA Namespace

| CUDA API | MUSA API | Notes |
|----------|----------|-------|
| `c10::cuda::getCurrentCUDAStream()` | `c10::musa::getCurrentMUSAStream()` | Get current stream |
| `c10::cuda::getCurrentCUDAStreamGuard()` | `c10::musa::getCurrentMUSAStreamGuard()` | Stream guard |
| `c10::cuda::CUDAStream` | `c10::musa::MUSAStream` | Stream class |
| `c10::cuda::CUDAStreamGuard` | `c10::musa::MUSAStreamGuard` | Stream guard |

### 2.3 CUDA Runtime API

| CUDA API | MUSA API | Notes |
|----------|----------|-------|
| `cudaMalloc` | `muMalloc` | Memory allocation |
| `cudaFree` | `muFree` | Memory free |
| `cudaMemcpy` | `muMemcpy` | Memory copy |
| `cudaMemcpyAsync` | `muMemcpyAsync` | Async memory copy |
| `cudaMemset` | `muMemset` | Memory set |
| `cudaMemsetAsync` | `muMemsetAsync` | Async memory set |
| `cudaGetLastError` | `muGetLastError` | Get last error |
| `cudaGetErrorString` | `muGetErrorString` | Error string |
| `cudaStreamSynchronize` | `muStreamSynchronize` | Stream sync |
| `cudaDeviceSynchronize` | `muDeviceSynchronize` | Device sync |
| `cudaGetDeviceProperties` | `muGetDeviceProperties` | Device properties |
| `cudaGetDeviceCount` | `muGetDeviceCount` | Device count |
| `cudaSetDevice` | `muSetDevice` | Set device |
| `cudaGetDevice` | `muGetDevice` | Get device |

---

## 3. Header File Mapping

| CUDA Header | MUSA Header | Notes |
|-------------|-------------|-------|
| `cuda_runtime.h` | `musa_runtime.h` | Runtime API |
| `cuda_runtime_api.h` | `musa_runtime_api.h` | Runtime API |
| `device_launch_parameters.h` | `device_launch_parameters.h` | Same name (MUSA compatible) |
| `ATen/cuda/CUDAContext.h` | `ATen/musa/MUSAContext.h` | ATen context |
| `ATen/cuda/CUDAStream.h` | `ATen/musa/MUSAStream.h` | ATen stream |
| `ATen/cuda/Atomic.cuh` | `ATen/musa/Atomic.muh` | Atomic operations |
| `c10/cuda/CUDAStream.h` | `c10/musa/MUSAStream.h` | c10 stream |
| `c10/cuda/CUDAGuard.h` | `c10/musa/MUSAGuard.h` | Device guard |
| `torch/extension.h` | `torch/extension.h` | Same (uses ATen internally) |

---

## 4. Build System Mapping

### 4.1 setup.py

| CUDA Pattern | MUSA Pattern | Notes |
|--------------|--------------|-------|
| `CUDAExtension` | `MUSAExtension` | From `torch_musa.utils` |
| `BuildExtension` | `BuildExtension` | Same (from torch.utils.cpp_extension) |
| `nvcc` compiler | `mcc` compiler | MUSA compiler |
| `--gencode arch=compute_X` | `--gencode arch=compute_X` | Architecture flags (different SM values) |

### 4.2 SM Architecture Mapping

| CUDA SM | MUSA SM | Notes |
|---------|---------|-------|
| `sm_50` | `mp_21` | Maxwell → MUSA equivalent |
| `sm_60` | `mp_21` | Pascal → MUSA equivalent |
| `sm_70` | `mp_21` | Volta → MUSA equivalent |
| `sm_75` | `mp_21` | Turing → MUSA equivalent |
| `sm_80` | `mp_21` | Ampere → MUSA equivalent |
| `sm_86` | `mp_21` | Ampere RTX30 → MUSA equivalent |

**Note:** MUSA SDK uses unified `mp_21` architecture for S5000/S4000 GPUs.

### 4.3 Compiler Flags

| CUDA Flag | MUSA Flag | Notes |
|-----------|-----------|-------|
| `--ptxas-options=-v` | Same | Verbose output |
| `--expt-relaxed-constexpr` | Same | Constexpr relaxation |
| `--use_fast_math` | Same | Fast math |
| `-O3` | `-O3` | Optimization level |

---

## 5. File Extension Mapping

| CUDA Extension | MUSA Extension | Notes |
|----------------|----------------|-------|
| `.cu` | `.mu` | Kernel source |
| `.cuh` | `.muh` | Kernel header |
| `.cpp` | `.cpp` | Host code (unchanged) |
| `.h` | `.h` | Header (unchanged) |

---

## 6. Kernel Code Mapping

### 6.1 Function Qualifiers

| CUDA Qualifier | MUSA Qualifier | Notes |
|----------------|----------------|-------|
| `__global__` | `__global__` | Kernel function (same) |
| `__device__` | `__device__` | Device function (same) |
| `__host__` | `__host__` | Host function (same) |
| `__shared__` | `__shared__` | Shared memory (same) |
| `__constant__` | `__constant__` | Constant memory (same) |

### 6.2 Built-in Variables

| CUDA Variable | MUSA Variable | Notes |
|---------------|---------------|-------|
| `threadIdx` | `threadIdx` | Thread index (same) |
| `blockIdx` | `blockIdx` | Block index (same) |
| `blockDim` | `blockDim` | Block dimension (same) |
| `gridDim` | `gridDim` | Grid dimension (same) |
| `warpSize` | `warpSize` | **Different value!** |

**CRITICAL: Warp Size Difference**
- CUDA warpSize = 32
- MUSA warpSize = 64

All kernels with hardcoded `32` for warp operations must be updated to `64` or use `warpSize` variable.

### 6.3 Kernel Launch

| CUDA Launch | MUSA Launch | Notes |
|-------------|-------------|-------|
| `kernel<<<grid, block>>>(args)` | `kernel<<<grid, block>>>(args)` | Same syntax |
| `cudaLaunchKernel` | `muLaunchKernel` | Low-level API |

---

## 7. Dispatch Macros

| CUDA Macro | MUSA Macro | Notes |
|------------|------------|-------|
| `AT_DISPATCH_FLOATING_TYPES` | Same | Type dispatch (unchanged) |
| `AT_DISPATCH_FLOATING_TYPES_AND_HALF` | Same | Type dispatch with half |
| `AT_DISPATCH_ALL_TYPES` | Same | All types dispatch |
| `TORCH_CHECK` | Same | Assertion (unchanged) |

---

## 8. Third-Party Dependencies

mmdetection3d has no third-party CUDA packages requiring migration. All CUDA code is self-contained.

---

**End of Mapping Reference**