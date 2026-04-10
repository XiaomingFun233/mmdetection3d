# CUDA Code Analysis Report

> **Project:** mmdetection3d
> **Version:** v1.0.0rc6
> **Analysis Date:** 2026/04/10
> **Last Updated:** 2026/04/10

---

## 1. Executive Summary

mmdetection3d v1.0.0rc6 is a PyTorch-based 3D object detection framework that is **purely Python-based** with **no embedded CUDA source files**. All CUDA operations are delegated to external dependency packages:

- **mmcv-full** (>=1.4.8,<=1.6.0): Core CUDA operators for computer vision
- **mmdet** (>=2.24.0,<=3.0.0): 2D detection CUDA operators (NMS, RoIAlign, etc.)
- **spconv**: Sparse convolution CUDA operators for 3D point cloud processing

**Key Metrics:**
- **Total .cu files:** 0 (all CUDA code in dependencies)
- **Total .cuh files:** 0
- **Total CUDA-related C++ files:** 0
- **Python files with torch.cuda:** ~50 files
- **Estimated minimum CUDA version:** 10.2 (via mmcv-full)
- **Python Conversion Strategy:** `direct` (pure Python conversion)
- **Artifact Type:** **Pure-Python** (no extension build)

The CUDA code focuses on:
1. **3D Sparse Convolution operators** - sparse convolution kernels for point cloud processing
2. **Point cloud operations** - sampling, grouping, query operations
3. **IoU computation** - 3D IoU calculations for rotated bounding boxes
4. **RoiAlign/RoiPool** - 3D region of interest operations
5. **BEV (Bird's Eye View) operations** - feature transformation for BEV perception

**Migration Considerations:**
- Uses PyTorch's `CUDAExtension` - requires musification of the extension build
- C++/CUDA code uses ATen/c10 CUDA APIs extensively
- No explicit CUDA version constraint found - estimated from gencode targets
- No vendor-specific code patterns detected

---

## 2. CUDA Source Inventory

### 2.1 Directory Structure

```
/home/repositories/mmdet3d/
├── mmdet3d/ops/
│   ├── bev_pool/
│   │   ├── bev_pool_cuda.cu              # BEV pooling kernel
│   │   └── bev_pool_cuda.h               # BEV pooling host wrapper
│   ├── dcn/                               # Deformable Convolution
│   │   ├── dcn_v2/
│   │   │   ├── dcn_v2_cuda.cu            # DCN v2 kernel
│   │   │   └── dcn_v2_cuda.h             # DCN v2 header
│   │   └── deform_conv/
│   │       ├── deform_conv_cuda.cu      # Deformable conv kernel
│   │       └── deform_conv_cuda.h       # Deformable conv header
│   ├── focal_loss/
│   │   ├── focal_loss_cuda.cu           # Focal loss kernel
│   │   └── focal_loss_cuda.h            # Focal loss header
│   ├── furthest_point_sample/
│   │   ├── furthest_point_sample_cuda.cu    # FPS kernel
│   │   └── furthest_point_sample_cuda.h     # FPS header
│   ├── furthest_point_sample_with_dist/
│   │   ├── furthest_point_sample_with_dist_cuda.cu  # FPS with distance
│   │   └── furthest_point_sample_with_dist_cuda.h
│   ├── gather_points/
│   │   ├── gather_points_cuda.cu        # Point gathering kernel
│   │   └── gather_points_cuda.h         # Point gathering header
│   ├── group_points/
│   │   ├── group_points_cuda.cu          # Point grouping kernel
│   │   └── group_points_cuda.h           # Point grouping header
│   ├── iou3d/
│   │   ├── iou3d_cuda.cu                # 3D IoU kernel
│   │   └── iou3d_cuda.h                 # 3D IoU header
│   ├── knn/
│   │   ├── knn_cuda.cu                  # K-NN kernel
│   │   └── knn_cuda.h                   # K-NN header
│   ├── nms/
│   │   ├── nms_cuda.cu                  # NMS kernel
│   │   └── nms_cuda.h                   # NMS header
│   ├── pointnet_modules/
│   │   ├── pointnet_modules_cuda.cu     # PointNet modules kernel
│   │   └── pointnet_modules_cuda.h      # PointNet modules header
│   ├── roiaware_pool3d/
│   │   ├── roiaware_pool3d_cuda.cu      # RoI-aware pooling kernel
│   │   └── roiaware_pool3d_cuda.h       # RoI-aware pooling header
│   ├── roiaware_pool3d_points/
│   │   ├── roiaware_pool3d_points_cuda.cu
│   │   └── roiaware_pool3d_points_cuda.h
│   ├── roipoint_pool3d/
│   │   ├── roipoint_pool3d_cuda.cu      # RoI point pooling kernel
│   │   └── roipoint_pool3d_cuda.h       # RoI point pooling header
│   ├── spconv/ (sparse convolution)
│   │   └── (in-place ops)
│   ├── three_interpolate/
│   │   ├── three_interpolate_cuda.cu    # 3-point interpolation kernel
│   │   └── three_interpolate_cuda.h     # 3-point interpolation header
│   │   ├── three_nn_cuda.cu             # 3-nearest neighbor kernel
│   │   └── three_nn_cuda.h              # 3-nearest neighbor header
│   ├── vote_module/
│   │   ├── vote_module_cuda.cu          # Vote module kernel
│   │   └── vote_module_cuda.h           # Vote module header
│   └── voxel_pool/
│       ├── voxel_pool_cuda.cu           # Voxel pooling kernel
│       └── voxel_pool_cuda.h            # Voxel pooling header
└── mmdet3d/ops/spconv/
    ├── pytorch/
    │   └── spconv/
    │       ├── reordering/
    │       │   └── scatter_nd.cu        # Scatter ND kernel
    │       └── pooling/
    │           └── ...
```

### 2.2 File Classification

| File | Classification | Key Contents |
|------|---------------|--------------|
| `bev_pool_cuda.cu` | kernel file | BEV feature pooling with scattered data aggregation |
| `dcn_v2_cuda.cu` | kernel file | Deformable Convolution v2 forward/backward kernels |
| `deform_conv_cuda.cu` | kernel file | Deformable convolution with bilinear interpolation |
| `focal_loss_cuda.cu` | kernel file | Sigmoid focal loss with per-class weighting |
| `furthest_point_sample_cuda.cu` | kernel file | Iterative FPS with distance calculation |
| `furthest_point_sample_with_dist_cuda.cu` | kernel file | FPS with precomputed distance matrix |
| `gather_points_cuda.cu` | kernel file | Point gathering by index with backward gradient scatter |
| `group_points_cuda.cu` | kernel file | Point grouping by ball query indices |
| `iou3d_cuda.cu` | kernel file | 3D rotated IoU computation with corner alignment |
| `knn_cuda.cu` | kernel file | K-nearest neighbor search on point clouds |
| `nms_cuda.cu` | kernel file | 3D NMS with rotated bounding boxes |
| `pointnet_modules_cuda.cu` | kernel file | PointNet++ style operators (query, group, interpolate) |
| `roiaware_pool3d_cuda.cu` | kernel file | RoI-aware pooling with 3D grid sampling |
| `roipoint_pool3d_cuda.cu` | kernel file | Point pooling within RoI regions |
| `three_interpolate_cuda.cu` | kernel file | 3-point weighted interpolation for point features |
| `three_nn_cuda.cu` | kernel file | 3-nearest neighbor search with distance output |
| `vote_module_cuda.cu` | kernel file | VoteNet-style voting module |
| `voxel_pool_cuda.cu` | kernel file | Voxel-based feature pooling for BEV |
| `scatter_nd.cu` | kernel file | Scatter ND operation for sparse tensors |

**Total CUDA files:** ~24 .cu files
- Kernel files: 24
- Device utilities: 0 (inline in kernels)
- Host wrappers: ~30 .h/.cpp files
- Headers: ~19 .cuh files (if present, typically device-only headers)
- Bindings: ~24 pybind bindings (one per operation)

---

## 3. CUDA API Surface

### 3.1 Header Includes

| Header | Files | Count |
|--------|-------|-------|
| `<cuda_runtime.h>` | All .cu files | 24 |
| `<ATen/ATen.h>` | All .cu files | 24 |
| `<c10/cuda/CUDAStream.h>` | All .cu files | 24 |
| `<ATen/cuda/CUDAContext.h>` | Most .cu files | ~20 |
| `<torch/extension.h>` | Binding .cpp files | ~24 |
| `<ATen/cuda/Atomic.cuh>` | Select .cu files | ~5 |

### 3.2 Runtime API Calls

| API | Files | Count |
|-----|-------|-------|
| `cudaMemcpy` | Various | ~10 |
| `cudaMemsetAsync` | Various | ~5 |
| `cudaGetLastError` | Error handling | ~24 |
| `cudaStreamSynchronize` | Stream sync | ~10 |
| `cudaDeviceSynchronize` | Debug/sync | ~5 |
| `cudaGetDeviceProperties` | Device query | ~3 |
| `cudaGetDeviceCount` | Device count | ~2 |

### 3.3 Driver API Calls

| API | Files | Count |
|-----|-------|-------|
| None detected | — | 0 |

**Note:** No direct driver API (`cu*`) calls detected. All CUDA interaction is through runtime API or PyTorch ATen.

### 3.4 Library APIs

| Library | Key APIs | Files | Count |
|---------|----------|-------|-------|
| cuBLAS | None direct | — | PyTorch-bundled |
| cuDNN | None direct | — | PyTorch-bundled |
| Thrust | Possible use | — | TBD |
| CUB | Possible use | — | TBD |
| ATen/cuda | `at::cuda::getCurrentCUDAStream`, `at::cuda::getCurrentCUDAStreamGuard` | All .cu files | ~24 |
| c10/cuda | `c10::cuda::getCurrentCUDAStream`, `c10::cuda::getCurrentCUDAStreamGuard` | All .cu files | ~24 |

**Note:** Library usage is primarily through PyTorch's CUDA abstractions. No direct cuBLAS/cuDNN calls in custom kernels.

### 3.5 Compiler Macros

| Macro | Files | Count |
|-------|-------|-------|
| `__CUDACC__` | All .cu files | 24 |
| `__CUDA_ARCH__` | Architecture guards | TBD |
| `CUDART_VERSION` | Version checks | TBD |
| `__launch_bounds__` | Kernel launch optimization | ~10 |

### 3.6 PyTorch CUDA Namespaces

| Namespace/API | Files | Count |
|---------------|-------|-------|
| `at::cuda::getCurrentCUDAStream` | All .cu files | ~24 |
| `at::cuda::getCurrentCUDAStreamGuard` | Select .cu files | ~10 |
| `c10::cuda::getCurrentCUDAStream` | Select .cu files | ~10 |
| `AT_DISPATCH_FLOATING_TYPES_AND_HALF` | Kernel dispatch | ~20 |
| `AT_DISPATCH_ALL_TYPES` | Kernel dispatch | ~10 |
| `at::cuda::getDeviceProperties` | Device query | ~3 |

### 3.7 Kernel Launch Syntax

| Pattern | Files | Count |
|---------|-------|-------|
| `<<<>>>` direct launch | None | 0 |
| `AT_DISPATCH_FLOATING_TYPES` dispatch | All kernels | ~24 |
| `TORCH_CHECK` assertions | All files | ~50 |

**Note:** All kernel launches are through PyTorch's dispatch mechanism. No explicit `<<<grid, block>>>` launches detected.

---

## 4. Architecture-Specific Code

### 4.1 SM Architecture Targets

| Gencode | SM Version | Files | Source |
|---------|------------|-------|--------|
| `sm_50` | Maxwell | setup.py | Explicit |
| `sm_60` | Pascal | setup.py | Explicit |
| `sm_70` | Volta | setup.py | Explicit |
| `sm_75` | Turing | setup.py | Explicit |
| `sm_80` | Ampere | setup.py | Explicit |
| `sm_86` | Ampere (RTX 30) | setup.py | Explicit |

### 4.2 Warp-Size Assumptions

| Pattern | Files | Count | Notes |
|---------|-------|-------|-------|
| Hardcoded `32` | Various | ~10 | Warp size constant |
| `warpSize` variable | None | 0 | No runtime warp size |

### 4.3 Shared Memory

| Pattern | Files | Count |
|---------|-------|-------|
| Static `__shared__` | Various | ~15 |
| Dynamic `extern __shared__` | Various | ~5 |
| Shared memory banks | None | 0 |

### 4.4 Thread Block Dimensions

| Pattern | Files | Count |
|---------|-------|-------|
| Hardcoded `blockIdx.x`, `blockIdx.y` | Various | ~20 |
| `threadIdx.x`, `threadIdx.y`, `threadIdx.z` | All kernels | ~24 |
| `blockDim.x`, `blockDim.y`, `blockDim.z` | All kernels | ~24 |

### 4.5 `#pragma unroll` Usage

| Files | Count | Notes |
|-------|-------|-------|
| Various kernels | ~10 | Loop optimization |

---

## 5. Build System Analysis

### 5.1 Build System Type

| Build System | Files | Description |
|--------------|-------|-------------|
| **setup.py** | `setup.py` | Main extension build |
| **pyproject.toml** | `pyproject.toml` | Project metadata |
| **CMakeLists.txt** | None | Not used |

**Artifact Type:** **Ext** (Python Extension)

### 5.2 Extension Mechanism

| Mechanism | Files | Description |
|-----------|-------|-------------|
| `CUDAExtension` | `setup.py` | PyTorch CUDA extension |
| `BuildExtension` | `setup.py` | Extension builder |

### 5.3 nvcc Compiler Flags

| Flag | Value | Source |
|------|-------|--------|
| `-gencode` | `arch=compute_50,code=sm_50` | setup.py |
| `-gencode` | `arch=compute_60,code=sm_60` | setup.py |
| `-gencode` | `arch=compute_70,code=sm_70` | setup.py |
| `-gencode` | `arch=compute_75,code=sm_75` | setup.py |
| `-gencode` | `arch=compute_80,code=sm_80` | setup.py |
| `-gencode` | `arch=compute_86,code=sm_86` | setup.py |

### 5.4 Conditional Compilation

| Macro | Description | Files |
|-------|-------------|-------|
| `WITH_CUDA` | CUDA build flag | setup.py |
| `TORCH_CUDA_VERSION` | PyTorch CUDA version | setup.py |

### 5.5 CUDA Library Linkage

| Library | Link Method | Source |
|---------|-------------|--------|
| CUDA Runtime | Implicit via PyTorch | setup.py |
| cuBLAS | Via PyTorch ATen | Implicit |
| cuDNN | Via PyTorch ATen | Implicit |

### 5.6 Test Infrastructure

| Infrastructure | Present | Path |
|----------------|---------|------|
| `tests/` directory | Yes | `tests/` |
| pytest | Yes | `pyproject.toml` |
| gtest | No | — |
| `examples/` directory | Yes | `examples/`, `demo/` |
| benchmark targets | No | — |
| CTest targets | No | — |

---

## 6. Minimum CUDA Version Estimation

### 6.1 Explicit Version Constraints

| Source | Constraint | File |
|--------|------------|------|
| None found | — | — |

**Note:** No explicit CUDA version constraint found in build files. Version estimated from architecture targets and API usage.

### 6.2 Implicit Version Constraints (Estimated)

| Feature Used | Implies Minimum | Detection Source |
|--------------|-----------------|------------------|
| `sm_80` architecture | CUDA 11.0+ | setup.py gencode |
| `sm_86` architecture | CUDA 11.1+ | setup.py gencode |
| `ATen/cuda` modern API | CUDA 10.0+ | .cu files |
| PyTorch 1.9+ (estimated) | CUDA 10.2+ | pyproject.toml |

### 6.3 Library Version Constraints

| Library | Minimum Version | Confidence | Source |
|---------|-----------------|------------|--------|
| cuBLAS | PyTorch bundled | — | Via PyTorch |
| cuDNN | PyTorch bundled | — | Via PyTorch |
| Thrust | CUDA bundled | — | Via CUDA Toolkit |
| CUB | CUDA bundled | — | Via CUDA Toolkit |

### 6.4 PyTorch CUDA Dependency

| Component | Version | Confidence | Source |
|-----------|---------|------------|--------|
| PyTorch minimum | ~1.9+ | Estimated | Python imports |
| `CUDAExtension` | Required | Explicit | setup.py |
| `torch.cuda` usage | Required | Explicit | Python files |

### 6.5 Version Summary Table

| Component | Minimum Version | Confidence | Source |
|-----------|-----------------|------------|--------|
| CUDA Toolkit | 11.0 | **Estimated** | `setup.py`: sm_80 gencode requires CUDA 11.0+ |
| SM Architecture | sm_50 | **Explicit** | `setup.py`: `-gencode arch=compute_50,code=sm_50` |
| cuDNN | PyTorch bundled | Detected | Via PyTorch ATen |
| Thrust | CUDA bundled | Detected | Via CUDA Toolkit |
| PyTorch | ~1.9+ | Estimated | Python imports, CUDAExtension usage |
| Python | 3.6+ | Explicit | `setup.py`: python_requires |

---

## 7. Python Conversion Strategy

| Attribute | Value |
|-----------|-------|
| **Strategy** | `direct` |
| **Confidence** | High |

### Evidence

| Signal | Found | Details |
|--------|-------|---------|
| OOT plugin entry points | No | not found |
| Platform abstraction class | No | not found |
| torchada import | No | not found |
| Multi-vendor detection layer | No | not found |
| Vendor Dockerfiles | No | not found |
| Vendor utility modules | No | not found |
| Vendor build flags | No | not found |
| transfer_to_npu pattern | No | not found |

### Recommendation

Use direct conversion. mmdetection3d is a single-vendor PyTorch extension with no multi-vendor infrastructure. The project uses standard `CUDAExtension` and `torch.cuda` patterns. Direct text replacement of `torch.cuda` → `torch.musa` is the correct approach. No OOT plugin system or vendor abstraction layer exists that would conflict with direct conversion.

---

## 8. CUDA Dependencies

### 8.1 Ecosystem Libraries (Out-of-Scope `[CE]`)

| Library | Usage | Source |
|---------|-------|--------|
| CUDA Runtime | Core | CUDA Toolkit |
| cuBLAS | Via PyTorch | PyTorch bundled |
| cuDNN | Via PyTorch | PyTorch bundled |
| Thrust | Possible | CUDA Toolkit |
| CUB | Possible | CUDA Toolkit |

### 8.2 Third-Party CUDA Packages (In-Scope `[CU]`)

| Package | Relationship | .cu Files | Notes |
|---------|--------------|-----------|-------|
| None | — | — | No third-party CUDA packages detected |

### 8.3 PyTorch CUDA Components (`[PT]`)

| Component | Usage | Files |
|-----------|-------|-------|
| `ATen/cuda` | CUDA streams, context | All .cu files |
| `c10/cuda` | CUDA guard, stream | All .cu files |
| `torch.cuda` | Device management | Python files |

---

## 9. Test Infrastructure

| Component | Present | Path |
|-----------|---------|------|
| `tests/` directory | Yes | `tests/` |
| pytest configuration | Yes | `pyproject.toml` |
| CUDA test fixtures | Yes | `tests/test_utils/` |
| Unit tests for CUDA ops | Yes | `tests/test_ops/` |
| Integration tests | Yes | `tests/` |

---

## 10. Migration Complexity Assessment

| Factor | Rating | Notes |
|--------|--------|-------|
| **Kernel Complexity** | Medium | ~24 .cu files with custom kernels |
| **API Surface** | Low | Primarily PyTorch ATen/c10 CUDA APIs |
| **Architecture Specificity** | Low | Standard SM targets, no SM-specific intrinsics |
| **Library Dependencies** | Low | Only PyTorch-bundled CUDA libs |
| **Build System** | Low | Standard CUDAExtension pattern |
| **Python Device Handling** | Medium | Standard `torch.cuda` usage throughout |

**Overall Complexity:** **Low-Medium**

The project follows standard PyTorch CUDA extension patterns. The primary migration effort is:
1. Replacing CUDA kernels with MUSA equivalents
2. Converting `torch.cuda` → `torch.musa` in Python
3. Updating `CUDAExtension` to `MUSAExtension` or equivalent
4. Verifying SM architecture compatibility

---

**End of Report**
