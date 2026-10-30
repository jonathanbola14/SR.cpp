# Backend Implementation Details

How each compute backend is implemented in upscaler-lib.

---

## Backend Architecture

All backends implement the `Backend` interface:

```cpp
class Backend {
public:
    virtual ~Backend() = default;
    virtual bool init(int device_id) = 0;
    virtual void shutdown() = 0;
    virtual bool build_graph(const Model& model) = 0;
    virtual bool execute(const Tensor& input, Tensor& output) = 0;
    virtual bool execute_async(const Tensor& input, Tensor& output) = 0;
    virtual void wait() = 0;
    virtual void cancel() = 0;
    virtual DeviceInfo get_device_info(int device_id) = 0;
    virtual std::vector<DeviceInfo> enumerate_devices() = 0;
};
```

---

## Vulkan Backend (`device/vulkan/`)

### Files
- `vulkan_backend.cpp` - Main implementation
- `vulkan_kernels.comp` - SPIR-V compute shaders

### Initialization
```cpp
bool VulkanBackend::init(int device_id) {
    // 1. Create Vulkan instance with required extensions
    //    VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2
    //    VK_KHR_EXTERNAL_MEMORY_CAPABILITIES
    
    // 2. Enumerate physical devices
    // 3. Select device by device_id
    // 4. Create logical device with compute queue
    // 5. Create command pool, descriptor pool
    // 6. Initialize GGML Vulkan backend
    ggml_backend_t ggml_backend = ggml_backend_vulkan_init(device_id);
    
    // 7. Create pipeline cache
    // 8. Compile/load compute shaders
}
```

### Graph Building
```cpp
bool VulkanBackend::build_graph(const Model& model) {
    // 1. Create GGML context with Vulkan backend
    struct ggml_context* ctx = ggml_init({
        .mem_size = model.ggml_mem_size,
        .mem_buffer = nullptr,
        .no_alloc = true,
    });
    
    // 2. Build graph using GGML operations
    //    ggml_build_forward_expand(ctx, output_tensor);
    
    // 3. Allocate graph buffers on GPU
    //    ggml_gallocr_alloc(graph_allocator, graph);
    
    // 4. Record command buffer for execution
    //    vkCmdBindPipeline, vkCmdDispatch
}
```

### Execution
```cpp
bool VulkanBackend::execute(const Tensor& input, Tensor& output) {
    // 1. Update input tensor data (staging buffer → device)
    // 2. Submit command buffer
    // 3. Wait for fence
    // 4. Read output (device → staging → host)
}
```

### Async Execution
```cpp
bool VulkanBackend::execute_async(const Tensor& input, Tensor& output) {
    // 1. Update input
    // 2. Submit command buffer (no wait)
    // 3. Store fence for wait()
}

void VulkanBackend::wait() {
    // Wait on stored fence
    vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
}
```

### Shaders
Compute shaders in SPIR-V for custom operations:
```glsl
// vulkan_kernels.comp
#version 450
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0) buffer InputBuffer { float data[]; } input;
layout(set = 0, binding = 1) buffer OutputBuffer { float data[]; } output;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < size) {
        output.data[idx] = process(input.data[idx]);
    }
}
```

### Memory Management
- **Device-local memory**: Model weights, intermediate tensors
- **Host-visible staging buffers**: Input/output transfer
- **Memory pooling**: Reuse allocations via GGML allocator

---

## CUDA Backend (`device/cuda/`)

### Files
- `cuda_backend.cpp` - Main implementation
- `cuda_kernels.cu` - CUDA kernels

### Initialization
```cpp
bool CudaBackend::init(int device_id) {
    // 1. cudaSetDevice(device_id)
    // 2. cudaGetDeviceProperties() - query compute capability
    // 3. Initialize GGML CUDA backend
    ggml_backend_t ggml_backend = ggml_backend_cuda_init(device_id);
    
    // 4. Create CUDA stream for async execution
    cudaStreamCreate(&stream);
    
    // 5. Allocate workspace buffers
    // 6. Compile JIT kernels if needed
}
```

### Graph Building
```cpp
bool CudaBackend::build_graph(const Model& model) {
    // GGML handles most graph building
    // Custom: tensor core optimization for GEMM
    
    // For matrix multiplications:
    // - Use WMMA (warp matrix multiply accumulate) on tensor cores
    // - FP16 accumulation with FP32 output
    // - Automatic layout transformation (NHWC ↔ NCHW)
}
```

### Execution
```cpp
bool CudaBackend::execute(const Tensor& input, Tensor& output) {
    // 1. cudaMemcpyAsync input to device (stream)
    // 2. ggml_graph_compute_async(graph, stream)
    // 3. cudaMemcpyAsync output to host (stream)
    // 4. cudaStreamSynchronize(stream)
}
```

### Tensor Core Utilization
```cpp
// Automatic for supported operations (GEMM, convolutions)
// Requires: Compute capability 7.0+ (Volta)
// FP16 tensor cores: 64 FP16 ops/cycle per tensor core
// TF32 tensor cores: 128 TF32 ops/cycle (Ampere+)
```

### Async Execution
```cpp
bool CudaBackend::execute_async(const Tensor& input, Tensor& output) {
    // 1. Submit to stream
    // 2. Record event for completion
}

void CudaBackend::wait() {
    cudaEventSynchronize(completion_event);
}

void CudaBackend::cancel() {
    // CUDA doesn't support true cancellation mid-kernel
    // Best effort: cudaStreamDestroy + recreate
}
```

---

## Metal Backend (`device/metal/`)

### Files
- `metal_backend.mm` - Objective-C++ implementation
- `metal_kernels.metal` - Metal Shading Language

### Initialization
```cpp
bool MetalBackend::init(int device_id) {
    // 1. MTLCreateSystemDefaultDevice()
    // 2. Create command queue
    // 3. Initialize GGML Metal backend
    ggml_backend_t ggml_backend = ggml_backend_metal_init();
    
    // 4. Create compute pipeline states
    // 5. Allocate unified memory buffers
}
```

### Unified Memory Advantage
```cpp
// Metal on Apple Silicon uses unified memory
// No explicit host↔device copies needed!
// 
// Buffer creation:
id<MTLBuffer> buffer = [device newBufferWithLength:size 
                                         options:MTLResourceStorageModeShared];
// CPU and GPU access same memory (cache coherent)
```

### Graph Building
```cpp
bool MetalBackend::build_graph(const Model& model) {
    // 1. Create MTLComputePipelineState for each unique kernel
    // 2. Encode graph as sequence of compute passes
    // 3. Use argument buffers for efficient resource binding
}
```

### Execution
```cpp
bool MetalBackend::execute(const Tensor& input, Tensor& output) {
    // 1. Commit command buffer
    // 2. Wait for completion (CPU-GPU sync)
    //    [commandBuffer waitUntilCompleted];
}
```

### Async Execution
```cpp
bool MetalBackend::execute_async(const Tensor& input, Tensor& output) {
    // 1. Enqueue command buffer
    // 2. Add completion handler
    __block dispatch_semaphore_t sema = dispatch_semaphore_create(0);
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> buf) {
        dispatch_semaphore_signal(sema);
    }];
    [commandBuffer commit];
    // Store semaphore for wait()
}

void MetalBackend::wait() {
    dispatch_semaphore_wait(sema, DISPATCH_TIME_FOREVER);
}
```

---

## CPU Backend (`device/cpu/`)

### Files
- `cpu_backend.cpp` - Main implementation
- `cpu_kernels.cpp` - Optimized CPU kernels

### Initialization
```cpp
bool CpuBackend::init(int device_id) {
    // 1. Initialize GGML CPU backend
    ggml_backend_t ggml_backend = ggml_backend_cpu_init();
    
    // 2. Set thread count from global config
    ggml_backend_cpu_set_n_threads(ggml_backend, num_threads);
    
    // 3. Query CPU features (AVX2, AVX512, NEON, etc.)
    // 4. Select optimized kernel variants
}
```

### Graph Building
```cpp
bool CpuBackend::build_graph(const Model& model) {
    // GGML CPU backend handles graph building
    // Uses ggml_backend_cpu for all operations
}
```

### Execution
```cpp
bool CpuBackend::execute(const Tensor& input, Tensor& output) {
    // 1. Copy input to GGML tensor
    // 2. ggml_graph_compute(graph)
    // 3. Copy output from GGML tensor
}
```

### Threading
```cpp
// OpenMP parallelization in GGML kernels
#pragma omp parallel for num_threads(num_threads)
for (int i = 0; i < N; i++) {
    // Vectorized with AVX2/AVX512/NEON intrinsics
}
```

### Quantization Support
- **Q4_K, Q5_K, Q8_0**: Dequantize on-the-fly during compute
- **SIMD optimized**: AVX2 VNNI, AVX512 VNNI, NEON dot product
- **Performance**: ~2-4× faster than FP32 for quantized models

---

## OpenCL Backend (`device/opencl/`)

### Status: Experimental

### Files
- `opencl_backend.cpp`
- `kernels.cl`

### Implementation Notes
```cpp
bool OpenCLBackend::init(int device_id) {
    // 1. clGetPlatformIDs → clGetDeviceIDs
    // 2. clCreateContext, clCreateCommandQueue
    // 3. Compile OpenCL C kernels
    // 4. Initialize GGML OpenCL backend (if available)
    //    Otherwise: custom kernel execution
}
```

### Limitations
- Higher CPU overhead than native backends
- Kernel compilation at runtime (or pre-compiled SPIR-V)
- Less optimized than vendor-specific backends

---

## SYCL Backend (`device/sycl/`)

### Status: Experimental

### Files
- `sycl_backend.cpp`
- `kernels.hpp` (SYCL kernel templates)

### Implementation Notes
```cpp
bool SyclBackend::init(int device_id) {
    // 1. sycl::queue queue(device_selector);
    // 2. Initialize GGML SYCL backend (if available)
    //    Or use oneAPI DPC++ / hipSYCL directly
}
```

### Supported Implementations
| Implementation | Vendor | Status |
|----------------|--------|--------|
| Intel oneAPI DPC++ | Intel GPU/CPU | Best support |
| hipSYCL | AMD/NVIDIA/CPU | Good |
| triSYCL | CPU (reference) | Basic |

---

## Backend Selection Logic

```cpp
// device/backend_manager.cpp
Backend* create_backend(upscaler_backend_type type, int device_id) {
    switch (type) {
        case UPSCALER_BACKEND_AUTO:
            return select_best_backend(device_id);
        case UPSCALER_BACKEND_VULKAN:
            return new VulkanBackend();
        case UPSCALER_BACKEND_CUDA:
            return new CudaBackend();
        case UPSCALER_BACKEND_METAL:
            return new MetalBackend();
        case UPSCALER_BACKEND_CPU:
            return new CpuBackend();
        case UPSCALER_BACKEND_OPENCL:
            return new OpenCLBackend();
        case UPSCALER_BACKEND_SYCL:
            return new SyclBackend();
        default:
            return nullptr;
    }
}

Backend* select_best_backend(int device_id) {
    // Priority order:
    // 1. Vulkan (cross-platform, good performance)
    // 2. CUDA (NVIDIA, best performance)
    // 3. Metal (macOS, unified memory)
    // 4. CPU (always available)
    
    if (vulkan_available()) return new VulkanBackend();
    if (cuda_available()) return new CudaBackend();
    if (metal_available()) return new MetalBackend();
    return new CpuBackend();
}
```

---

## Adding a New Backend

### 1. Create Backend Class
```cpp
// device/newbackend/newbackend_backend.cpp
#include "backend.h"

namespace upscaler::device {

class NewBackend : public Backend {
public:
    bool init(int device_id) override;
    void shutdown() override;
    bool build_graph(const Model& model) override;
    bool execute(const Tensor& input, Tensor& output) override;
    bool execute_async(const Tensor& input, Tensor& output) override;
    void wait() override;
    void cancel() override;
    DeviceInfo get_device_info(int device_id) override;
    std::vector<DeviceInfo> enumerate_devices() override;
};

} // namespace upscaler::device
```

### 2. Register
```cpp
// device/backend_registry.cpp
REGISTER_BACKEND(UPSCALER_BACKEND_NEWBACKEND, NewBackend);
```

### 3. Add CMake
```cmake
# device/CMakeLists.txt
if(UPSCALER_NEWBACKEND)
    add_subdirectory(newbackend)
    target_link_libraries(upscaler_core PRIVATE upscaler_newbackend)
endif()
```

### 4. Add CMake Option
```cmake
# Root CMakeLists.txt
option(UPSCALER_NEWBACKEND "Enable NewBackend support" OFF)
```

---

## Backend Performance Characteristics

| Aspect | Vulkan | CUDA | Metal | CPU |
|--------|--------|------|-------|-----|
| **Init Time** | Medium | Fast | Fast | Fastest |
| **Graph Build** | Medium | Fast | Fast | Fast |
| **Execute (small)** | Fast | Fastest | Fast | Slow |
| **Execute (large)** | Fast | Fastest | Fast | Very Slow |
| **Memory Copy** | Staging buffers | Async copy | Unified (fast) | N/A |
| **Multi-GPU** | ✅ | ✅ | Limited | N/A |
| **Quantization** | ✅ | ✅ | ✅ | ✅ |
| **Tensor Cores** | ❌ | ✅ | ✅ | ❌ |

---

## Debugging Backends

### Vulkan
```bash
# Validation layers
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
export VK_LAYER_SETTINGS=validation_settings.txt

# RenderDoc for capture
renderdoc_cmd capture ./upscaler-minimal model.gguf input.ppm
```

### CUDA
```bash
# Compute Sanitizer
compute-sanitizer ./upscaler-minimal model.gguf input.ppm

# Nsight Systems/Compute
nsight-systems ./upscaler-minimal model.gguf input.ppm
```

### Metal
```bash
# Metal debugger in Xcode
# Or command line:
MTL_DEBUG_LAYER=1 ./upscaler-minimal model.gguf input.ppm
```

### CPU
```bash
# GDB + OpenMP
export OMP_DISPLAY_ENV=TRUE
gdb ./upscaler-minimal
```