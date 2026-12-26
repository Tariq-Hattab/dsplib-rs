// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

// OpenCL pipeline of the continuous wavelet transform. VkFFT plans and executes
// the Fourier transforms.

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

struct BufferBudget {
    uint64_t limit, allocated = 0;
    uint32_t max_buffers, buffers = 0;
};
static thread_local BufferBudget *construction_budget = nullptr;

// Limits the device memory and the number of buffers of one plan. VkFFT has no allocator
// callback, so the macro below sends the buffer allocations of vkFFT.h through this function.
// Released bytes are never subtracted, so the limit on the total also limits peak memory.
static cl_mem bounded_buffer(cl_context context, cl_mem_flags flags, size_t size, void *host,
                             cl_int *status) {
    auto *budget = construction_budget;
    if (!budget || budget->buffers >= budget->max_buffers ||
        size > budget->limit - budget->allocated) {
        if (status)
            *status = CL_MEM_OBJECT_ALLOCATION_FAILURE;
        return nullptr;
    }
    cl_mem memory = clCreateBuffer(context, flags, size, host, status);
    if (memory) {
        budget->allocated += size;
        ++budget->buffers;
    }
    return memory;
}
struct BudgetScope {
    BufferBudget *previous;
    explicit BudgetScope(BufferBudget *budget) : previous(construction_budget) {
        construction_budget = budget;
    }
    ~BudgetScope() { construction_budget = previous; }
};
#define VKFFT_BACKEND 3
#define clCreateBuffer bounded_buffer
#include <vkFFT.h>
#undef clCreateBuffer

extern "C" {
struct DsplibOpenClInfo {
    uint64_t global_bytes, max_allocation_bytes, allocation_total_bytes;
    uint8_t uuid[16];
    char name[256];
};
}

static int find_device(uint32_t platform_index, uint32_t device_index, cl_platform_id &platform,
                       cl_device_id &device) {
    cl_uint count = 0;
    cl_int code = clGetPlatformIDs(0, nullptr, &count);
    if (code != CL_SUCCESS)
        return code;
    if (count > 1024 || platform_index >= count)
        return CL_INVALID_PLATFORM;
    std::vector<cl_platform_id> platforms(count);
    if ((code = clGetPlatformIDs(count, platforms.data(), nullptr)) != CL_SUCCESS)
        return code;
    platform = platforms[platform_index];
    if ((code = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &count)) != CL_SUCCESS)
        return code;
    if (count > 1024 || device_index >= count)
        return CL_INVALID_DEVICE;
    std::vector<cl_device_id> devices(count);
    if ((code = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, count, devices.data(), nullptr)) !=
        CL_SUCCESS)
        return code;
    device = devices[device_index];
    return CL_SUCCESS;
}

extern "C" int dsplib_opencl_platform_count(uint32_t *count) {
    return clGetPlatformIDs(0, nullptr, count);
}
extern "C" int dsplib_opencl_device_count(uint32_t platform_index, uint32_t *count) {
    cl_platform_id platform;
    cl_device_id device;
    int code = find_device(platform_index, 0, platform, device);
    if (code != CL_SUCCESS)
        return code;
    return clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, count);
}
extern "C" int dsplib_opencl_info(uint32_t platform_index, uint32_t device_index,
                                  DsplibOpenClInfo *info) {
    cl_platform_id platform;
    cl_device_id device;
    int code = find_device(platform_index, device_index, platform, device);
    if (code != CL_SUCCESS)
        return code;
    cl_device_fp_config fp64 = 0;
    if ((code = clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64,
                                nullptr)) != CL_SUCCESS)
        return code;
    if (!fp64)
        return CL_INVALID_OPERATION;
    if ((code = clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(info->name), info->name, nullptr)) !=
        CL_SUCCESS)
        return code;
    if ((code = clGetDeviceInfo(device, CL_DEVICE_UUID_KHR, sizeof(info->uuid), info->uuid,
                                nullptr)) != CL_SUCCESS)
        return code;
    if ((code = clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(info->global_bytes),
                                &info->global_bytes, nullptr)) != CL_SUCCESS)
        return code;
    return clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(info->max_allocation_bytes),
                           &info->max_allocation_bytes, nullptr);
}

static const char *product_source = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__kernel void wavelet_product(__global const double2* spectrum,
    __global const double2* responses, __global double2* product,
    ulong n, ulong scales, ulong offset, ulong count, ulong channels, ulong total) {
    ulong i=get_global_id(0);
    if (i<total) {
        ulong row=i/n, f=row%scales, c=row/scales;
        if (f<count && c<channels) {
            double2 a=spectrum[c*n+i%n], b=responses[(offset+f)*n+i%n];
            product[i]=(double2)(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
        } else { product[i]=(double2)(0.0,0.0); }
    }
}
__kernel void compact_coefficients(__global const double2* product,
    __global double2* output, ulong n, ulong samples, ulong pad, ulong total, double reciprocal) {
    ulong i=get_global_id(0);
    if (i<total) { double2 a=product[(i/samples)*n+pad+i%samples]; output[i]=a*reciprocal; }
}
)CLC";

struct MappedPages {
    cl_mem memory = nullptr;
    void *pointer = nullptr;
    size_t bytes = 0;
};
struct OutputSlot {
    cl_mem product = nullptr, compact = nullptr;
    MappedPages host;
    cl_event compute_start = nullptr, compute_end = nullptr, copied = nullptr;
};
static int wait_event(cl_event event) { return event ? clWaitForEvents(1, &event) : CL_SUCCESS; }
static int release_event(cl_event &event) {
    if (!event)
        return CL_SUCCESS;
    int code = clReleaseEvent(event);
    event = nullptr;
    return code;
}
static bool multiply(uint64_t a, uint64_t b, uint64_t &output) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
        return false;
    output = a * b;
    return output <= std::numeric_limits<size_t>::max();
}
struct OpenClPlan {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue compute = nullptr, upload = nullptr, download = nullptr;
    cl_mem spectrum = nullptr, responses = nullptr, temporary = nullptr;
    MappedPages input_host, response_host;
    std::vector<OutputSlot> slots;
    cl_program program = nullptr;
    cl_kernel product_kernel = nullptr, compact_kernel = nullptr;
    VkFFTApplication forward = {}, inverse = {};
    pfUINT spectrum_bytes = 0, response_bytes = 0, product_bytes = 0, output_bytes = 0;
    uint64_t n = 0, samples = 0, pad = 0, channels = 0, scales = 0, resident = 0;
    size_t threads = 0;
    bool forward_created = false, inverse_created = false;
    cl_event last_use = nullptr, input_copied = nullptr, response_copied = nullptr;

    int drain() {
        int first = CL_SUCCESS;
        for (cl_command_queue queue : {upload, compute, download})
            if (queue) {
                int code = clFlush(queue);
                if (first == CL_SUCCESS && code != CL_SUCCESS)
                    first = code;
            }
        for (cl_command_queue queue : {upload, compute, download})
            if (queue) {
                int code = clFinish(queue);
                if (first == CL_SUCCESS && code != CL_SUCCESS)
                    first = code;
            }
        return first;
    }
    int map_host_buffer(MappedPages &host, size_t bytes, BufferBudget &budget, uint64_t &host_used,
                        uint64_t host_limit) {
        if (budget.buffers >= budget.max_buffers || bytes > host_limit - host_used)
            return CL_MEM_OBJECT_ALLOCATION_FAILURE;
        int code = CL_SUCCESS;
        host.memory = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes,
                                     nullptr, &code);
        if (code != CL_SUCCESS)
            return code;
        ++budget.buffers;
        host_used += bytes;
        host.bytes = bytes;
        host.pointer = clEnqueueMapBuffer(upload, host.memory, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                                          0, bytes, 0, nullptr, nullptr, &code);
        if (code == CL_SUCCESS)
            std::memset(host.pointer, 0, bytes);
        return code;
    }
    int close() {
        int first = drain();
        // The device may still use the mapped pages if waiting for the queues failed. Keep them.
        if (first != CL_SUCCESS)
            return first;
        auto record = [&first](int code) {
            if (first == CL_SUCCESS && code != CL_SUCCESS)
                first = code;
        };
        if (forward_created) {
            deleteVkFFT(&forward);
            forward_created = false;
        }
        if (inverse_created) {
            deleteVkFFT(&inverse);
            inverse_created = false;
        }
        record(release_event(last_use));
        record(release_event(input_copied));
        record(release_event(response_copied));
        auto unmap = [&](MappedPages &host) {
            if (host.pointer) {
                int code =
                    clEnqueueUnmapMemObject(upload, host.memory, host.pointer, 0, nullptr, nullptr);
                record(code);
                if (code != CL_SUCCESS)
                    return;
                code = clFinish(upload);
                record(code);
                if (code != CL_SUCCESS)
                    return;
                host.pointer = nullptr;
            }
            if (host.memory) {
                record(clReleaseMemObject(host.memory));
                host.memory = nullptr;
            }
        };
        unmap(input_host);
        unmap(response_host);
        for (auto &slot : slots) {
            record(release_event(slot.compute_start));
            record(release_event(slot.compute_end));
            record(release_event(slot.copied));
            unmap(slot.host);
            if (slot.product) {
                record(clReleaseMemObject(slot.product));
                slot.product = nullptr;
            }
            if (slot.compact) {
                record(clReleaseMemObject(slot.compact));
                slot.compact = nullptr;
            }
        }
        if (product_kernel) {
            record(clReleaseKernel(product_kernel));
            product_kernel = nullptr;
        }
        if (compact_kernel) {
            record(clReleaseKernel(compact_kernel));
            compact_kernel = nullptr;
        }
        if (program) {
            record(clReleaseProgram(program));
            program = nullptr;
        }
        for (cl_mem *buffer : {&spectrum, &responses, &temporary})
            if (*buffer) {
                record(clReleaseMemObject(*buffer));
                *buffer = nullptr;
            }
        for (cl_command_queue *queue : {&upload, &compute, &download})
            if (*queue) {
                record(clReleaseCommandQueue(*queue));
                *queue = nullptr;
            }
        if (context) {
            record(clReleaseContext(context));
            context = nullptr;
        }
        return first;
    }
    ~OpenClPlan() {
        int code = close();
        if (code != CL_SUCCESS)
            std::fprintf(
                stderr,
                "OpenCL cleanup failed with error %d. Some OpenCL resources were not released.\n",
                code);
    }
    int fft_plan(VkFFTApplication &application, cl_mem *buffer, pfUINT *bytes, uint64_t batches) {
        VkFFTConfiguration config = {};
        config.FFTdim = 1;
        config.size[0] = n;
        config.numberBatches = batches;
        config.doublePrecision = 1;
        config.normalize = 0;
        config.platform = &platform;
        config.device = &device;
        config.context = &context;
        config.buffer = buffer;
        config.bufferSize = bytes;
        config.userTempBuffer = 1;
        config.tempBuffer = &temporary;
        config.tempBufferSize = &product_bytes;
        return static_cast<int>(initializeVkFFT(&application, config));
    }
    int execute(VkFFTApplication &application, bool inverse_direction, cl_mem *buffer) {
        VkFFTLaunchParams params = {};
        params.commandQueue = &compute;
        params.buffer = buffer;
        return static_cast<int>(VkFFTAppend(&application, inverse_direction ? 1 : -1, &params));
    }
};

extern "C" void *dsplib_opencl_create(uint32_t platform_index, uint32_t device_index,
                                      const uint8_t *uuid, uint64_t n, uint64_t samples,
                                      uint64_t pad, uint64_t channels, uint64_t scales,
                                      uint64_t resident, uint32_t slot_count, uint32_t threads,
                                      uint64_t max_bytes, uint64_t max_pinned_bytes,
                                      uint32_t max_buffers, DsplibOpenClInfo *info, int *error) {
    *error = CL_SUCCESS;
    try {
        auto plan = std::make_unique<OpenClPlan>();
        int code = dsplib_opencl_info(platform_index, device_index, info);
        if (code != CL_SUCCESS || std::memcmp(uuid, info->uuid, 16) != 0) {
            *error = code ? code : CL_INVALID_DEVICE;
            return nullptr;
        }
        uint64_t rows = 0, spectrum_values = 0, response_values = 0, product_values = 0,
                 output_values = 0;
        if (!n || !samples || samples > n || pad > n - samples || !channels || !scales ||
            resident < scales || !slot_count || !threads || !max_buffers ||
            !multiply(channels, scales, rows) || !multiply(channels, n, spectrum_values) ||
            !multiply(resident, n, response_values) || !multiply(rows, n, product_values) ||
            !multiply(rows, samples, output_values) ||
            product_values > std::numeric_limits<size_t>::max() / 16 ||
            response_values > std::numeric_limits<size_t>::max() / 16) {
            *error = CL_INVALID_VALUE;
            return nullptr;
        }
        if ((code = find_device(platform_index, device_index, plan->platform, plan->device)) !=
            CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        plan->n = n;
        plan->samples = samples;
        plan->pad = pad;
        plan->channels = channels;
        plan->scales = scales;
        plan->resident = resident;
        plan->threads = threads;
        plan->spectrum_bytes = spectrum_values * 16;
        plan->response_bytes = response_values * 16;
        plan->product_bytes = product_values * 16;
        plan->output_bytes = output_values * 16;
        for (uint64_t bytes : {plan->spectrum_bytes, plan->response_bytes, plan->product_bytes,
                               plan->output_bytes}) {
            if (bytes > info->max_allocation_bytes) {
                *error = CL_MEM_OBJECT_ALLOCATION_FAILURE;
                return nullptr;
            }
        }
        plan->context = clCreateContext(nullptr, 1, &plan->device, nullptr, nullptr, &code);
        if (code != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        for (cl_command_queue *queue : {&plan->upload, &plan->compute, &plan->download}) {
            *queue =
                clCreateCommandQueue(plan->context, plan->device, CL_QUEUE_PROFILING_ENABLE, &code);
            if (code != CL_SUCCESS) {
                *error = code;
                return nullptr;
            }
        }
        BufferBudget budget{max_bytes, 0, max_buffers, 0};
        BudgetScope scope(&budget);
        struct BufferRequest {
            cl_mem *buffer;
            pfUINT bytes;
        };
        const BufferRequest requests[] = {
            {&plan->spectrum, plan->spectrum_bytes},
            {&plan->responses, plan->response_bytes},
            {&plan->temporary, plan->product_bytes},
        };
        for (const auto &[buffer, bytes] : requests) {
            *buffer = bounded_buffer(plan->context, CL_MEM_READ_WRITE, bytes, nullptr, &code);
            if (code != CL_SUCCESS) {
                *error = code;
                return nullptr;
            }
        }
        uint64_t host_used = 0;
        if ((code = plan->map_host_buffer(plan->input_host, plan->spectrum_bytes, budget, host_used,
                                          max_pinned_bytes)) != CL_SUCCESS ||
            (code = plan->map_host_buffer(plan->response_host, plan->response_bytes, budget,
                                          host_used, max_pinned_bytes)) != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        // Check the slot count against the buffer and pinned-memory limits before resizing.
        if (slot_count > max_buffers / 3 || slot_count > max_pinned_bytes / plan->output_bytes) {
            *error = CL_MEM_OBJECT_ALLOCATION_FAILURE;
            return nullptr;
        }
        plan->slots.resize(slot_count);
        for (auto &slot : plan->slots) {
            slot.product = bounded_buffer(plan->context, CL_MEM_READ_WRITE, plan->product_bytes,
                                          nullptr, &code);
            if (code != CL_SUCCESS) {
                *error = code;
                return nullptr;
            }
            slot.compact = bounded_buffer(plan->context, CL_MEM_READ_WRITE, plan->output_bytes,
                                          nullptr, &code);
            if (code != CL_SUCCESS ||
                (code = plan->map_host_buffer(slot.host, plan->output_bytes, budget, host_used,
                                              max_pinned_bytes)) != CL_SUCCESS) {
                *error = code;
                return nullptr;
            }
        }
        plan->forward_created = true;
        if ((code = plan->fft_plan(plan->forward, &plan->spectrum, &plan->spectrum_bytes,
                                   channels)) != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        plan->inverse_created = true;
        if ((code = plan->fft_plan(plan->inverse, &plan->slots[0].product, &plan->product_bytes,
                                   rows)) != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        plan->program =
            clCreateProgramWithSource(plan->context, 1, &product_source, nullptr, &code);
        if (code != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        code = clBuildProgram(plan->program, 1, &plan->device, "-cl-std=CL1.2", nullptr, nullptr);
        if (code != CL_SUCCESS) {
            char diagnostic[8192] = {};
            int log_code = clGetProgramBuildInfo(plan->program, plan->device, CL_PROGRAM_BUILD_LOG,
                                                 sizeof(diagnostic), diagnostic, nullptr);
            std::fprintf(stderr, "OpenCL build failed with error %d (log status %d): %s\n", code,
                         log_code, diagnostic);
            *error = code;
            return nullptr;
        }
        plan->product_kernel = clCreateKernel(plan->program, "wavelet_product", &code);
        if (code != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        plan->compact_kernel = clCreateKernel(plan->program, "compact_coefficients", &code);
        if (code != CL_SUCCESS) {
            *error = code;
            return nullptr;
        }
        for (cl_kernel kernel : {plan->product_kernel, plan->compact_kernel}) {
            size_t maximum = 0;
            if ((code = clGetKernelWorkGroupInfo(kernel, plan->device, CL_KERNEL_WORK_GROUP_SIZE,
                                                 sizeof(maximum), &maximum, nullptr)) !=
                    CL_SUCCESS ||
                threads > maximum) {
                *error = code ? code : CL_INVALID_WORK_GROUP_SIZE;
                return nullptr;
            }
        }
        info->allocation_total_bytes = budget.allocated;
        return plan.release();
    } catch (const std::bad_alloc &) {
        *error = CL_OUT_OF_HOST_MEMORY;
        return nullptr;
    }
}
extern "C" int dsplib_opencl_host_input(void *pointer, double **output) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    int code = wait_event(plan->input_copied);
    if (code == CL_SUCCESS)
        *output = static_cast<double *>(plan->input_host.pointer);
    return code;
}
extern "C" int dsplib_opencl_host_responses(void *pointer, double **output) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    int code = wait_event(plan->response_copied);
    if (code == CL_SUCCESS)
        *output = static_cast<double *>(plan->response_host.pointer);
    return code;
}
extern "C" int dsplib_opencl_forward(void *pointer) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    int code = release_event(plan->input_copied);
    if (code != CL_SUCCESS)
        return code;
    code = clEnqueueWriteBuffer(plan->upload, plan->spectrum, CL_FALSE, 0, plan->spectrum_bytes,
                                plan->input_host.pointer, plan->last_use ? 1 : 0,
                                plan->last_use ? &plan->last_use : nullptr, &plan->input_copied);
    if (code != CL_SUCCESS)
        return code;
    if ((code = clFlush(plan->upload)) != CL_SUCCESS)
        return code;
    if ((code = clEnqueueBarrierWithWaitList(plan->compute, 1, &plan->input_copied, nullptr)) !=
        CL_SUCCESS)
        return code;
    return plan->execute(plan->forward, false, &plan->spectrum);
}
extern "C" int dsplib_opencl_upload_responses(void *pointer) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    int code = release_event(plan->response_copied);
    if (code != CL_SUCCESS)
        return code;
    code = clEnqueueWriteBuffer(plan->upload, plan->responses, CL_FALSE, 0, plan->response_bytes,
                                plan->response_host.pointer, plan->last_use ? 1 : 0,
                                plan->last_use ? &plan->last_use : nullptr, &plan->response_copied);
    if (code != CL_SUCCESS)
        return code;
    if ((code = clFlush(plan->upload)) != CL_SUCCESS)
        return code;
    return clEnqueueBarrierWithWaitList(plan->compute, 1, &plan->response_copied, nullptr);
}
extern "C" int dsplib_opencl_enqueue(void *pointer, uint32_t slot_index, uint64_t offset,
                                     uint64_t count, uint64_t channels) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    if (slot_index >= plan->slots.size() || count > plan->scales ||
        offset > plan->resident - count || channels > plan->channels)
        return CL_INVALID_VALUE;
    auto &slot = plan->slots[slot_index];
    int code = wait_event(slot.copied);
    if (code != CL_SUCCESS)
        return code;
    for (cl_event *event : {&slot.compute_start, &slot.compute_end, &slot.copied})
        if ((code = release_event(*event)) != CL_SUCCESS)
            return code;
    if ((code = clEnqueueMarkerWithWaitList(plan->compute, 0, nullptr, &slot.compute_start)) !=
        CL_SUCCESS)
        return code;
    cl_ulong n = plan->n, scales = plan->scales, position = offset, valid = count,
             valid_channels = channels, total = plan->product_bytes / 16;
    int arg = 0;
    for (cl_mem *buffer : {&plan->spectrum, &plan->responses, &slot.product}) {
        if ((code = clSetKernelArg(plan->product_kernel, arg++, sizeof(cl_mem), buffer)) !=
            CL_SUCCESS)
            return code;
    }
    for (cl_ulong *value : {&n, &scales, &position, &valid, &valid_channels, &total}) {
        if ((code = clSetKernelArg(plan->product_kernel, arg++, sizeof(cl_ulong), value)) !=
            CL_SUCCESS)
            return code;
    }
    size_t global =
        (static_cast<size_t>(total) + plan->threads - 1) / plan->threads * plan->threads;
    if ((code = clEnqueueNDRangeKernel(plan->compute, plan->product_kernel, 1, nullptr, &global,
                                       &plan->threads, 0, nullptr, nullptr)) != CL_SUCCESS)
        return code;
    if ((code = plan->execute(plan->inverse, true, &slot.product)) != CL_SUCCESS)
        return code;
    cl_ulong samples = plan->samples, pad = plan->pad, output = plan->output_bytes / 16;
    double reciprocal = 1.0 / static_cast<double>(n);
    arg = 0;
    for (cl_mem *buffer : {&slot.product, &slot.compact})
        if ((code = clSetKernelArg(plan->compact_kernel, arg++, sizeof(cl_mem), buffer)) !=
            CL_SUCCESS)
            return code;
    for (cl_ulong *value : {&n, &samples, &pad, &output})
        if ((code = clSetKernelArg(plan->compact_kernel, arg++, sizeof(cl_ulong), value)) !=
            CL_SUCCESS)
            return code;
    if ((code = clSetKernelArg(plan->compact_kernel, arg, sizeof(double), &reciprocal)) !=
        CL_SUCCESS)
        return code;
    global = (static_cast<size_t>(output) + plan->threads - 1) / plan->threads * plan->threads;
    if ((code = clEnqueueNDRangeKernel(plan->compute, plan->compact_kernel, 1, nullptr, &global,
                                       &plan->threads, 0, nullptr, &slot.compute_end)) !=
        CL_SUCCESS)
        return code;
    if ((code = release_event(plan->last_use)) != CL_SUCCESS)
        return code;
    if ((code = clRetainEvent(slot.compute_end)) != CL_SUCCESS)
        return code;
    plan->last_use = slot.compute_end;
    if ((code = clFlush(plan->compute)) != CL_SUCCESS)
        return code;
    code = clEnqueueReadBuffer(plan->download, slot.compact, CL_FALSE, 0, plan->output_bytes,
                               slot.host.pointer, 1, &slot.compute_end, &slot.copied);
    if (code != CL_SUCCESS)
        return code;
    return clFlush(plan->download);
}
extern "C" int dsplib_opencl_output(void *pointer, uint32_t slot_index, double **output,
                                    double *compute_ms, double *download_ms, double *intervals) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    if (slot_index >= plan->slots.size())
        return CL_INVALID_VALUE;
    auto &slot = plan->slots[slot_index];
    int code = wait_event(slot.copied);
    if (code != CL_SUCCESS)
        return code;
    cl_ulong start = 0, end = 0, copy_start = 0, copy_end = 0;
    if ((code = clGetEventProfilingInfo(slot.compute_start, CL_PROFILING_COMMAND_END, sizeof(start),
                                        &start, nullptr)) != CL_SUCCESS ||
        (code = clGetEventProfilingInfo(slot.compute_end, CL_PROFILING_COMMAND_END, sizeof(end),
                                        &end, nullptr)) != CL_SUCCESS ||
        (code = clGetEventProfilingInfo(slot.copied, CL_PROFILING_COMMAND_START, sizeof(copy_start),
                                        &copy_start, nullptr)) != CL_SUCCESS ||
        (code = clGetEventProfilingInfo(slot.copied, CL_PROFILING_COMMAND_END, sizeof(copy_end),
                                        &copy_end, nullptr)) != CL_SUCCESS)
        return code;
    if (end < start || copy_end < copy_start)
        return CL_INVALID_VALUE;
    *compute_ms = static_cast<double>(end - start) / 1e6;
    *download_ms = static_cast<double>(copy_end - copy_start) / 1e6;
    intervals[0] = static_cast<double>(start) / 1e6;
    intervals[1] = static_cast<double>(end) / 1e6;
    intervals[2] = static_cast<double>(copy_start) / 1e6;
    intervals[3] = static_cast<double>(copy_end) / 1e6;
    *output = static_cast<double *>(slot.host.pointer);
    return CL_SUCCESS;
}
extern "C" int dsplib_opencl_finish(void *pointer) {
    return static_cast<OpenClPlan *>(pointer)->drain();
}
extern "C" int dsplib_opencl_destroy(void *pointer) {
    auto *plan = static_cast<OpenClPlan *>(pointer);
    int code = plan->close();
    delete plan;
    return code;
}
