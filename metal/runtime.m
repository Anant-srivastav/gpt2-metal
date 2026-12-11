// A minimal Metal runtime with a plain C interface, so Python can drive the GPU via ctypes.
//
// What it does:
//   - finds the GPU and compiles Metal kernel source code at run time
//   - allocates buffers in SHARED memory: on Apple silicon the CPU and GPU use the same RAM,
//     so Python can read and write a buffer directly, with no copy
//   - records many kernel launches into ONE command buffer, then submits it and waits.
//     A GPT-2 forward pass is a few hundred launches; waiting after each would be slow.
//
// Build: clang -fobjc-arc -shared -framework Metal -framework Foundation runtime.m -o libmetalrt.dylib
//
// Objects handed to Python (pipelines, buffers) are retained with __bridge_retained and
// released with mr_release, so ARC never frees something Python still holds.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static id<MTLCommandBuffer> cmd;
static id<MTLComputeCommandEncoder> enc;

static void copy_error(NSError *e, char *out, int len) {
    if (out && len > 0) {
        const char *msg = e ? [[e localizedDescription] UTF8String] : "unknown error";
        strncpy(out, msg, len - 1);
        out[len - 1] = 0;
    }
}

int mr_init(void) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) return -1;
    queue = [device newCommandQueue];
    return queue ? 0 : -2;
}

const char *mr_device_name(void) {
    return [[device name] UTF8String];
}

// Compiles kernel source. Returns 0 on success; otherwise writes the compiler's message.
int mr_compile(const char *source, char *err, int err_len) {
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;            // no fast-math reordering: results stay comparable to NumPy
    library = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&e];
    if (!library) { copy_error(e, err, err_len); return -1; }
    return 0;
}

void *mr_pipeline(const char *name, char *err, int err_len) {
    id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { copy_error(nil, err, err_len); return NULL; }
    NSError *e = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { copy_error(e, err, err_len); return NULL; }
    return (__bridge_retained void *)p;
}

int mr_max_threads(void *pipeline) {
    return (int)[(__bridge id<MTLComputePipelineState>)pipeline maxTotalThreadsPerThreadgroup];
}

void *mr_buffer(size_t bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return b ? (__bridge_retained void *)b : NULL;
}

void *mr_contents(void *buffer) {
    return [(__bridge id<MTLBuffer>)buffer contents];
}

void mr_release(void *obj) {
    CFRelease(obj);
}

// Starts recording a new batch of kernel launches.
void mr_begin(void) {
    cmd = [queue commandBuffer];
    enc = [cmd computeCommandEncoder];          // serial: each launch sees the previous one's writes
}

void mr_set_pipeline(void *pipeline) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
}

void mr_set_buffer(void *buffer, size_t offset, int index) {
    [enc setBuffer:(__bridge id<MTLBuffer>)buffer offset:offset atIndex:index];
}

void mr_set_bytes(const void *data, int length, int index) {
    [enc setBytes:data length:length atIndex:index];
}

void mr_set_threadgroup_memory(int bytes, int index) {
    [enc setThreadgroupMemoryLength:bytes atIndex:index];
}

void mr_dispatch(int gx, int gy, int gz, int tx, int ty, int tz) {
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

// Submits everything recorded since mr_begin and waits for the GPU to finish.
// Returns the GPU's own execution time in seconds, or a negative number on error.
double mr_commit_wait(char *err, int err_len) {
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
        copy_error(cmd.error, err, err_len);
        return -1.0;
    }
    return cmd.GPUEndTime - cmd.GPUStartTime;
}
