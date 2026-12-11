"""
Python access to the GPU through metal/runtime.m.

    gpu = GPU()
    x = gpu.upload(np.arange(8, dtype=np.float32))
    gpu.begin()
    gpu.launch("my_kernel", groups=(2, 1, 1), threads=(4, 1, 1), args=[x, np.int32(8)])
    gpu.end()
    print(x.numpy())            # reads GPU memory directly: no copy

Kernel arguments are bound in order to [[buffer(0)]], [[buffer(1)]], ...: a Buffer, a
(Buffer, byte offset) pair, or a NumPy scalar (sent by value).
"""

import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "build", "libmetalrt.dylib")
SRC = os.path.join(HERE, "runtime.m")


def _build():
    """Compiles runtime.m into a shared library if it is missing or older than its source."""
    if os.path.exists(LIB) and os.path.getmtime(LIB) >= os.path.getmtime(SRC):
        return
    os.makedirs(os.path.dirname(LIB), exist_ok=True)
    subprocess.run(["clang", "-O2", "-fobjc-arc", "-shared", "-framework", "Metal",
                    "-framework", "Foundation", SRC, "-o", LIB], check=True)


def _load():
    _build()
    lib = ctypes.CDLL(LIB)
    P, I, S, C = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p
    sigs = {
        "mr_init": (I, []), "mr_device_name": (C, []), "mr_compile": (I, [C, C, I]),
        "mr_pipeline": (P, [C, C, I]), "mr_max_threads": (I, [P]), "mr_buffer": (P, [S]),
        "mr_contents": (P, [P]), "mr_release": (None, [P]), "mr_begin": (None, []),
        "mr_set_pipeline": (None, [P]), "mr_set_buffer": (None, [P, S, I]),
        "mr_set_bytes": (None, [P, I, I]), "mr_set_threadgroup_memory": (None, [I, I]),
        "mr_dispatch": (None, [I] * 6), "mr_commit_wait": (ctypes.c_double, [C, I]),
    }
    for name, (res, args) in sigs.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


class MetalError(RuntimeError):
    pass


class Buffer:
    """GPU memory that the CPU can also see. numpy() returns a view of it, not a copy."""

    def __init__(self, lib, nbytes):
        self._lib = lib
        self.nbytes = nbytes
        self.handle = lib.mr_buffer(max(nbytes, 4))
        if not self.handle:
            raise MetalError(f"could not allocate {nbytes} bytes")
        raw = (ctypes.c_char * max(nbytes, 4)).from_address(lib.mr_contents(self.handle))
        self._raw = raw

    def numpy(self, dtype=np.float32, shape=None, offset=0):
        count = (self.nbytes - offset) // np.dtype(dtype).itemsize
        arr = np.frombuffer(self._raw, dtype=dtype, count=count, offset=offset)
        return arr if shape is None else arr[:int(np.prod(shape))].reshape(shape)

    def __del__(self):
        if self.handle:
            self._lib.mr_release(self.handle)
            self.handle = None


class GPU:
    def __init__(self, kernel_source_path=os.path.join(HERE, "kernels.metal")):
        self.lib = _load()
        if self.lib.mr_init() != 0:
            raise MetalError("no Metal GPU found")
        self.name = self.lib.mr_device_name().decode()
        with open(kernel_source_path) as f:
            self.compile(f.read())

    def compile(self, source):
        err = ctypes.create_string_buffer(4096)
        if self.lib.mr_compile(source.encode(), err, len(err)) != 0:
            raise MetalError("kernel compilation failed:\n" + err.value.decode())
        self._pipelines = {}

    def pipeline(self, name):
        if name not in self._pipelines:
            err = ctypes.create_string_buffer(1024)
            p = self.lib.mr_pipeline(name.encode(), err, len(err))
            if not p:
                raise MetalError(f"no kernel named {name!r}: {err.value.decode()}")
            self._pipelines[name] = p
        return self._pipelines[name]

    def buffer(self, nbytes):
        return Buffer(self.lib, nbytes)

    def upload(self, array):
        array = np.ascontiguousarray(array)
        buf = Buffer(self.lib, array.nbytes)
        buf.numpy(array.dtype)[:] = array.ravel()
        return buf

    def begin(self):
        self.lib.mr_begin()

    def launch(self, kernel, groups, threads, args, threadgroup_memory=0):
        self.lib.mr_set_pipeline(self.pipeline(kernel))
        for i, arg in enumerate(args):
            if isinstance(arg, Buffer):
                self.lib.mr_set_buffer(arg.handle, 0, i)
            elif isinstance(arg, tuple):
                self.lib.mr_set_buffer(arg[0].handle, arg[1], i)
            else:
                raw = np.asarray(arg).tobytes()
                self.lib.mr_set_bytes(raw, len(raw), i)
        if threadgroup_memory:
            self.lib.mr_set_threadgroup_memory(threadgroup_memory, 0)
        self.lib.mr_dispatch(*groups, *threads)

    def end(self):
        """Runs everything launched since begin(). Returns the GPU's execution time in seconds."""
        err = ctypes.create_string_buffer(1024)
        seconds = self.lib.mr_commit_wait(err, len(err))
        if seconds < 0:
            raise MetalError("GPU error: " + err.value.decode())
        return seconds
