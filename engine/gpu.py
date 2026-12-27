"""A thin layer over NVIDIA's driver: compile a .cu file, move arrays, start kernels. No CUDA toolkit needed."""

import ctypes
import statistics
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).parent / "kernels"


class Address(int):
    """A place in GPU memory. Kernel arguments of this type are sent as 64-bit pointers, plain ints as 32-bit numbers."""

    def __add__(self, count):
        return Address(int(self) + count)


def pack(args):
    """Kernel arguments as the array of pointers the driver expects. Keep `values` alive while it is used."""
    kinds = {int: ctypes.c_int32, float: ctypes.c_float, Address: ctypes.c_uint64}
    values = [kinds[type(a)](a) for a in args]
    return values, (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))


class Start:
    """A kernel with its arguments, ready to be started any number of times. s[i] = value changes argument i."""

    def __init__(self, kernel, name, blocks, threads, shared, args):
        self.kernel, self.name, self.blocks, self.threads, self.shared = kernel, name, blocks, threads, shared
        self.values, self.pointers = pack(args)
        self.address = ctypes.addressof(self.pointers)

    def __setitem__(self, i, value):
        self.values[i].value = value


class Recording:
    """A list of prepared kernels that the driver knows as one graph."""

    def __init__(self, graph, starts):
        self.graph, self.starts = graph, starts


def check(call, *args):
    status, *values = call(*args)
    if status.value:
        raise RuntimeError(f"{call.__name__} failed: {status.name}")
    return values[0] if len(values) == 1 else tuple(values)


def compile_kernels(file):
    from cuda.bindings import nvrtc

    path = KERNELS / file
    program = check(nvrtc.nvrtcCreateProgram, path.read_bytes(), path.name.encode(), 0, [], [])
    options = [b"--gpu-architecture=compute_86", b"-std=c++17", b"-I" + str(KERNELS).encode()]
    (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if status.value:
        log = bytearray(check(nvrtc.nvrtcGetProgramLogSize, program))
        check(nvrtc.nvrtcGetProgramLog, program, log)
        raise RuntimeError(log.decode(errors="replace").rstrip("\0"))
    ptx = bytearray(check(nvrtc.nvrtcGetPTXSize, program))
    check(nvrtc.nvrtcGetPTX, program, ptx)
    return ptx


class Gpu:
    def __init__(self):
        from cuda.bindings import driver

        self.cu = driver
        check(driver.cuInit, 0)
        self.device = device = check(driver.cuDeviceGet, 0)
        self.context = check(driver.cuCtxCreate, 0, device)
        most = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        self.shared_limit = check(driver.cuDeviceGetAttribute, most, device)  # 101,376 bytes on the 3060
        self.modules, self.kernels, self.memory, self.graphs = {}, {}, [], []

    def kernel(self, file, name):
        if file not in self.modules:
            ptx = compile_kernels(file)
            image = (ctypes.c_char * len(ptx)).from_buffer(ptx)
            self.modules[file] = check(self.cu.cuModuleLoadData, ctypes.addressof(image))
        if (file, name) not in self.kernels:
            kernel = check(self.cu.cuModuleGetFunction, self.modules[file], name.encode())
            # Without this a kernel may use only 48 KB of shared memory.
            limit = self.cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            check(self.cu.cuFuncSetAttribute, kernel, limit, self.shared_limit)
            self.kernels[file, name] = kernel
        return self.kernels[file, name]

    def prepare(self, file, name, blocks, threads, shared, *args):
        return Start(self.kernel(file, name), name, blocks, threads, shared, args)

    def start(self, s):
        """Queue a kernel. It returns at once, kernels run in order, and download() waits for them."""
        check(self.cu.cuLaunchKernel, s.kernel, s.blocks, 1, 1, s.threads, 1, 1, s.shared, 0, s.address, 0)

    def record(self, starts):
        """Give the driver a whole list of kernels, each to run after the one before. Their arguments can't change afterwards."""
        cu, last = self.cu, []
        graph = check(cu.cuGraphCreate, 0)
        for s in starts:
            node = cu.CUDA_KERNEL_NODE_PARAMS()
            node.func, node.kernelParams, node.sharedMemBytes = s.kernel, s.address, s.shared
            node.gridDimX, node.gridDimY, node.gridDimZ = s.blocks, 1, 1
            node.blockDimX, node.blockDimY, node.blockDimZ = s.threads, 1, 1
            last = [check(cu.cuGraphAddKernelNode, graph, last, len(last), node)]
        self.graphs.append(check(cu.cuGraphInstantiate, graph, 0))
        check(cu.cuGraphDestroy, graph)
        return Recording(self.graphs[-1], starts)

    def play(self, recording):
        """Queue all kernels of a recording with one call."""
        check(self.cu.cuGraphLaunch, recording.graph, 0)

    def launch(self, *what):
        self.start(self.prepare(*what))

    def empty(self, size):
        memory = check(self.cu.cuMemAlloc, size)
        self.memory.append(memory)
        check(self.cu.cuMemsetD8, memory, 0, size)
        return Address(int(memory))

    def reset(self):
        """Give back all memory. Every address handed out before is invalid afterwards."""
        check(self.cu.cuCtxSynchronize)
        while self.graphs:
            check(self.cu.cuGraphExecDestroy, self.graphs.pop())
        while self.memory:
            check(self.cu.cuMemFree, self.memory.pop())

    def write(self, address, array):
        array = np.ascontiguousarray(array)
        check(self.cu.cuMemcpyHtoD, int(address), array.ctypes.data, array.nbytes)

    def upload(self, array):
        address = self.empty(array.nbytes)
        self.write(address, array)
        return address

    def download(self, address, shape, dtype=np.float32):
        out = np.empty(shape, dtype)
        check(self.cu.cuMemcpyDtoH, out.ctypes.data, int(address), out.nbytes)
        return out

    def time(self, work, repeats=15, inner=4):
        """Median milliseconds of one call, on the GPU's own clock."""
        begin = time.perf_counter()
        while time.perf_counter() - begin < 0.5:  # an idle card runs at a low clock speed and needs time to raise it
            work()
            check(self.cu.cuCtxSynchronize)
        start, stop = check(self.cu.cuEventCreate, 0), check(self.cu.cuEventCreate, 0)
        times = []
        for _ in range(repeats):
            check(self.cu.cuEventRecord, start, 0)
            for _ in range(inner):
                work()
            check(self.cu.cuEventRecord, stop, 0)
            check(self.cu.cuEventSynchronize, stop)
            times.append(check(self.cu.cuEventElapsedTime, start, stop) / inner)
        return statistics.median(times)
