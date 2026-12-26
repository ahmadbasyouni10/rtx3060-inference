"""Stands in for engine/gpu.py's Gpu and runs the real kernel source on the CPU, emulating each GPU thread.

It checks results and says nothing about speed. Needs g++. To run the same tests on the real card instead:

    REAL_GPU=1 python -m unittest discover tests
"""

import atexit
import ctypes
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.gpu import Address, Gpu, Recording, Start


@lru_cache(None)
def library():
    folder = tempfile.TemporaryDirectory()
    atexit.register(folder.cleanup)
    path = str(Path(folder.name, "emulate.so"))
    source = str(Path(__file__).parent / "emulator/emulate.cpp")
    subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-o", path, source], check=True)
    return ctypes.CDLL(path)


class EmulatedGpu:
    shared_limit = 101376  # what an RTX 3060 reports, 99 KB

    def __init__(self):
        self.memory = []

    def prepare(self, file, name, blocks, threads, shared, *args):
        return Start(None, name, blocks, threads, shared, args)

    def start(self, s):
        if s.shared > self.shared_limit:
            raise RuntimeError(f"{s.name} asks for {s.shared} bytes of shared memory, the card allows {self.shared_limit}")
        status = library().emulate(s.name.encode(), s.blocks, s.threads, s.shared, s.pointers)
        if status:
            raise RuntimeError(f"{s.name}: " + ("unknown kernel" if status == 1 else f"uses more than its {s.shared} bytes of shared memory"))

    def record(self, starts):
        return Recording(None, starts)

    def play(self, recording):
        for s in recording.starts:
            self.start(s)

    def launch(self, *what):
        self.start(self.prepare(*what))

    def empty(self, size):
        self.memory.append(np.zeros(size + 64, np.uint8))
        return Address(-(-self.memory[-1].ctypes.data // 64) * 64)

    def write(self, address, array):
        array = np.ascontiguousarray(array)
        ctypes.memmove(int(address), array.ctypes.data, array.nbytes)

    def upload(self, array):
        address = self.empty(array.nbytes)
        self.write(address, array)
        return address

    def download(self, address, shape, dtype=np.float32):
        out = np.empty(shape, dtype)
        ctypes.memmove(out.ctypes.data, int(address), out.nbytes)
        return out


@lru_cache(None)
def test_gpu():
    return Gpu() if os.environ.get("REAL_GPU") else EmulatedGpu()
