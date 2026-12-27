"""What does it cost to start a kernel? Times a kernel that does almost nothing. No model needed.

python -m bench.starts
"""

import time

from engine.gpu import Gpu, check


def main():
    gpu, count = Gpu(), 500  # about as many as one written token took before piece 11
    x = gpu.empty(1024)
    what = "steps.cu", "add", 1, 256, 0, x, x, 1
    ready = gpu.prepare(*what)

    gpu.time(lambda: gpu.start(ready))  # warms the card up

    def measure(start, count=count):
        best = []
        for _ in range(30):
            begin = time.perf_counter()
            for _ in range(count):
                start()
            queued = time.perf_counter()
            check(gpu.cu.cuCtxSynchronize)
            best.append((time.perf_counter() - begin, queued - begin))
        done, queued = sorted(best)[len(best) // 2]
        return queued / count * 1e6, done / count * 1e6

    print("microseconds per kernel        until queued   until finished")
    for name, start in ("arguments packed each time", lambda: gpu.launch(*what)), ("prepared once", lambda: gpu.start(ready)):
        queued, done = measure(start)
        print(f"  {name:28}{queued:12.2f}{done:17.2f}")
    for name, kernels in (f"a graph of {count}", count), ("a graph of 227", 227):
        recording = gpu.record([ready] * kernels)
        queued, done = measure(lambda: gpu.play(recording), 1)
        print(f"  {name:28}{queued / kernels:12.2f}{done / kernels:17.2f}")
    alone = []
    for _ in range(300):
        begin = time.perf_counter()
        gpu.start(ready)
        check(gpu.cu.cuCtxSynchronize)
        alone.append(time.perf_counter() - begin)
    print(f"  {'one at a time, with a wait':28}{'':12}{sorted(alone)[150] * 1e6:17.2f}")


if __name__ == "__main__":
    main()
