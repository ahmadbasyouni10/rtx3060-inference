# Times llama.cpp's own Q4_K matrix multiply on the GPU, using the engine that ships inside LM Studio.
# Same operation as test-backend-ops: rounding the activations is included, so compare with "total ms" in bench.py.
# Usage: bench_llamacpp.ps1 <engine folder> <CUDA vendor folder> [rows] [cols] [k]
param([string]$Engine, [string]$Vendor, [int]$Rows = 4096, [int]$Cols = 512, [int]$K = 14336)
Add-Type -TypeDefinition @'
using System; using System.IO; using System.Diagnostics; using System.Runtime.InteropServices;
public static class Ggml {
  [DllImport("kernel32", SetLastError=true, CharSet=CharSet.Unicode)] static extern IntPtr LoadLibraryEx(string p, IntPtr f, uint flags);
  [StructLayout(LayoutKind.Sequential)] struct Params { public UIntPtr size; public IntPtr buffer; [MarshalAs(UnmanagedType.I1)] public bool no_alloc; }
  const string G = "ggml-base.dll"; const CallingConvention C = CallingConvention.Cdecl;
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_init(Params p);
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_new_tensor_2d(IntPtr ctx, int type, long a, long b);
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_mul_mat(IntPtr ctx, IntPtr a, IntPtr b);
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_new_graph(IntPtr ctx);
  [DllImport(G, CallingConvention=C)] static extern void ggml_build_forward_expand(IntPtr graph, IntPtr t);
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_backend_alloc_ctx_tensors(IntPtr ctx, IntPtr backend);
  [DllImport(G, CallingConvention=C)] static extern int ggml_backend_graph_compute(IntPtr backend, IntPtr graph);
  [DllImport(G, CallingConvention=C)] static extern void ggml_backend_tensor_set(IntPtr t, IntPtr data, UIntPtr off, UIntPtr size);
  [DllImport(G, CallingConvention=C)] static extern void ggml_backend_tensor_get(IntPtr t, float[] data, UIntPtr off, UIntPtr size);
  [DllImport(G, CallingConvention=C)] static extern UIntPtr ggml_nbytes(IntPtr t);
  [DllImport(G, CallingConvention=C)] static extern UIntPtr ggml_quantize_chunk(int type, float[] src, IntPtr dst, long start, long rows, long perRow, IntPtr imatrix);
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_version();
  [DllImport(G, CallingConvention=C)] static extern IntPtr ggml_commit();
  [DllImport("ggml-cuda.dll", CallingConvention=C)] static extern IntPtr ggml_backend_cuda_init(int device);

  static void Load(string p) { if (LoadLibraryEx(p, IntPtr.Zero, 8) == IntPtr.Zero) throw new Exception("cannot load " + p + ", error " + Marshal.GetLastWin32Error()); }
  static float[] Noise(long n, Random r) {
    var x = new float[n];
    for (long i = 0; i < n; i++) x[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble()));
    return x;
  }
  static void Set(IntPtr t, Array data) {
    var h = GCHandle.Alloc(data, GCHandleType.Pinned);
    ggml_backend_tensor_set(t, h.AddrOfPinnedObject(), UIntPtr.Zero, ggml_nbytes(t)); h.Free();
  }
  public static void Run(string engine, string vendor, int m, int n, int k) {
    foreach (var f in Directory.GetFiles(vendor, "cudart64*.dll")) Load(f);
    foreach (var f in Directory.GetFiles(vendor, "cublasLt64*.dll")) Load(f);
    foreach (var f in Directory.GetFiles(vendor, "cublas64*.dll")) Load(f);
    Load(Path.Combine(engine, "ggml-base.dll")); Load(Path.Combine(engine, "ggml-cuda.dll"));
    try { Console.WriteLine("ggml " + Marshal.PtrToStringAnsi(ggml_version()) + ", commit " + Marshal.PtrToStringAnsi(ggml_commit())); } catch (EntryPointNotFoundException) {}
    IntPtr gpu = ggml_backend_cuda_init(0); if (gpu == IntPtr.Zero) throw new Exception("no CUDA device");
    const int copies = 8;  // multiplies per graph, so graph overhead is spread out
    IntPtr ctx = ggml_init(new Params { size = (UIntPtr)(4u << 20), buffer = IntPtr.Zero, no_alloc = true });
    IntPtr w = ggml_new_tensor_2d(ctx, 12, k, m), x = ggml_new_tensor_2d(ctx, 0, k, n), graph = ggml_new_graph(ctx), y = IntPtr.Zero;
    for (int i = 0; i < copies; i++) { y = ggml_mul_mat(ctx, w, x); ggml_build_forward_expand(graph, y); }
    if (ggml_backend_alloc_ctx_tensors(ctx, gpu) == IntPtr.Zero) throw new Exception("out of GPU memory");
    var r = new Random(0); const int distinct = 128;  // rows repeat every 128: speed does not depend on values
    float[] wf = Noise((long)distinct * k, r), xf = Noise((long)n * k, r);
    long total = (long)ggml_nbytes(w); var q = new byte[total]; long part = total / m * distinct;
    var h = GCHandle.Alloc(q, GCHandleType.Pinned);
    ggml_quantize_chunk(12, wf, h.AddrOfPinnedObject(), 0, distinct, k, IntPtr.Zero); h.Free();
    for (long at = part; at < total; at += part) Array.Copy(q, 0, q, at, Math.Min(part, total - at));
    Set(w, q); Set(x, xf);
    for (int i = 0; i < 10; i++) if (ggml_backend_graph_compute(gpu, graph) != 0) throw new Exception("compute failed");
    var ms = new double[31];
    for (int i = 0; i < ms.Length; i++) { var s = Stopwatch.StartNew(); ggml_backend_graph_compute(gpu, graph); ms[i] = s.Elapsed.TotalMilliseconds / copies; }
    Array.Sort(ms); double med = ms[ms.Length / 2];
    var got = new float[(long)m * n]; ggml_backend_tensor_get(y, got, UIntPtr.Zero, (UIntPtr)(ulong)(got.LongLength * 4));
    double err = 0, sig = 0;  // against the weights before 4-bit rounding, on a sample of the output
    for (int c = 0; c < n; c += Math.Max(1, n / 8)) for (int row = 0; row < m; row += 61) {
      double want = 0; long a = (long)(row % distinct) * k, b = (long)c * k;
      for (int i = 0; i < k; i++) want += (double)wf[a + i] * xf[b + i];
      double d = got[(long)c * m + row] - want; err += d * d; sig += want * want;
    }
    Console.WriteLine("Q4_K matrix {0} x {1}, {2} tokens: median {3:F3} ms (fastest {4:F3}, slowest {5:F3}), {6:F0} G mul-add/s, error vs unrounded weights {7:E1}",
      m, k, n, med, ms[0], ms[ms.Length - 1], (double)m * n * k / med / 1e6, err / sig);
  }
}
'@
[Ggml]::Run($Engine, $Vendor, $Rows, $Cols, $K)
