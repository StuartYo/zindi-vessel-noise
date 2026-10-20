import sys, pathlib, runpy, ctypes, time
"""Run a pipeline script and print the process peak working set (Windows), for the
'peak memory' reproducibility item. Usage: python -I src/report/peakmem.py src/exp.py final v5a"""
class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
script = pathlib.Path(sys.argv[1]).resolve()
sys.argv = [str(script)] + sys.argv[2:]
sys.path.insert(0, str(script.parent))
t0 = time.time()
runpy.run_path(str(script), run_name="__main__")
k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
k32.GetCurrentProcess.restype = ctypes.c_void_p
psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
c = PMC(); c.cb = ctypes.sizeof(PMC)
assert psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
print(f"PEAK_WORKING_SET_MB {c.PeakWorkingSetSize / 2**20:.0f}  WALL_S {time.time() - t0:.1f}", file=sys.stderr)
