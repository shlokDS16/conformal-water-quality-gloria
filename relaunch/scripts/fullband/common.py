import os, sys, time, shutil, datetime, ctypes
ROOT = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
RES = os.path.join(ROOT, "results", "fullband")
ZIPDIR = os.path.join(ROOT, "data", "raw", "satellite", "l1c_fullband")
TMP = os.path.join(ROOT, "data", "processed", "fullband_tmp")
QUEUE = os.path.join(RES, "scene_queue.csv")
PIXELS = os.path.join(RES, "fullband_pixels.csv")
RUNLOG = os.path.join(RES, "run_log.txt")
PAIRS = os.path.join(ROOT, "results", "relaunch_pilot_v0", "pair_table_v0.csv")
ACPY = os.path.join(ROOT, "tools", "acolite_venv", "Scripts", "python.exe")
STOPFILE = os.path.join(RES, "STOP")

def log(msg):
    line = f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(RUNLOG, "a", encoding="utf-8") as f: f.write(line + "\n")

def free_disk_gb(path=ROOT):
    return shutil.disk_usage(path).free / 1e9

def free_ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1e9

def guard(min_disk=10, min_ram=4):
    """block (sleep 10 min, re-check) while resources are low"""
    while True:
        if os.path.exists(STOPFILE): return False
        d, r = free_disk_gb(), free_ram_gb()
        if d >= min_disk and r >= min_ram: return True
        log(f"GUARD wait: free disk {d:.1f} GB, free RAM {r:.1f} GB (need {min_disk}/{min_ram}); sleeping 10 min")
        time.sleep(600)
