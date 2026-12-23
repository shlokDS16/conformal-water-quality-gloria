"""Shared helpers for the R5 pipeline (download copied from scripts/fullband/run_pipeline.py; credentials via keyring, never printed)."""
import os, sys, time, requests, keyring
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "fullband"))
from common import *   # ROOT, RES, ZIPDIR, TMP, PIXELS, PAIRS, ACPY, guard, free_disk_gb, free_ram_gb

R5LOG = os.path.join(RES, "r5_run_log.txt")
R5Q = os.path.join(RES, "r5_queue.csv")
C2PIX = os.path.join(RES, "c2rcc_pixels.csv")
R5STOP = os.path.join(RES, "STOP_R5")   # separate from the old pipeline STOP (which stays in place)
GPT = r"C:\esa-snap\bin\gpt.exe"
GRAPH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c2rcc_graph.xml")
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
NET_FAIL_MAX_S = 30 * 60

def r5log(msg):
    import datetime
    line = f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(R5LOG, "a", encoding="utf-8") as f: f.write(line + "\n")

def token():
    u = keyring.get_password('cdse', 'username'); p = keyring.get_password('cdse', u)
    r = requests.post(TOKEN_URL, data=dict(client_id="cdse-public", grant_type="password", username=u, password=p), timeout=60)
    r.raise_for_status(); return r.json()["access_token"]

def download(product_id, l1c_name, size_bytes, tag="", logf=r5log):
    """resumable (Range) download with backoff; returns (ok, zip_path, reason)"""
    os.makedirs(ZIPDIR, exist_ok=True)
    dest = os.path.join(ZIPDIR, l1c_name + ".zip"); size = int(size_bytes)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if have > size: os.remove(dest); have = 0
    t_progress = time.time(); backoff = 15; auth_fail = 0; n416 = 0
    while have < size:
        if os.path.exists(R5STOP): return False, dest, "stopped"
        if time.time() - t_progress > NET_FAIL_MAX_S: return False, dest, "failed_network"
        try:
            h = {"Authorization": f"Bearer {token()}"}
            if have: h["Range"] = f"bytes={have}-"
            with requests.get(f"https://download.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value",
                              headers=h, stream=True, timeout=(30, 120)) as r:
                if r.status_code in (401, 403):
                    auth_fail += 1
                    if auth_fail >= 3: return False, dest, f"failed_auth_http{r.status_code}"
                    time.sleep(10); continue
                if r.status_code == 416:   # R5-D4: server refuses the resume offset; restart this product from byte 0 (at most twice)
                    n416 += 1
                    if n416 > 2: return False, dest, "failed_http416"
                    logf(f"download {tag}: HTTP 416 at offset {have}, restarting from 0 ({n416}/2)")
                    if os.path.exists(dest): os.remove(dest)
                    have = 0; time.sleep(5); continue
                if r.status_code not in (200, 206):
                    logf(f"download {tag}: HTTP {r.status_code}, backoff {backoff}s"); time.sleep(backoff); backoff = min(backoff * 2, 300); continue
                if r.status_code == 200 and have: have = 0
                if r.status_code == 200 and r.headers.get("Content-Length"): size = int(r.headers["Content-Length"])
                with open(dest, "ab" if have else "wb") as fh:
                    for ch in r.iter_content(1 << 20):
                        fh.write(ch); have += len(ch); t_progress = time.time(); backoff = 15
        except Exception as e:
            logf(f"download {tag}: {type(e).__name__}, backoff {backoff}s"); time.sleep(backoff); backoff = min(backoff * 2, 300)
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
    return True, dest, "ok"

def replace_retry(src, dst, tries=20):
    """R5-D4: os.replace with retries; Windows can briefly lock a CSV (indexer, antivirus)"""
    for i in range(tries):
        try: os.replace(src, dst); return
        except PermissionError:
            if i == tries - 1: raise
            time.sleep(3)

def guard_r5(min_disk=10, min_ram=4):
    """like common.guard but honours STOP_R5 only (old STOP file ignored)"""
    while True:
        if os.path.exists(R5STOP): return False
        d, r = free_disk_gb(), free_ram_gb()
        if d >= min_disk and r >= min_ram: return True
        r5log(f"GUARD wait: free disk {d:.1f} GB, free RAM {r:.1f} GB (need {min_disk}/{min_ram}); sleeping 10 min")
        time.sleep(600)
