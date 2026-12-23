import sys, os, zipfile, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from r5common import *
sc, outdir = sys.argv[1:3]
q = pd.read_csv(QUEUE, keep_default_na=False); row = q[q.scene == sc].iloc[0]
ok, zp, why = download(row.product_id, row.l1c_name, row.size_bytes, sc, print)
print(ok, why, zp)
if ok:
    os.makedirs(outdir, exist_ok=True)
    with zipfile.ZipFile(zp) as z: z.extractall(outdir)
    os.remove(zp); print("extracted")
