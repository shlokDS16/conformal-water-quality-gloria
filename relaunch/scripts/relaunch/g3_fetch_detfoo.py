import sys,os,requests,keyring,pandas as pd
sys.path.insert(0,'scripts/fullband')
from common import *
q=pd.read_csv(QUEUE,keep_default_na=False)
r=q[q.scene.str.contains('32TNT_2020-09-03')].iloc[0]
u=keyring.get_password('cdse','username');p=keyring.get_password('cdse',u)
t=requests.post("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",data=dict(client_id="cdse-public",grant_type="password",username=u,password=p),timeout=60).json()["access_token"]
H={"Authorization":f"Bearer {t}"}
base=f"https://download.dataspace.copernicus.eu/odata/v1/Products({r.product_id})/Nodes({r.l1c_name}.SAFE)"
def ls(path):
    x=requests.get(base+path+"/Nodes",headers=H,timeout=30);print(x.status_code,x.text[:200]);x.raise_for_status();return [n['Name'] for n in x.json()['result']]
g=ls("/Nodes(GRANULE)");print(g)
gp=f"/Nodes(GRANULE)/Nodes({g[0]})/Nodes(QI_DATA)"
qi=ls(gp);print(qi)
out=sys.argv[1];os.makedirs(out,exist_ok=True)
for n in qi:
    if 'DETFOO' in n and any(b in n for b in('B02','B04','B8A','B11')):
        x=requests.get(base+gp+f"/Nodes({n})/$value",headers=H,timeout=60)
        open(os.path.join(out,n),'wb').write(x.content);print(n,len(x.content),x.status_code)
