"""Local authority diagnostics only; no external host probes."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from device.client import base_url
from urllib.request import urlopen
if __name__=="__main__":
    with urlopen(base_url()+"/api/device/state",timeout=5) as response: state=json.load(response)
    print(json.dumps({"mode":state["mode"],"acquisition":state["acquisition"],"control":state["control"]},ensure_ascii=False,indent=2))
