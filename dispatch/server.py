"""V4 standalone console. Startup acquires data only; MPC requires explicit action."""
from __future__ import annotations
import json, math, os, signal, subprocess, sys, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml
from device.runtime import DeviceRuntime
from device.control import Control
from device.http import DeviceAPI
from dispatch.auth import Auth
from tools.run_v4_test import ARM_SH_OVER

class Console:
    def __init__(self, cfg, state_dir):
        self.root=ROOT; self.lock=threading.RLock(); self.child=None; self.log=None
        self.auth=Auth(state_dir)
        self.runtime=DeviceRuntime(cfg.get("device",{}),state_dir)
        self.control=Control(self.runtime,state_path=state_dir/("control-sim.json" if self.runtime.mode=="sim" else "control-s7.json"))
        self.api=DeviceAPI(self.runtime,self.control,self.auth)
        self.sp=ROOT/"dispatch/setpoints_v3.json"
        self.stop_file=state_dir/"STOP"
        self.state_file=state_dir/"logs/state.json"
        self.state_dir=state_dir
    def start(self, body):
        with self.lock:
            if self.child and self.child.poll() is None: raise ValueError("MPC 已在运行")
            mode=body.get("mode","dry")
            if mode not in ("dry","arm"): raise ValueError("仅支持 dry/arm")
            minutes=float(body.get("minutes",3))
            if not math.isfinite(minutes) or minutes<0 or minutes>1440: raise ValueError("运行时长须为0至1440分钟；0为连续运行")
            solver=body.get("solver","ssn")
            if solver not in ("ssn","osqp"): raise ValueError("无效求解器")
            if mode=="arm":
                if body.get("confirm")!="我确认闭环": raise ValueError("请输入闭环确认词")
                status=self.control.status()
                if not status.get("permit") or status.get("fault"): raise ValueError("未取得设备操作许可或保护已锁存")
            over=dict(ARM_SH_OVER,solver=solver)
            logs=self.state_dir/"logs"; logs.mkdir(exist_ok=True)
            self.stop_file.unlink(missing_ok=True)
            env=dict(os.environ,PLATFORM_LOGDIR=str(logs),MPC_STOP_FILE=str(self.stop_file),
                     PLATFORM_V3_OVER=json.dumps(over),PYTHONUTF8="1",PYTHONUNBUFFERED="1")
            # Children inherit the server's local credential, never an external gateway.
            cmd=[sys.executable,"-X","utf8",str(ROOT/"dispatch/loop.py"),"--ctrl","mpcv3","--mode",mode,
                 "--minutes",str(minutes),"--heat-floor","off","--heat-est","on","--heat-est-win","10"]
            if self.log: self.log.close()
            self.log=(logs/"console.log").open("w",encoding="utf8")
            self.child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT)
            if mode=="arm": self.child.stdin.write("我确认闭环\n".encode("utf8")); self.child.stdin.flush()
            self.child.stdin.close()
            return {"ok":True,"pid":self.child.pid}
    def stop(self):
        with self.lock: self.stop_file.touch()
        return {"ok":True}
    def state(self):
        with self.lock:
            running=bool(self.child and self.child.poll() is None)
            try: state=json.loads(self.state_file.read_text(encoding="utf8"))
            except (FileNotFoundError,ValueError): state={}
            state["running"]=running and bool(state.get("running"))
            return dict(ok=True,running=running,exit_code=self.child.poll() if self.child else None,
                        model="sim/ctrl_v3_1117_r66.json",state=state)
    def setpoints(self, body):
        if set(body)-{"tset","dp_sp"}: raise ValueError("只接受 tset、dp_sp")
        old=json.loads(self.sp.read_text(encoding="utf8"))
        for key,value in body.items():
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value): raise ValueError("目标须为有限数字")
            old[key]=float(value)
        with self.lock:
            tmp=self.sp.with_suffix(".tmp"); tmp.write_text(json.dumps(old),encoding="utf8"); os.replace(tmp,self.sp)
        return dict(ok=True,data=old)
    def close(self):
        self.stop()
        if self.child and self.child.poll() is None:
            try: self.child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                try: self.child.wait(timeout=5)
                except subprocess.TimeoutExpired: self.child.kill(); self.child.wait()
        if self.log: self.log.close()
        self.control.close(); self.runtime.stop(); self.auth.close()

def finite(value):
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {k:finite(v) for k,v in value.items()}
    if isinstance(value,list): return [finite(v) for v in value]
    return value

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    @property
    def console(self): return self.server.console
    def _identity(self): return self.console.auth.identity(self.headers,self.client_address[0])
    def _send(self,status,data,content_type="application/json; charset=utf-8"):
        self.send_response(status); self.send_header("Content-Type",content_type); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
    def _json(self,obj,status=200): self._send(status,json.dumps(finite(obj),ensure_ascii=False,allow_nan=False).encode("utf8"))
    def _deny(self): self._json({"ok":False,"error":"请登录操作"},403)
    def do_GET(self):
        path=urlparse(self.path).path
        if self.console.api.handle(self,"GET",self.path): return
        if path=="/api/auth/state": self._json({"role":self._identity()}); return
        if path=="/api/state": self._json(self.console.state()); return
        if path=="/api/setpoints": self._json(json.loads(self.console.sp.read_text(encoding="utf8"))); return
        pages={"/":"device.html","/console":"v4.html"}
        if path in pages: self._send(200,(ROOT/"dispatch"/pages[path]).read_bytes(),"text/html; charset=utf-8"); return
        self._json({"error":"not found"},404)
    def do_POST(self):
        try:
            if not self.console.auth.same_origin(self.headers): self._deny(); return
            size=int(self.headers.get("Content-Length",0))
            if not 0<size<=65536: raise ValueError("无效请求长度")
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict): raise ValueError("请求须为对象")
            if self.path=="/api/auth/login":
                sid=self.console.auth.login(body.get("token",""),self.client_address[0])
                self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Set-Cookie",f"mpc_session={sid}; HttpOnly; SameSite=Strict; Path=/"); self.end_headers(); self.wfile.write(b'{"ok":true}'); return
            if self._identity()=="anonymous": self._deny(); return
            if self.console.api.handle(self,"POST",self.path,body): return
            if self.path=="/api/auth/logout": self.console.auth.logout(self.headers); result={"ok":True}
            elif self.path=="/api/start": result=self.console.start(body)
            elif self.path=="/api/stop": result=self.console.stop()
            elif self.path=="/api/setpoints": result=self.console.setpoints(body)
            else: self._json({"error":"not found"},404); return
            self.console.auth.audit(self.client_address[0],self._identity(),self.path,result)
            self._json(result)
        except (ValueError,TypeError,KeyError) as exc: self._json({"ok":False,"error":str(exc)},403 if self.path=="/api/auth/login" else 409)

def main():
    cfg=yaml.safe_load((ROOT/"config.yaml").read_text(encoding="utf8"))
    port=int(os.environ.get("PLATFORM_PORT",cfg["ui"]["port"]))
    os.environ["PLATFORM_GATEWAY"]=f"http://127.0.0.1:{port}"
    state=Path(os.environ.get("MPC_STATE_DIR",ROOT/"runtime"))
    console=Console(cfg,state)
    server=ThreadingHTTPServer((cfg["ui"].get("host","127.0.0.1"),port),Handler); server.console=console
    def stop(*_): threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    try:
        console.runtime.start(); console.control.start()
        print(f"V4 console http://127.0.0.1:{port} mode={console.runtime.mode}",flush=True)
        server.serve_forever()
    finally: console.close(); server.server_close()

if __name__=="__main__": main()
