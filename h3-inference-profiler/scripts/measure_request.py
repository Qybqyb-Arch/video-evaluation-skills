import argparse, json, subprocess, sys, time, urllib.request, uuid
from datetime import datetime, timezone
from pathlib import Path
from apply_probe import DEFAULT_CONFIG, load_cfg
from profile_h3 import Recorder


STAGES={"InputValidationStage":"input_preparation","MiniMaxH3PartitionAdmissionStage":"partition_admission",
 "MiniMaxH3TextEncodingStage":"text_encoder","MiniMaxH3VisualEncodingStage":"visual_encoding",
 "MiniMaxH3AudioEncodingStage":"audio_encoding","MiniMaxH3LatentPreparationStage":"latent_preparation",
 "MiniMaxH3TimestepPreparationStage":"sampling_setup","MiniMaxH3DenoisingStage":"denoising",
 "MiniMaxH3DecodingStage":"decoding"}

def get(u,t=180):
    with urllib.request.urlopen(u,timeout=t) as r: return json.loads(r.read().decode())
def post(base, p):
    req=urllib.request.Request(base+"/v1/videos",data=json.dumps(p).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(req,timeout=180) as r: return json.loads(r.read().decode())
def getb(u):
    with urllib.request.urlopen(u,timeout=300) as r: return r.read()

def loglines(since, container):
    p=subprocess.run(["docker","logs","-t","--since",since,container],capture_output=True,text=True,timeout=120)
    out=[]
    for line in (p.stdout+p.stderr).splitlines():
        ts,sep,rest=line.partition(" ")
        if not sep: continue
        try: dt=datetime.fromisoformat(ts.replace("Z","+00:00"))
        except ValueError: continue
        out.append((int(dt.timestamp()*1e9),rest))
    return out

def stages(rid,t0w,t0p,parent,container):
    since=datetime.fromtimestamp(t0w/1e9,tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines=loglines(since,container)
    marker=f"output_file_path: outputs/{rid}.mp4"
    i=next((k for k,(_,t) in enumerate(lines) if marker in t),None)
    if i is None: return []
    s=next((k for k in range(i,len(lines)) if "Running pipeline stages:" in lines[k][1]),None)
    e=next((k for k in range(s or i,len(lines)) if "Pixel data generated successfully" in lines[k][1]),None)
    if s is None or e is None: return []
    def mk(name,a,b,parent):
        return {"id":uuid.uuid4().hex,"parent":parent,"phase":"base","name":name,
                "attrs":{"source":"docker-log"},"status":"measured","gpu_ms":None,
                "start_ns":a-t0w,"end_ns":b-t0w,"wall_ms":(b-a)/1e6}
    rows=[mk("generation_latency",lines[s][0],lines[e][0],parent)]
    pend={}
    for ns,t in lines[s:e+1]:
        for st,name in STAGES.items():
            if f"[{st}] started" in t: pend[name]=ns
            elif f"[{st}] finished" in t and name in pend:
                rows.append(mk(name,pend.pop(name),ns,rows[0]["id"]))
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=2)
    ap.add_argument("--seconds",type=int,default=4)
    ap.add_argument("--probe",action="store_true")
    ap.add_argument("--out",required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="Service configuration file")
    ap.add_argument("--base-url", help="Override the direct instance HTTP URL")
    a=ap.parse_args()
    cfg=load_cfg(a.config)
    base=(a.base_url or f"http://127.0.0.1:{cfg['PORT']}").rstrip("/")
    container=cfg["CONTAINER"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    p={"model":"MiniMaxAI/MiniMax-H3","prompt":"A tranquil tableau of bathroom","seconds":a.seconds,"task":"t2va",
       "conditions":[],"target":{"short_edge":768,"aspect_ratio":"16:9","duration_seconds":float(a.seconds)},
       "num_outputs_per_prompt":1,"num_inference_steps":a.steps,"flow_shift":12.0,"audio_flow_shift":3.0,"seed":1101}
    if a.probe: p["probe"]=True
    rec=Recorder({"roles":[],"report_mode":"full","detail":"deep","sampling_steps":a.steps,"forward_rule":"sigma_intervals"},
                 {"request_id":None,"controls":{"steps":a.steps,"seconds":a.seconds,"seed":1101,"batch_size":1}})
    t0w=time.time_ns(); t0p=time.perf_counter_ns(); rec.origin=t0p
    with rec.span("end_to_end"):
        with rec.span("client_submit"):
            r=post(base,p); rid=r["id"]
        with rec.span("client_wait"):
            while True:
                st=get(f"{base}/v1/videos/{rid}")
                if st["status"] in ("failed", "cancelled", "canceled"):
                    raise RuntimeError(f"Request {rid}: {st['status']}")
                if st["status"] == "completed": break
                time.sleep(1)
        with rec.span("content_download"):
            blob=getb(f"{base}/v1/videos/{rid}/content")
    rec.regen_skipped()
    mp4=Path(a.out).with_suffix(".mp4"); mp4.write_bytes(blob)
    rec.metadata.update({"request_id":rid,"clock":{"t0_wall_ns":t0w,"t0_perf_ns":t0p},
        "response":{k:st.get(k) for k in ("size","seconds","inference_time_s","peak_memory_mb")},
        "output":{"path":str(mp4),"bytes":len(blob)}})
    run=rec.result()
    e2e=next(x for x in run["spans"] if x["name"]=="end_to_end")
    run["spans"].extend(stages(rid,t0w,t0p,e2e["id"],container))
    Path(a.out).write_text(json.dumps(run,ensure_ascii=False,indent=1),encoding="utf-8")
    print(json.dumps({"rid":rid,"e2e_s":round(e2e["wall_ms"]/1000,3),"status":st["status"],
        "bytes":len(blob),"infer_s":st.get("inference_time_s"),"json":a.out},ensure_ascii=False))

if __name__=="__main__": main()
