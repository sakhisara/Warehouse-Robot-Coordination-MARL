"""Common held-out protocol for CBS, Independent A2C and attention CTDE."""
import argparse,csv,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from models import act
from train import make_env,make_model
from cbs import CBSController

def evaluate(method,n,args,checkpoint=None):
    model=None
    if method!="cbs":
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if ck["n_robots"]!=n or ck["method"]!=method:raise ValueError("Checkpoint fleet/method mismatch")
        if "layout" not in ck:raise ValueError("Use retrained integrated checkpoint, not V4 mock weights")
        model=make_model(method,n);model.load_state_dict(ck["model"]);model.eval()
    rows=[]
    for k in range(args.episodes):
        seed=args.seed+k;torch.manual_seed(seed)
        env=make_env(n,seed,args.horizon,args.arrival_rate,not args.static,args.layout)
        obs=env.observe();controller=CBSController(args.cbs_budget,args.cbs_nodes)
        start=time.perf_counter();decision_time=0.
        for _ in range(args.horizon):
            t=time.perf_counter()
            a=controller.actions(env) if method=="cbs" else act(model,obs,"cpu",args.greedy)
            decision_time+=time.perf_counter()-t
            obs,r,done,info=env.step(a)
            if done:break
        steps=info["steps"];d=info["delivered"]
        rows.append(dict(method=method,robots=n,seed=seed,train_seed=ck["seed"] if model else "",
            layout=args.layout,arrival_rate=args.arrival_rate,dynamic=int(not args.static),steps=steps,
            offered=info["offered"],delivered=d,throughput=d/steps,fulfillment_rate=d/info["offered"],
            remaining=info["remaining"],conflict_rate=info["conflicts"]/(n*steps),invalid_rate=info["invalid"]/(n*steps),
            energy_proxy=info["energy_proxy"],moves_per_delivery=info["energy_proxy"]/d if d else float("nan"),
            deadlock_events=info["deadlock_events"],deadlock_episode=int(info["deadlock_events"]>0),
            deadlock_step_rate=info["deadlock_steps"]/steps,stall_episode=int(info["stall_events"]>0),
            average_delivery_time=info["average_delivery_time"],dynamic_activations=info["dynamic_activations"],
            decision_ms_per_step=decision_time/steps*1000,wall_seconds=time.perf_counter()-start,
            cbs_success=controller.success if method=="cbs" else "",
            cbs_failed=controller.failed if method=="cbs" else "",
            cbs_cache_reuse=controller.reused if method=="cbs" else "",
            cbs_time_limits=controller.status_counts.get("time_limit",0) if method=="cbs" else "",
            cbs_node_limits=controller.status_counts.get("node_limit",0) if method=="cbs" else "",
            cbs_budget=args.cbs_budget if method=="cbs" else "",
            cbs_node_cap=args.cbs_nodes if method=="cbs" else ""))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--robots",nargs="+",type=int,default=[2,4,8,16])
    p.add_argument("--methods",nargs="+",choices=["cbs","independent","ctde"],default=["cbs","independent","ctde"])
    p.add_argument("--checkpoints",default="results_integrated")
    p.add_argument("--train-seed",type=int,default=42)
    p.add_argument("--episodes",type=int,default=10)
    p.add_argument("--seed",type=int,default=1000)
    p.add_argument("--horizon",type=int,default=160)
    p.add_argument("--arrival-rate",type=float,default=.15)
    p.add_argument("--static",action="store_true")
    p.add_argument("--layout",choices=["standard","bottleneck"],default="standard")
    p.add_argument("--cbs-budget",type=float,default=.05)
    p.add_argument("--cbs-nodes",type=int,default=100)
    p.add_argument("--greedy",action="store_true")
    p.add_argument("--output",default="results_integrated/evaluation.csv")
    args=p.parse_args()
    if args.episodes<1 or args.cbs_budget<=0 or args.cbs_nodes<1:p.error("Invalid evaluation budget")
    torch.set_num_threads(1)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    for n in args.robots:
        for m in args.methods:
            ck=Path(args.checkpoints)/f"{m}_{n}_seed{args.train_seed}.pt"
            rows=evaluate(m,n,args,ck)
            with path.open("a",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                if f.tell()==0:w.writeheader()
                w.writerows(rows)
            print(f"{m}, N={n}: "+str({k:round(float(np.mean([r[k] for r in rows])),4) for k in
                ("delivered","throughput","conflict_rate","deadlock_episode","stall_episode","decision_ms_per_step")}),flush=True)
    print("Saved",path)
if __name__=="__main__":main()
