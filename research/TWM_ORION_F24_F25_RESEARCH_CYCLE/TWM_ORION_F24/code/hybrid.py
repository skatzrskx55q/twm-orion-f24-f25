#!/usr/bin/env python3
"""TWM ORION F24: reproducible typed->continuous coupled-world evaluation.

This is evaluation of two frozen trained systems, not training an integrated law model.
Reference teacher functions are restricted to build the external world / metrics.
The inference code never receives reference state, masked truth, or hidden law labels.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, zipfile, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
PF=ROOT/"configs/PROTOCOL_FROZEN.json"
P=json.loads(PF.read_text())
PH=hashlib.sha256(PF.read_bytes()).hexdigest()
assert PH==(ROOT/"configs/PROTOCOL_SHA256.txt").read_text().strip()
torch.set_num_threads(1)

def _safe_extract(src,dest):
    with zipfile.ZipFile(src) as z:
        for info in z.infolist():
            p=Path(info.filename)
            if p.is_absolute() or ".." in p.parts:raise RuntimeError("Unsafe zip path")
        z.extractall(dest)

def dependencies():
    """Reuse source tree during development, or extract bundled archives in clean release."""
    parent=ROOT.parent
    n4=parent/"TWM_ORION_NC4_CYCLE"
    if not (n4/"working/ensemble_dev.py").exists():
        parent=ROOT/"dependency";parent.mkdir(exist_ok=True)
        n4=parent/"TWM_ORION_NC4_CYCLE"
        _safe_extract(ROOT/"upstream_NC4.zip",parent)
    nf=parent/"TWM_ORION_F22_F23"
    if not (nf/"code/orion_f23.py").exists():
        _safe_extract(n4/"upstream_F22_F23_RESEARCH_CYCLE_2026-11-05.zip",parent)
    old=parent/"TWM_ORION_F21"
    if not (old/"code/orion_f21.py").exists():
        _safe_extract(nf/"upstream_F21.zip",parent)
    for s in [old/"code",nf/"code",n4/"working"]:
        if str(s) not in sys.path:sys.path.insert(0,str(s))
    import ensemble_dev as nc4
    import orion_f21 as f21
    import orion_f23 as f23
    import reproduce as reproduce_f23
    import orion_f22 as f22
    from twm_v76.world import single_cases
    from twm_v75.world import enumerate_bindings
    import structured_cycle_v2 as v2
    return nc4,f21,f22,f23,reproduce_f23,single_cases,enumerate_bindings,v2,nf

def coupled_action(w,chosen,adj,env,case_fn,bind_fn):
    """Generic grounding of executed typed bindings onto shared six-node graph edges."""
    names={name:i for i,name in enumerate(w.state.entities)}
    emap={tuple(e):j for j,e in enumerate(env.EDGES)}
    cases=case_fn(w)
    out=np.zeros(env.E,dtype=np.float32)
    for proposal,k in chosen:
        arg=list(bind_fn(cases[proposal]))[k]
        if arg[0] is None or arg[1] is None:continue
        source,target=names[arg[0]],names[arg[1]]
        if source==target:continue
        idx=emap.get(tuple(sorted((source,target))))
        if idx is None or not adj[idx]:continue
        amt=float(w.proposals[proposal].law.amount)
        out[idx]=min(1.,out[idx]+max(.4,min(1.,amt/7.)))
    return out

def load_models(seed,f23,nf):
    trainseed=P["continuous_checkpoint_map"][str(seed)]
    nets={}
    nets["F23"]=f23.AdaptiveOddLink(degree=7).eval()
    nets["F22"]=f23.LearnableOddLink(degree=11).eval()
    for kind,name in [("F23",f"adaptive_{trainseed}.pt"),("F22",f"oddlink_{trainseed}.pt")]:
        nets[kind].load_state_dict(torch.load(nf/"checkpoints"/name,map_location="cpu",weights_only=True))
        for param in nets[kind].parameters():param.requires_grad_(False)
    return nets

def tensor(x):
    return torch.as_tensor(np.asarray(x,dtype=np.float32))[None]

def update_cont(net,states,adj,action,latent):
    n,r=states
    nn,rr=net.advance(tensor(n),tensor(r),tensor(adj),tensor(action),latent)
    return nn[0].numpy(),rr[0].numpy()

def make_case(seed,ep,suite,nc4,f21,repro,v2):
    conf=P["suites"][suite]
    ws=conf["base"]+seed*13021+ep*673
    amt=conf["amounts"][(ep+seed)%len(conf["amounts"])]
    schedule=conf["schedules"][(ep+seed)%len(conf["schedules"])]
    profile=conf["profiles"][(ep+seed)%len(conf["profiles"])]
    templ=nc4.N.dense_template(ws,"f24_"+suite,amt)
    if profile!="original":templ=v2.transform(templ,ws,profile)
    graph=P["graph_cycle"][(ep+seed)%len(P["graph_cycle"])]
    if graph in ("complete6","alternating_bipartite","wheel6"):
        adj=repro.other_graph_mask(graph,f21)
    else:adj=f21.graph_mask(graph)
    family=P["teacher_continuous_unseen_functions"][(ep+seed)%3]
    law=f21.EXAM_LAWS[(ep+seed)%len(f21.EXAM_LAWS)]
    theta=f21.theta(law)
    rng=np.random.default_rng(ws+830198)
    node,rel=f21.random_state(rng,adj)
    support=repro.novel_support(rng,adj,theta,family,f21,K=96)
    return {"ws":ws,"amount":amt,"schedule":schedule,"profile":profile,"graph":graph,
      "family":family,"law_diagnostic":str(law),"theta_eval":theta,"template":templ,
      "adj":adj,"node":node,"rel":rel,"support":support}

@torch.no_grad()
def run_episode(seed,ep,suite,dep,nets):
    nc4,f21,f22,f23,repro,case_fn,bind_fn,v2,nf=dep
    case=make_case(seed,ep,suite,nc4,f21,repro,v2)
    templ=case["template"];adj=case["adj"]
    ref_s=templ.state
    ref_n,ref_r=case["node"].copy(),case["rel"].copy()
    kinds=P["models"]
    typed_states={"NC3":templ.state,"NC4":templ.state}
    typed_error={"NC3":None,"NC4":None}
    typed_numeric={"NC3":0,"NC4":0}
    typed_prefix={"NC3":90,"NC4":90}
    models={kind:{"n":case["node"].copy(),"r":case["rel"].copy(),"first":None,
                  "first_002":None,"max_error":0.,"first_invalid":None} for kind in kinds}
    oracle={k:{"n":case["node"].copy(),"r":case["rel"].copy(),"first":None,"max_error":0.} for k in nets}
    latents={k:net.latent(tensor(case["support"]),True) for k,net in nets.items()}
    teacher_changed=0;teacher_accepted=0;continuous_active=0;continuous_action_sum=0.;continuous_changed=0
    for tick in range(P["horizon"]):
        # Simulated external world: reference never participates in predictor score or neural forward.
        ref_w=nc4.N.scheduled_world(templ,ref_s,tick,case["schedule"])
        truth=nc4.N.reference_transition(ref_w)
        gold_choices=nc4.N.reference_joint(ref_w)
        teacher_accepted+=len(gold_choices)
        teacher_changed+=int(truth[0]!=ref_s)
        action_gold=coupled_action(ref_w,gold_choices,adj,f21,case_fn,bind_fn)
        continuous_active+=int(np.count_nonzero(action_gold)>0)
        continuous_action_sum+=float(action_gold.sum())
        next_ref_n,next_ref_r=repro.novel_teacher(ref_n,ref_r,adj,action_gold,
                     case["theta_eval"],case["family"],f21)
        continuous_changed+=int(max(np.max(np.abs(next_ref_n-ref_n)),
                               np.max(np.abs(next_ref_r-ref_r)))>1e-7)
        # All model inputs come from own predicted state and selected binding, never gold choices.
        pred_actions={}
        if any(value is None for value in typed_error.values()):
            alive=next(k for k in ("NC4","NC3") if typed_error[k] is None)
            predicted_world=nc4.N.scheduled_world(templ,typed_states[alive],tick,case["schedule"])
            scores,loc=nc4.candidates(predicted_world,seed)
            for arm in ("NC3","NC4"):
                if typed_error[arm] is not None:continue
                # While a trajectory remains exact, its own typed state equals other live trajectories.
                # Recreate the world from its own state for safety; no reference-world input.
                world=nc4.N.scheduled_world(templ,typed_states[arm],tick,case["schedule"])
                assert world.state==predicted_world.state
                idx=int(scores["matched_NC3" if arm=="NC3" else "prob_mean"].argmax())
                chosen=tuple(loc[j] for j in range(len(loc)) if idx & (1<<j))
                new_state,accepted,diag=nc4.N.write_joint(world,chosen)
                good=((new_state,accepted)==truth and not diag["opposed_relations"])
                if not good:
                    typed_error[arm]=tick+1
                    typed_prefix[arm]=tick
                    typed_numeric[arm]=int(diag["invalid_numeric"])
                else:
                    typed_states[arm]=new_state
                    pred_actions[arm]=coupled_action(world,chosen,adj,f21,case_fn,bind_fn)
        for name,v in models.items():
            arm,continuous=name.split("+")
            if v["first"] is not None:continue
            if typed_error[arm] is not None:
                v["first"]=tick+1;v["first_invalid"]="typed_numeric" if typed_numeric[arm] else "typed_or_causal"
                continue
            pnode,prel=update_cont(nets[continuous],(v["n"],v["r"]),adj,pred_actions[arm],latents[continuous])
            err=max(float(np.max(np.abs(pnode-next_ref_n))),
                    float(np.max(np.abs((prel-next_ref_r)*adj))))
            v["max_error"]=max(err,v["max_error"])
            if err>.02 and v["first_002"] is None:v["first_002"]=tick+1
            if err>P["continuous_tolerance_max_absolute"]:
                v["first"]=tick+1;v["first_invalid"]="continuous"
            v["n"],v["r"]=pnode,prel
        for kind,v in oracle.items():
            if v["first"] is not None:continue
            pn,pr=update_cont(nets[kind],(v["n"],v["r"]),adj,action_gold,latents[kind])
            err=max(float(np.max(np.abs(pn-next_ref_n))),float(np.max(np.abs((pr-next_ref_r)*adj))))
            v["max_error"]=max(err,v["max_error"])
            if err>P["continuous_tolerance_max_absolute"]:v["first"]=tick+1
            v["n"],v["r"]=pn,pr
        ref_s=truth[0]
        ref_n,ref_r=next_ref_n,next_ref_r
    return {
      "world_seed":case["ws"],"suite":suite,"seed":seed,"episode":ep,
      "graph":case["graph"],"family":case["family"],"amount":case["amount"],
      "schedule":case["schedule"],"profile":case["profile"],"law_diagnostic":case["law_diagnostic"],
      "teacher_changed_ticks":teacher_changed,"teacher_accepted_actions":teacher_accepted,
      "continuous_action_ticks":continuous_active,"continuous_action_sum":round(continuous_action_sum,4),
      "continuous_changed_ticks":continuous_changed,
      "typed":{k:{"H90":int(typed_error[k] is None),"prefix":typed_prefix[k],
                 "first_error":typed_error[k],"numeric_first":typed_numeric[k]} for k in typed_error},
      "continuous_oracle_typed":{k:{"H90":int(v["first"] is None),"first_error":v["first"],
                                   "max_prefix_error":round(v["max_error"],7)} for k,v in oracle.items()},
      "joint":{k:{"H90":int(v["first"] is None),"H16":int(v["first"] is None or v["first"]>16),
                   "H4":int(v["first"] is None or v["first"]>4),"first_error":v["first"],
                   "first_002":v["first_002"],"first_error_type":v["first_invalid"],
                   "max_prefix_error":round(v["max_error"],7)} for k,v in models.items()}
    }

def aggregate(rows):
    from collections import Counter
    out={"n":len(rows),"teacher":{"mean_changed_ticks":round(sum(r["teacher_changed_ticks"] for r in rows)/len(rows),2),
      "mean_accepted_actions":round(sum(r["teacher_accepted_actions"] for r in rows)/len(rows),2),
      "mean_continuous_active_ticks":round(sum(r["continuous_action_ticks"] for r in rows)/len(rows),2),
      "mean_continuous_changed_ticks":round(sum(r["continuous_changed_ticks"] for r in rows)/len(rows),2),
      "zero_action_episodes":sum(r["teacher_accepted_actions"]==0 for r in rows)},
      "typed":{},"joint":{},"oracle_action_continuous":{}}
    for k in rows[0]["typed"]:
        out["typed"][k]={"H90":sum(r["typed"][k]["H90"] for r in rows),
                         "numeric_first":sum(r["typed"][k]["numeric_first"] for r in rows)}
    for k in rows[0]["joint"]:
        out["joint"][k]={h:sum(r["joint"][k][h] for r in rows) for h in ["H4","H16","H90"]}
        out["joint"][k]["error_types"]=dict(Counter(r["joint"][k]["first_error_type"] for r in rows if r["joint"][k]["first_error_type"]))
    for k in rows[0]["continuous_oracle_typed"]:
        out["oracle_action_continuous"][k]={"H90":sum(r["continuous_oracle_typed"][k]["H90"] for r in rows)}
    return out

def run_suite(seed,suite,limit=None):
    dep=dependencies()
    nets=load_models(seed,dep[3],dep[-1])
    conf=P["suites"][suite]
    total=conf["episodes_per_seed"] if limit is None else min(limit,conf["episodes_per_seed"])
    result=[]
    partials=ROOT/"results"/"partials"
    partials.mkdir(exist_ok=True)
    t0=time.monotonic()
    for ep in range(total):
        fp=partials/f"{suite}_{seed}_{ep:03}.json"
        if fp.exists():
            row=json.loads(fp.read_text())
            assert row["world_seed"]==P["suites"][suite]["base"]+seed*13021+ep*673
        else:
            row=run_episode(seed,ep,suite,dep,nets)
            temp=fp.with_suffix(".tmp")
            temp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+"\n")
            temp.replace(fp)
        result.append(row)
        if (ep+1)%4==0:print("F24",seed,suite,ep+1,"/",total,"sec",round(time.monotonic()-t0,1),flush=True)
    out={"protocol_sha256":PH,"suite":suite,"seed":seed,"rows":result,
         "summary":aggregate(result),"elapsed_s":round(time.monotonic()-t0,2)}
    if limit is None:
        f=ROOT/"results"/f"{suite}_{seed}.json"
        f.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print("DONE",seed,suite,out["summary"],flush=True)
    return out

def report():
    allout={"project":"TWM ORION","stage":"F24","protocol_sha256":PH,"suites":{}}
    for suite in P["suites"]:
        sub=[json.loads((ROOT/"results"/f"{suite}_{seed}.json").read_text()) for seed in P["typed_checkpoint_seeds"]]
        assert all(x["protocol_sha256"]==PH for x in sub)
        rows=[r for result in sub for r in result["rows"]]
        allout["suites"][suite]=aggregate(rows)
    a=allout["suites"]["mixed_OOD"]
    b=allout["suites"]["typed_recombination"]
    h=lambda x,k:x["joint"][k]["H90"]
    n=a["n"]
    gate={
      "primary_gain_vs_NC3_F23":(h(a,"NC4+F23")-h(a,"NC3+F23"))/n>=.10,
      "primary_gain_vs_NC4_F22":(h(a,"NC4+F23")-h(a,"NC4+F22"))/n>=.10,
      "recombination_nonregression_NC3_F23":h(b,"NC4+F23")>=h(b,"NC3+F23"),
      "recombination_nonregression_NC4_F22":h(b,"NC4+F23")>=h(b,"NC4+F22"),
      "nonvacuous":all(s["teacher"]["mean_accepted_actions"]>=20 and
                     s["teacher"]["mean_continuous_active_ticks"]>=10 for s in allout["suites"].values())
    }
    allout["gate"]=gate
    allout["decision"]="ACCEPT_F24_COMPOSITION_NOT_NC5" if all(gate.values()) else "REJECT_F24_PROMOTION"
    (ROOT/"results"/"SUMMARY.json").write_text(json.dumps(allout,ensure_ascii=False,indent=2)+"\n")
    print("REPORT",allout["decision"],gate,flush=True)
    return allout

def tests():
    dep=dependencies()
    nc4,f21,f22,f23,repro,case_fn,bind_fn,v2,nf=dep
    c=make_case(811,0,"mixed_OOD",nc4,f21,repro,v2)
    w=nc4.N.scheduled_world(c["template"],c["template"].state,0,c["schedule"])
    act=coupled_action(w,nc4.N.reference_joint(w),c["adj"],f21,case_fn,bind_fn)
    assert act.shape==(f21.E,) and np.isfinite(act).all() and act.min()>=0 and act.max()<=1
    for model in load_models(811,f23,nf).values():
        with torch.no_grad():
            sup=tensor(c["support"])
            z=model.latent(sup,True)
            a=model.advance(tensor(c["node"]),tensor(c["rel"]),tensor(c["adj"]),tensor(act),z)
            assert torch.isfinite(a[0]).all() and torch.isfinite(a[1]).all()
            shuffle=sup[:,torch.randperm(sup.shape[1])]
            zs=model.latent(shuffle,True)
            bb=model.advance(tensor(c["node"]),tensor(c["rel"]),tensor(c["adj"]),tensor(act),zs)
            assert torch.allclose(a[0],bb[0],atol=1e-4) and torch.allclose(a[1],bb[1],atol=1e-4)
    # No teacher/oracle in action mapper and scorer functions. Teacher only in run_episode evaluator.
    assert not set(coupled_action.__code__.co_names) & {"reference_joint","reference_transition","novel_teacher"}
    assert not set(update_cont.__code__.co_names) & {"reference_joint","reference_transition","novel_teacher"}
    print("TESTS PASSED: exact shared-node binding, finite, support permutation invariant, inference isolation")
    return True

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=["tests","pilot","exam","report"])
    ap.add_argument("--suite",choices=list(P["suites"]),default="mixed_OOD")
    ap.add_argument("--seed",type=int,default=811)
    ap.add_argument("--limit",type=int,default=None)
    args=ap.parse_args()
    if args.command=="tests":tests()
    if args.command=="pilot":run_suite(args.seed,args.suite,args.limit or 2)
    if args.command=="exam":run_suite(args.seed,args.suite,args.limit)
    if args.command=="report":report()
