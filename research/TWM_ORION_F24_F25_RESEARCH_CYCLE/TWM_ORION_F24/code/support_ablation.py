#!/usr/bin/env python3
"""Fresh posthoc causal-support ablation for F24 continuous model.
All explicit teachers here create offline ground truth only; no teacher in neural forward.
Ablation cases are disjoint from the primary F24 coupled H90 suites.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import hybrid
R=Path(__file__).resolve().parents[1]
P=json.loads((R/'configs/POSTHOC_ABLATION_PROTOCOL.json').read_text())
assert hashlib.sha256((R/'configs/POSTHOC_ABLATION_PROTOCOL.json').read_bytes()).hexdigest()==(R/'configs/POSTHOC_ABLATION_SHA256.txt').read_text().strip()

@torch.no_grad()
def run():
    dep=hybrid.dependencies()
    nc4,f21,f22,f23,repro,case_fn,bind_fn,v2,nf=dep
    results=[];t0=time.time()
    for seed in P['seeds']:
        nets=hybrid.load_models(seed,f23,nf)
        for ep in range(P['episodes_per_checkpoint_seed']):
            ws=P['new_seed_base']+seed*13021+ep*673
            amt=[2,3,5,7][(ep+seed)%4]
            sched=['standard','scrambled_ood','alternate','blockmix'][(ep+seed)%4]
            template=nc4.N.dense_template(ws,'f24_support_ablation',amt)
            graph=hybrid.P['graph_cycle'][(ep+seed)%len(hybrid.P['graph_cycle'])]
            adj=repro.other_graph_mask(graph,f21) if graph in ('complete6','alternating_bipartite','wheel6') else f21.graph_mask(graph)
            family=hybrid.P['teacher_continuous_unseen_functions'][(ep+seed)%3]
            wrong_family=hybrid.P['teacher_continuous_unseen_functions'][(ep+seed+1)%3]
            law=f21.EXAM_LAWS[(ep+seed)%len(f21.EXAM_LAWS)]
            wrong_law=f21.EXAM_LAWS[(ep+seed+1)%len(f21.EXAM_LAWS)]
            rng=np.random.default_rng(ws+830198)
            node,rel=f21.random_state(rng,adj)
            truth_support=repro.novel_support(rng,adj,f21.theta(law),family,f21,K=96)
            rng2=np.random.default_rng(ws+830198)
            node2,rel2=f21.random_state(rng2,adj)
            assert np.array_equal(node,node2) and np.array_equal(rel,rel2)
            false_support=repro.novel_support(rng2,adj,f21.theta(wrong_law),wrong_family,f21,K=96)
            assert np.array_equal(truth_support[:,:6],false_support[:,:6])
            latent={'F23_true_support':nets['F23'].latent(hybrid.tensor(truth_support)),
                'F23_wrong_support':nets['F23'].latent(hybrid.tensor(false_support)),
                'F22_true_support':nets['F22'].latent(hybrid.tensor(truth_support))}
            states={name:(node.copy(),rel.copy()) for name in latent}
            first={name:None for name in latent}
            maxerr={name:0. for name in latent}
            changed=0;accepted_count=0
            teacher_state=template.state;true_node,true_rel=node.copy(),rel.copy()
            for tick in range(90):
                w=nc4.N.scheduled_world(template,teacher_state,tick,sched)
                gold=nc4.N.reference_transition(w)
                action=hybrid.coupled_action(w,nc4.N.reference_joint(w),adj,f21,case_fn,bind_fn)
                accepted_count+=len(nc4.N.reference_joint(w))
                changed+=int(np.count_nonzero(action)>0)
                nn,rr=repro.novel_teacher(true_node,true_rel,adj,action,f21.theta(law),family,f21)
                for name in latent:
                    net=nets[name.split('_')[0]]
                    pn,pr=hybrid.update_cont(net,states[name],adj,action,latent[name])
                    error=max(float(np.abs(pn-nn).max()),float((np.abs(pr-rr)*adj).max()))
                    if first[name] is None and error>.05:first[name]=tick+1
                    maxerr[name]=max(maxerr[name],error)
                    states[name]=(pn,pr)
                true_node,true_rel=nn,rr;teacher_state=gold[0]
            results.append({'ws':ws,'seed':seed,'episode':ep,'graph':graph,'family':family,
                'changed_ticks':changed,'teacher_accepted':accepted_count,
                'first_error':first,'max_error':maxerr,'H90':{k:int(v is None) for k,v in first.items()}})
        print('ABLATION SEED',seed,'complete',round(time.time()-t0,1),'seconds',flush=True)
    out={'protocol_sha256':hashlib.sha256((R/'configs/POSTHOC_ABLATION_PROTOCOL.json').read_bytes()).hexdigest(),
         'n':len(results),'metrics':{},'rows':results}
    for k in ('F23_true_support','F23_wrong_support','F22_true_support'):
        out['metrics'][k]={'H90':sum(r['H90'][k] for r in results),
                           'mean_max_error':float(np.mean([r['max_error'][k] for r in results]))}
    out['teacher_activity']={'avg_accepted':float(np.mean([r['teacher_accepted'] for r in results])),
                             'avg_changed_ticks':float(np.mean([r['changed_ticks'] for r in results]))}
    (R/'results/SUPPORT_ABLATION.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('ABLATION FINISHED',out['metrics'],out['teacher_activity'])
if __name__=='__main__':run()
