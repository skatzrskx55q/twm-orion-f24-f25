#!/usr/bin/env python3
"""TWM ORION F25: pre-frozen informative stress, same F24 inference and evaluator.

Only the new external episode constructor changes: resource capacities and initial
stocks are set using the ORIGINAL NC4 pre-existing informative stress procedure.
The four policies, score computation, neural models, and success test are identical
to F24. Historical F24 results are retained even if its original gate fails.
"""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PF=ROOT/'configs/PROTOCOL_FROZEN.json'
P=json.loads(PF.read_text());PH=hashlib.sha256(PF.read_bytes()).hexdigest()
assert PH==(ROOT/'configs/PROTOCOL_SHA256.txt').read_text().strip()
F24=ROOT.parent/'TWM_ORION_F24'
sys.path.insert(0,str(F24/'code'))
import hybrid as h

def make_case(seed,ep,suite,nc4,f21,repro,v2):
    from ensemble_informative import informative_template
    assert suite=='informative_high_amplitude'
    ws=P['world_base']+seed*13021+ep*673
    amt=P['amounts'][(ep+seed)%len(P['amounts'])]
    schedule=P['schedules'][(ep+seed)%len(P['schedules'])]
    profile=P['profiles'][(ep+seed)%len(P['profiles'])]
    template=informative_template(ws,'f25_informative_high_amp',amt,profile)
    graph=P['graph_cycle'][(ep+seed)%len(P['graph_cycle'])]
    adj=repro.other_graph_mask(graph,f21) if graph in ('complete6','alternating_bipartite','wheel6') else f21.graph_mask(graph)
    family=P['continuous_functions'][(ep+seed)%3]
    law=f21.EXAM_LAWS[(ep+seed)%len(f21.EXAM_LAWS)]
    theta=f21.theta(law)
    rng=np.random.default_rng(ws+830198)
    node,rel=f21.random_state(rng,adj)
    support=repro.novel_support(rng,adj,theta,family,f21,K=96)
    return {'ws':ws,'amount':amt,'schedule':schedule,'profile':profile,'graph':graph,
           'family':family,'law_diagnostic':str(law),'theta_eval':theta,
           'template':template,'adj':adj,'node':node,'rel':rel,'support':support}

def episode(seed,ep,dep,nets):
    # Reuse exactly F24 90-step inference. No monkeypatch of any trained component.
    # Only substitute an externally generated, higher-amplitude test scenario.
    prior=h.make_case
    h.make_case=make_case
    try:return h.run_episode(seed,ep,'informative_high_amplitude',dep,nets)
    finally:h.make_case=prior

def run(seed,limit=None):
    dep=h.dependencies();nets=h.load_models(seed,dep[3],dep[-1]);t=time.monotonic()
    n=P['episodes_per_seed'] if limit is None else min(limit,P['episodes_per_seed'])
    part=ROOT/'results/partials';part.mkdir(exist_ok=True)
    rows=[]
    for ep in range(n):
        fp=part/f'{seed}_{ep:03}.json'
        if fp.exists():
            row=json.loads(fp.read_text());assert row['world_seed']==P['world_base']+seed*13021+ep*673
        else:
            row=episode(seed,ep,dep,nets)
            tmp=fp.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2,ensure_ascii=False)+'\n');tmp.replace(fp)
        rows.append(row)
        if ep%8==7:print('F25',seed,ep+1,'/',n,'elapsed',round(time.monotonic()-t,1),flush=True)
    out={'seed':seed,'protocol_sha256':PH,'rows':rows,'summary':h.aggregate(rows),'elapsed_s':round(time.monotonic()-t,2)}
    if limit is None:(ROOT/'results'/f'F25_{seed}.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('F25 FINAL',seed,out['summary'],flush=True)
    return out

def report():
    rows=[r for seed in P['seeds'] for r in json.loads((ROOT/'results'/f'F25_{seed}.json').read_text())['rows']]
    s=h.aggregate(rows)
    f24=json.loads((F24/'results/SUMMARY.json').read_text())
    high=s['joint'];a=f24['suites']['mixed_OOD']['joint'];b=f24['suites']['typed_recombination']['joint'];n=s['n']
    pp=P['promotion_gate'];gain=lambda x,y:(high[x]['H90']-high[y]['H90'])/n*100
    tests={
      'high_vs_NC3_F23':gain('NC4+F23','NC3+F23')>=pp['high_amount_gain_nc4_f23_vs_nc3_f23_pp'],
      'high_vs_NC4_F22':gain('NC4+F23','NC4+F22')>=pp['high_amount_gain_nc4_f23_vs_nc4_f22_pp'],
      'F24_mixed_nonregression':a['NC4+F23']['H90']>=max(a['NC3+F23']['H90'],a['NC4+F22']['H90']),
      'F24_typed_nonregression':b['NC4+F23']['H90']>=max(b['NC3+F23']['H90'],b['NC4+F22']['H90']),
      'nonvacuous_accepted':s['teacher']['mean_accepted_actions']>=pp['mean_teacher_actions_min'],
      'nonvacuous_continuous':s['teacher']['mean_continuous_changed_ticks']>=pp['mean_continuous_changed_ticks_min'],
      'zero_action_episodes':s['teacher']['zero_action_episodes']<=pp['zero_action_episodes_max']}
    report={'stage':'F25','protocol_sha256':PH,'high_amplitude':s,'F24_original_gate':f24['gate'],
      'F24_original_decision':f24['decision'],'tests':tests,
      'gains_pp':{'NC4+F23_vs_NC3+F23':gain('NC4+F23','NC3+F23'),
                'NC4+F23_vs_NC4+F22':gain('NC4+F23','NC4+F22')},
      'decision':'ACCEPT_F25_HYBRID_INTEGRATION_NOT_NC5' if all(tests.values()) else 'REJECT_F25_PROMOTION'}
    (ROOT/'results/SUMMARY.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('F25 DECISION',report['decision'],tests,flush=True)
    return report

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=['pilot','exam','report'])
    ap.add_argument('--seed',type=int,default=811);ap.add_argument('--limit',type=int,default=None)
    args=ap.parse_args()
    if args.cmd=='pilot':run(args.seed,args.limit or 2)
    if args.cmd=='exam':run(args.seed,args.limit)
    if args.cmd=='report':report()
