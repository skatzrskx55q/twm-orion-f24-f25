#!/usr/bin/env python3
"""Clean-room consistency verification for TWM ORION F24/F25 release.

Run from any cwd: python verify_release.py. No network or training required.
"""
from __future__ import annotations
import hashlib,json,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def checksums():
    manifest=ROOT/'MANIFEST_SHA256.txt'
    assert manifest.exists(), 'Missing checksum manifest'
    lines=manifest.read_text().splitlines()
    for line in lines:
        expect,relative=line.split('  ',1)
        current=ROOT/relative
        assert current.is_file(),relative
        actual=sha(current)
        assert actual==expect,(relative,actual,expect)
    print('MANIFEST PASS',len(lines),flush=True)


def imports_and_checks():
    a=ROOT/'TWM_ORION_F24'; b=ROOT/'TWM_ORION_F25'
    for p in [a/'configs/PROTOCOL_FROZEN.json',b/'configs/PROTOCOL_FROZEN.json',
              a/'configs/POSTHOC_ABLATION_PROTOCOL.json']:
        expected=(p.parent/(p.stem.replace('PROTOCOL_FROZEN','PROTOCOL_SHA256').replace('POSTHOC_ABLATION_PROTOCOL','POSTHOC_ABLATION_SHA256')+'.txt'))
        assert expected.exists(),expected
        assert sha(p)==expected.read_text().strip()
    sys.path.insert(0,str(a/'code'))
    sys.path.insert(0,str(b/'code'))
    import hybrid,api,hybrid_f25
    assert hybrid.tests()
    api.smoke()
    dep=hybrid.dependencies()
    def check_row(suite,seed,ep):
        nets=hybrid.load_models(seed,dep[3],dep[-1])
        got=hybrid.run_episode(seed,ep,suite,dep,nets)
        saved=json.loads((a/'results'/f'{suite}_{seed}.json').read_text())['rows'][ep]
        assert got==saved,('F24 mismatch',suite,seed,ep)
        print('REPLAY F24',suite,seed,ep,'MATCHED',flush=True)
    check_row('mixed_OOD',811,0)
    check_row('typed_recombination',812,1)
    nets=hybrid.load_models(814,dep[3],dep[-1])
    got=hybrid_f25.episode(814,2,dep,nets)
    saved=json.loads((b/'results'/'F25_814.json').read_text())['rows'][2]
    assert got==saved,('F25 replay mismatch',814,2)
    print('REPLAY F25 HIGH_AMP 814 2 MATCHED',flush=True)
    s1=json.loads((a/'results/SUMMARY.json').read_text())
    s2=json.loads((b/'results/SUMMARY.json').read_text())
    assert s1['decision']=='REJECT_F24_PROMOTION'
    assert s2['decision']=='REJECT_F25_PROMOTION'
    assert s2['high_amplitude']['joint']['NC4+F23']['H90']==93
    x=json.loads((a/'results/SUPPORT_ABLATION.json').read_text())
    assert x['n']==36 and x['metrics']['F23_true_support']['H90']==36 and x['metrics']['F23_wrong_support']['H90']==1
    print('INTEGRITY PASS: F24 and F25 numerical summaries, ablation, original gates preserved',flush=True)

if __name__=='__main__':
    start=time.time()
    checksums();imports_and_checks()
    print('CLEAN QA PASS in',round(time.time()-start,1),'sec',flush=True)
