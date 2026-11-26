#!/usr/bin/env python3
"""A reusable inference-only heterogeneous world adapter for TWM ORION F24.

The NC4 ensemble selects typed effects and the frozen F23/F22 network predicts
continuous graph changes from the *executed* selected typed effects. This bridge
uses generic entity binding, not an oracle mask or hidden numeric law.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
import hybrid

@dataclass
class HybridState:
    typed: Any
    node: np.ndarray
    relation: np.ndarray

@dataclass
class HybridEvidence:
    adjacency: np.ndarray
    support: np.ndarray
    fitted_latent: Any

class HybridPredictor:
    def __init__(self,seed:int=811, typed_arm:str='NC4', continuous_arm:str='F23'):
        if typed_arm not in ('NC3','NC4'):raise ValueError(typed_arm)
        if continuous_arm not in ('F22','F23'):raise ValueError(continuous_arm)
        self.seed=seed;self.typed_arm=typed_arm;self.continuous_arm=continuous_arm
        self.deps=hybrid.dependencies()
        self.model=hybrid.load_models(seed,self.deps[3],self.deps[-1])[continuous_arm]
    @torch.no_grad()
    def context(self,adjacency:np.ndarray,support:np.ndarray)->HybridEvidence:
        adj=np.asarray(adjacency,dtype=np.float32)
        sup=np.asarray(support,dtype=np.float32)
        if adj.shape!=(self.deps[1].E,) or sup.ndim!=2 or sup.shape[1]!=11:
            raise ValueError(f'Unexpected adjacency/support shapes: {adj.shape}, {sup.shape}')
        z=self.model.latent(hybrid.tensor(sup),True)
        return HybridEvidence(adj,sup,z)
    @torch.no_grad()
    def predict_step(self,template:Any,state:HybridState,tick:int,schedule:str,evidence:HybridEvidence):
        nc4,f21,f22,f23,repro,case_fn,bind_fn,v2,nf=self.deps
        w=nc4.N.scheduled_world(template,state.typed,tick,schedule)
        scores,loc=nc4.candidates(w,self.seed)
        selected=int(scores['prob_mean' if self.typed_arm=='NC4' else 'matched_NC3'].argmax())
        chosen=tuple(loc[j] for j in range(len(loc)) if selected&(1<<j))
        state_typed,accepted,diag=nc4.N.write_joint(w,chosen)
        act=hybrid.coupled_action(w,chosen if accepted else (),evidence.adjacency,f21,case_fn,bind_fn)
        nxtnode,nxtrel=hybrid.update_cont(self.model,(state.node,state.relation),evidence.adjacency,
                                          act,evidence.fitted_latent)
        next_state=HybridState(state_typed,nxtnode,nxtrel)
        diagnostics={'requested_mask':selected,'selected_bindings':chosen,'accepted':bool(accepted),
                     'numeric_invalid':bool(diag['invalid_numeric']),
                     'relation_conflicts':int(diag['opposed_relations']),
                     'continuous_action_edges':int((act>0).sum())}
        return next_state,diagnostics

def smoke():
    model=HybridPredictor(811,'NC4','F23')
    nc4,f21,f22,f23,repro,case_fn,bind_fn,v2,nf=model.deps
    world=hybrid.make_case(811,1,'mixed_OOD',nc4,f21,repro,v2)
    evidence=model.context(world['adj'],world['support'])
    old=HybridState(world['template'].state,world['node'],world['rel'])
    new,diag=model.predict_step(world['template'],old,0,world['schedule'],evidence)
    assert new.node.shape==(6,2) and new.relation.shape==(15,)
    assert all(np.isfinite(x).all() for x in (new.node,new.relation))
    # Mode and support permutation must not change the actual state.
    shuffled=model.context(world['adj'],world['support'][::-1].copy())
    again,_=model.predict_step(world['template'],old,0,world['schedule'],shuffled)
    assert np.allclose(new.node,again.node,atol=1e-5)
    assert np.allclose(new.relation,again.relation,atol=1e-5)
    assert new.typed==again.typed
    assert not set(HybridPredictor.predict_step.__code__.co_names)&{'reference_joint','reference_transition','novel_teacher'}
    print('API SMOKE PASS:',diag)

if __name__=='__main__':smoke()
