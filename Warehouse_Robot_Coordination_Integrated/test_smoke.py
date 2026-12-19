"""Invariant tests: actual dependency cycles, chained rejections and common offer schedules."""
import numpy as np
import torch
from environment import WarehouseEnv,cyclic_components
from cbs import ConflictBasedSearch,CBSController
from models import IndependentAC,AttentionCTDE,tensors

def test():
    assert cyclic_components([{1},{0},set()])=={frozenset((0,1))}
    assert not cyclic_components([{1},{2},set()])
    for n in (2,4,8,16):
        e=WarehouseEnv(num_robots=n,max_steps=30,seed=19)
        f=WarehouseEnv(num_robots=n,max_steps=30,seed=19)
        assert e.arrivals==f.arrivals and e.obstacle_schedule==f.obstacle_schedule
        o=e.observe();assert o["local"].shape==(n,10) and o["neighbors"].shape==(n,n,6)
        for model in (IndependentAC(n),AttentionCTDE()):
            obs=tensors(o,"cpu");logits=model.policy(obs);v=model.value(obs)
            assert logits.shape==(n,5) and v.shape==(n,) and torch.isfinite(v).all()
        for t in range(30):
            o,r,d,i=e.step(e.rng.integers(0,5,n))
            assert len(set(e.positions))==n and not set(e.positions)&e.dynamic_obstacles
            assert i["offered"]==i["remaining"]+i["delivered"]
        assert d
    # Explicit swap deadlock, persisted for three rejected attempts.
    e=WarehouseEnv(num_robots=2,max_steps=10,dynamic_obstacles=False,arrival_rate=0)
    e.positions=[(0,0),(0,1)];e.goals=[(0,5),(1,0)]
    e.orders=[dict(pickup=(0,5),delivery=(0,6),created_at=0,status="to_pickup"),
              dict(pickup=(1,0),delivery=(1,1),created_at=0,status="to_pickup")]
    for _ in range(4):o,r,d,i=e.step([4,3])
    assert i["deadlock_events"]==1 and i["deadlock_steps"]==2
    # Chain collision: two robots target occupied cell and a third follows.
    e=WarehouseEnv(num_robots=3,max_steps=10,dynamic_obstacles=False,arrival_rate=0)
    e.positions=[(0,0),(0,1),(0,3)];e.goals=[(1,0),(1,1),(1,3)]
    e.orders=[dict(pickup=g,delivery=(2,i),created_at=0,status="to_pickup") for i,g in enumerate(e.goals)]
    e.step([4,4,3])
    assert len(set(e.positions))==3 and e.positions==[(0,0),(0,1),(0,3)]
    planner=ConflictBasedSearch(5,set(),time_budget=1)
    paths=planner.plan([(0,0),(0,2)],[(0,2),(0,0)])
    assert paths and planner._conflict(paths) is None
    print("PASS: 2/4/8/16 robots, common demand, order accounting, model shapes, chain and swap conflicts, persistent cycle and CBS.")
if __name__=="__main__":test()
