"""Integrated warehouse: colleague's layout and online orders + V4 RL interface."""
import numpy as np
from collections import deque
MOVES=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]],dtype=int)

def cyclic_components(edges):
    """Directed wait-for graph with possibly multiple outgoing edges."""
    # Small fleet: reachable sets identify strongly connected components.
    reach=[]
    for i in range(len(edges)):
        seen=set(); todo=list(edges[i])
        while todo:
            j=todo.pop()
            if j not in seen:
                seen.add(j); todo.extend(edges[j]-seen)
        reach.append(seen)
    return {frozenset(j for j in reach[i] if i in reach[j]) for i in range(len(edges)) if i in reach[i]}

class WarehouseEnv:
    def __init__(self,size=10,num_robots=4,max_steps=160,dynamic_obstacles=True,
                 arrival_rate=.15,seed=42,radius=3,layout="standard",deadlock_steps=3):
        if size<8 or max_steps<1 or not 0<=arrival_rate<=1 or deadlock_steps<1:
            raise ValueError("Invalid environment parameters")
        self.size=size; self.num_robots=num_robots; self.n=num_robots
        self.max_steps=max_steps;self.dynamic_obstacles_enabled=dynamic_obstacles
        self.arrival_rate=arrival_rate;self.seed=seed;self.radius=radius
        self.deadlock_steps=deadlock_steps;self.layout=layout
        self.static_obstacles={(r,c) for r in range(2,size-2) for c in (2,3,6,7) if c<size-1}
        if layout=="standard":
            self.static_obstacles.discard((4,2));self.static_obstacles.discard((5,7))
        elif layout!="bottleneck": raise ValueError("Unknown layout")
        self.free=[(r,c) for r in range(size) for c in range(size) if (r,c) not in self.static_obstacles]
        if not 1<=self.n<=len(self.free)-2: raise ValueError("Fleet size exceeds free space")
        self.maps={}
        for goal in self.free:
            d=np.full((size,size),np.inf,dtype=np.float32);d[goal]=0; q=deque([goal])
            while q:
                p=q.popleft()
                for dr,dc in MOVES[1:]:
                    v=(p[0]+int(dr),p[1]+int(dc))
                    if self._valid_static(v) and np.isinf(d[v]):
                        d[v]=d[p]+1;q.append(v)
            self.maps[goal]=d
        self.reset(seed)

    def _valid_static(self,p):
        return 0<=p[0]<self.size and 0<=p[1]<self.size and p not in self.static_obstacles

    def _valid(self,p):
        return self._valid_static(p) and p not in self.dynamic_obstacles

    def _order(self,t):
        i,j=self.rng.choice(len(self.free),2,replace=False)
        return dict(pickup=self.free[i],delivery=self.free[j],created_at=t)

    def reset(self,seed=None):
        if seed is not None: self.rng=np.random.default_rng(seed)
        self.step_count=0;self.delivered_orders=0;self.conflict_count=0
        self.invalid_count=0;self.energy_consumed=0;self.deadlock_events=0
        self.deadlock_steps_count=0;self.stall_events=0;self.stall_run=0
        self.delivery_times=[];self.deadlock_cycles={};self.dynamic_obstacles=set()
        self.dynamic_activations=0
        # Keep colleague's eight perimeter starts, then add distinct free cells.
        m=self.size-1;k=self.size//2
        starts=[(0,0),(0,m),(m,0),(m,m),(0,k),(m,k),(k,0),(k,m)]
        remainder=[p for p in self.free if p not in starts]
        self.positions=(starts+remainder)[:self.n]
        self.goals=[None]*self.n;self.orders=[None]*self.n
        self.waiting_steps=np.zeros(self.n,dtype=int)
        self.order_queue=[self._order(0) for _ in range(self.n)]
        # Generate the exogenous offer stream once; identical for all methods
        # on a given seed. Obstacle activation may be suppressed for safety.
        self.arrivals={t:self._order(t) for t in range(1,self.max_steps+1)
                       if self.rng.random()<self.arrival_rate}
        self.obstacle_schedule={t:self.free[self.rng.integers(len(self.free))]
                                for t in range(1,self.max_steps+1,3)
                                if self.dynamic_obstacles_enabled and self.rng.random()<.3}
        self.total_offered=len(self.order_queue)
        self._assign_orders()
        return self.observe()

    def _assign_orders(self):
        # Reserve both endpoints while an order is active. Prevent CBS from
        # receiving two simultaneous persistent goals at the same cell.
        reserved={p for o in self.orders if o for p in (o["pickup"],o["delivery"])}
        for i in range(self.n):
            if self.orders[i] is not None:continue
            for j,o in enumerate(self.order_queue):
                endpoints={o["pickup"],o["delivery"]}
                if endpoints&reserved or endpoints&self.dynamic_obstacles:continue
                # Do not assign an endpoint to a robot currently occupied by another idle robot.
                parked={self.positions[k] for k in range(self.n) if k!=i and self.orders[k] is None}
                if endpoints&parked:continue
                self.orders[i]={**self.order_queue.pop(j),"status":"to_pickup"}
                self.goals[i]=o["pickup"];reserved.update(endpoints);break

    def _hint(self,p,g):
        if g is None or p==g:return np.zeros(2,dtype=np.float32)
        options=[(self.maps[g][(p[0]+int(dr),p[1]+int(dc))],i) for i,(dr,dc) in enumerate(MOVES[1:],1)
                 if self._valid_static((p[0]+int(dr),p[1]+int(dc)))]
        return MOVES[min(options)[1]].astype(np.float32) if options else np.zeros(2,dtype=np.float32)

    def observe(self):
        p=np.asarray(self.positions);scale=self.size-1
        hints=np.stack([self._hint(pos,g) for pos,g in zip(self.positions,self.goals)])
        blocked=np.array([[not self._valid(tuple(pos+d)) for d in MOVES[1:]] for pos in p],dtype=bool)
        # Idle robot stays parked; expose this to both actors with a wait-only mask.
        blocked[np.array([g is None for g in self.goals])]=True
        carrying=np.array([o is not None and o["status"]=="to_delivery" for o in self.orders])
        local=np.column_stack((p/scale,hints,carrying,blocked,np.minimum(self.waiting_steps,10)/10)).astype(np.float32)
        rel=(p[None,:,:]-p[:,None,:])/scale;dist=np.abs(p[None,:,:]-p[:,None,:]).sum(-1)
        neighbors=np.concatenate((rel,np.broadcast_to(hints[None,:,:],(self.n,self.n,2)),
             np.broadcast_to(carrying[None,:,None],(self.n,self.n,1)),(dist/(2*scale))[...,None]),axis=-1).astype(np.float32)
        mask=(dist<=self.radius)&~np.eye(self.n,dtype=bool);neighbors[~mask]=0
        return dict(local=local,neighbors=neighbors,neighbor_mask=mask,global_state=local.copy())

    def step(self,actions):
        a=np.asarray(actions)
        if a.shape!=(self.n,) or not np.issubdtype(a.dtype,np.integer) or np.any((a<0)|(a>4)):
            raise ValueError("Expected N integer action IDs 0..4")
        old=self.positions.copy();goals=self.goals.copy()
        intentions=[tuple(np.asarray(p)+MOVES[a[i]]) if goals[i] is not None else p for i,p in enumerate(old)]
        invalid=np.array([not self._valid(p) for p in intentions])
        proposal=[old[i] if invalid[i] else p for i,p in enumerate(intentions)]
        conflicts=set()
        # Iterative cancellation resolves chain conflicts after earlier rejection.
        while True:
            reject=set()
            for i in range(self.n):
                for j in range(i+1,self.n):
                    if proposal[i]==proposal[j] or (proposal[i]==old[j] and proposal[j]==old[i]):
                        reject.update((i,j))
            conflicts|=reject
            changes={i for i in reject if proposal[i]!=old[i]}
            if not changes:break
            for i in changes:proposal[i]=old[i]
        self.positions=proposal
        if len(set(proposal))!=self.n:raise RuntimeError("Collision invariant failed")
        moved=np.array([p!=q for p,q in zip(old,proposal)])
        active=np.array([g is not None for g in goals])
        progress=np.array([0 if g is None else self.maps[g][p]-self.maps[g][q] for p,q,g in zip(old,proposal,goals)])
        flag=np.array([i in conflicts for i in range(self.n)])
        self.waiting_steps=np.where(active&~moved,self.waiting_steps+1,0)
        reward=(progress-.02*active-.02*moved-.5*(flag|invalid)-.1*((a==0)&active)).astype(np.float32)
        self.step_count+=1;self.energy_consumed+=int(moved.sum());self.conflict_count+=len(conflicts);self.invalid_count+=int(invalid.sum())
        # Observed blocking dependency: attempted move into a stationary robot's
        # occupied cell. Persistent cycles count once on activation.
        edges=[set() for _ in range(self.n)];occupant={p:i for i,p in enumerate(old)}
        for i in range(self.n):
            j=occupant.get(intentions[i])
            if active[i] and a[i]!=0 and j is not None and j!=i and not moved[i] and not moved[j]:
                edges[i].add(j)
        cycles=cyclic_components(edges);prev=self.deadlock_cycles
        self.deadlock_cycles={c:prev.get(c,0)+1 for c in cycles}
        self.deadlock_events+=sum(t==self.deadlock_steps for t in self.deadlock_cycles.values())
        self.deadlock_steps_count+=int(any(t>=self.deadlock_steps for t in self.deadlock_cycles.values()))
        completed=0;task_progress=False
        for i,o in enumerate(self.orders):
            if o is None:continue
            if o["status"]=="to_pickup" and proposal[i]==o["pickup"]:
                o["status"]="to_delivery";self.goals[i]=o["delivery"];reward[i]+=5;task_progress=True
            elif o["status"]=="to_delivery" and proposal[i]==o["delivery"]:
                self.delivered_orders+=1;completed+=1;task_progress=True;reward[i]+=20
                self.delivery_times.append(self.step_count-o["created_at"])
                self.orders[i]=None;self.goals[i]=None;self.waiting_steps[i]=0
        self.stall_run=self.stall_run+1 if active.any() and not moved.any() and not task_progress else 0
        self.stall_events+=int(self.stall_run==10)
        if self.step_count in self.arrivals:
            self.order_queue.append(self.arrivals[self.step_count].copy());self.total_offered+=1
        # Reveal next-step obstacle before the policy selects actions.
        if (self.step_count-1)%3==0:
            self.dynamic_obstacles.clear()
            p=self.obstacle_schedule.get(self.step_count)
            if p is not None and p not in self.positions and p not in self.goals:
                self.dynamic_obstacles.add(p);self.dynamic_activations+=1
        self._assign_orders()
        info=self._get_info();info["completed_this_step"]=completed
        return self.observe(),reward,self.step_count>=self.max_steps,info

    def _get_info(self):
        return dict(positions=self.positions.copy(),goals=self.goals.copy(),
            delivered=self.delivered_orders,conflicts=self.conflict_count,invalid=self.invalid_count,
            energy_proxy=self.energy_consumed,stall_events=self.stall_events,deadlock_events=self.deadlock_events,
            deadlock_steps=self.deadlock_steps_count,steps=self.step_count,offered=self.total_offered,
            remaining=len(self.order_queue)+sum(o is not None for o in self.orders),
            average_delivery_time=float(np.mean(self.delivery_times)) if self.delivery_times else float("nan"),
            dynamic_activations=self.dynamic_activations)

    def get_state(self):
        return dict(size=self.size,positions=self.positions.copy(),goals=self.goals.copy(),
                    static_obstacles=self.static_obstacles.copy(),dynamic_obstacles=self.dynamic_obstacles.copy())
