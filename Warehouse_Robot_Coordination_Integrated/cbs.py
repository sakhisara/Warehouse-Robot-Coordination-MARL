"""Bounded CBS: space-time A*, vertex/edge constraints, persistent goal occupancy.
Limits are reported; a failed plan produces wait actions, never mislabeled fallback.
"""
from heapq import heappush,heappop
from itertools import count
from time import perf_counter

class ConflictBasedSearch:
    def __init__(self,size,obstacles,max_iterations=100,time_budget=.05,horizon=100):
        self.size=size;self.obstacles=set(obstacles);self.max_iterations=max_iterations
        self.time_budget=time_budget;self.horizon=horizon
        self.moves=((0,0),(-1,0),(1,0),(0,-1),(0,1))
        self.last_status="not_run";self.expanded=0

    def _valid(self,p):
        return 0<=p[0]<self.size and 0<=p[1]<self.size and p not in self.obstacles

    def _low(self,start,goal,agent,constraints,deadline):
        if not self._valid(start) or not self._valid(goal):return None
        vertices={(p,t) for a,k,p,q,t in constraints if a==agent and k=="v"}
        edges={(p,q,t) for a,k,p,q,t in constraints if a==agent and k=="e"}
        latest=max([t for p,t in vertices if p==goal]+[t+1 for p,q,t in edges if p==goal and q==goal]+[0])
        h=lambda p:abs(p[0]-goal[0])+abs(p[1]-goal[1])
        queue=[]; serial=count(); start_node=(start,0)
        if start_node in vertices:return None
        heappush(queue,(h(start),h(start),next(serial),start_node))
        parent={start_node:None}
        while queue:
            if perf_counter()>=deadline:return None
            _,_,_,state=heappop(queue);p,t=state
            if p==goal and t>=latest:
                path=[]
                while state is not None:path.append(state[0]);state=parent[state]
                return path[::-1]
            if t>=self.horizon:continue
            for dr,dc in self.moves:
                q=(p[0]+dr,p[1]+dc);nxt=(q,t+1)
                if not self._valid(q) or nxt in vertices or (p,q,t) in edges or nxt in parent:continue
                parent[nxt]=state;heappush(queue,(t+1+h(q),h(q),next(serial),nxt))
        return None

    @staticmethod
    def at(path,t):return path[min(t,len(path)-1)]

    def _conflict(self,paths):
        for t in range(max(map(len,paths),default=0)):
            for i in range(len(paths)):
                for j in range(i+1,len(paths)):
                    p,q=self.at(paths[i],t),self.at(paths[j],t)
                    if p==q:return (i,j,"v",p,None,t)
                    if t and self.at(paths[i],t-1)==q and self.at(paths[j],t-1)==p:
                        return (i,j,"e",q,p,t-1)
        return None

    def plan(self,starts,goals):
        self.expanded=0;deadline=perf_counter()+self.time_budget
        if len(starts)!=len(goals):raise ValueError("Mismatched agents")
        if len(set(goals))!=len(goals):self.last_status="duplicate_goals";return None
        paths=[self._low(p,g,i,(),deadline) for i,(p,g) in enumerate(zip(starts,goals))]
        if any(p is None for p in paths):
            self.last_status="time_limit" if perf_counter()>=deadline else "no_path";return None
        queue=[]; serial=count(); seen={frozenset()};cost=lambda ps:sum(len(p)-1 for p in ps)
        heappush(queue,(cost(paths),next(serial),frozenset(),paths))
        while queue and self.expanded<self.max_iterations and perf_counter()<deadline:
            _,_,cs,paths=heappop(queue);self.expanded+=1
            cf=self._conflict(paths)
            if cf is None:self.last_status="success";return paths
            i,j,kind,p,q,t=cf
            for agent in (i,j):
                constraint=(agent,kind,p,q,t) if kind=="v" or agent==i else (agent,kind,q,p,t)
                new=cs|{constraint}
                if new in seen:continue
                seen.add(new)
                path=self._low(starts[agent],goals[agent],agent,new,deadline)
                if path is None:continue
                updated=paths.copy();updated[agent]=path
                heappush(queue,(cost(updated),next(serial),new,updated))
        self.last_status="time_limit" if perf_counter()>=deadline else "node_limit" if self.expanded>=self.max_iterations else "no_path"
        return None

class CBSController:
    def __init__(self,budget=.05,max_iterations=100):
        self.budget=budget;self.max_iterations=max_iterations
        self.success=0;self.failed=0;self.total_time=0.;self.reused=0
        self.cache=None;self.status_counts={}

    def actions(self,env):
        active=[i for i,g in enumerate(env.goals) if g is not None]
        actions=[0]*env.n
        if not active:return actions
        obstacles=env.static_obstacles|env.dynamic_obstacles|{env.positions[i] for i in range(env.n) if i not in active}
        starts=tuple(env.positions[i] for i in active);goals=tuple(env.goals[i] for i in active)
        key=(tuple(active),goals,frozenset(obstacles))
        t=perf_counter()
        if self.cache is not None and self.cache[0]==key and all(path[0]==p for path,p in zip(self.cache[1],starts)):
            paths=self.cache[1];self.reused+=1
        else:
            planner=ConflictBasedSearch(env.size,obstacles,self.max_iterations,self.budget)
            paths=planner.plan(starts,goals)
            self.status_counts[planner.last_status]=self.status_counts.get(planner.last_status,0)+1
            if paths is None:
                self.failed+=1;self.cache=None
                self.total_time+=perf_counter()-t;return actions
            self.success+=1
        mapping={(0,0):0,(-1,0):1,(1,0):2,(0,-1):3,(0,1):4}
        for i,path in zip(active,paths):
            if len(path)>1:actions[i]=mapping[(path[1][0]-path[0][0],path[1][1]-path[0][1])]
        self.cache=(key,[p[1:] if len(p)>1 else p for p in paths])
        self.total_time+=perf_counter()-t
        return actions
