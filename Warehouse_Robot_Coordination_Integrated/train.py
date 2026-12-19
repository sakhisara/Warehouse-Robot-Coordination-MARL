"""On-policy A2C with GAE. Runs without the final teammate simulator."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Categorical
from models import IndependentAC,AttentionCTDE,tensors,act
from environment import WarehouseEnv

def make_env(n,seed,max_steps,arrival_rate=.15,dynamic=True,layout="standard"):
    return WarehouseEnv(num_robots=n,seed=seed,max_steps=max_steps,
                        arrival_rate=arrival_rate,dynamic_obstacles=dynamic,layout=layout)

def make_model(method,n):
    return IndependentAC(n) if method=="independent" else AttentionCTDE()

def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    env=make_env(args.robots,args.seed,args.horizon,args.arrival_rate,not args.static,args.layout)
    model=make_model(args.method,args.robots).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    name=f"{args.method}_{args.robots}_seed{args.seed}"
    obs=env.reset()
    episode_return=0.
    episode=0
    fields=["episode","mean_robot_return","delivered","conflicts","energy_proxy","stall_events","steps"]
    with (output/f"{name}_training.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        for update in range(args.updates):
            batch=[]
            for _ in range(args.rollout):
                state=tensors(obs,device)
                with torch.no_grad():
                    dist=Categorical(logits=model.policy(state))
                    action=dist.sample()
                    val=model.value(state)
                nxt,reward,done,info=env.step(action.cpu().numpy())
                r=torch.as_tensor(reward,device=device,dtype=torch.float32)
                episode_return+=float(r.mean())
                # Mixed individual/team return for CTDE; individual return for Independent AC.
                learning_r=0.8*r+0.2*r.mean() if args.method=="ctde" else r
                batch.append((state,action,val,learning_r,done))
                obs=nxt
                if done:
                    episode+=1
                    row={"episode":episode,"mean_robot_return":episode_return,
                         **{k:info.get(k,"") for k in fields[2:]}}
                    writer.writerow(row)
                    file.flush()
                    if episode%5==0 or episode==1:
                        print(f"{name} episode {episode}: {row}",flush=True)
                    obs=env.reset()
                    episode_return=0.
            with torch.no_grad():
                next_v=model.value(tensors(obs,device))
                gae=torch.zeros_like(next_v)
                advantages=[]
                targets=[]
                for _,_,v,r,done in reversed(batch):
                    nonterminal=0.0 if done else 1.0
                    delta=r+args.gamma*nonterminal*next_v-v
                    gae=delta+args.gamma*args.gae_lambda*nonterminal*gae
                    advantages.append(gae)
                    targets.append(gae+v)
                    next_v=v
                advantage=torch.stack(advantages[::-1])
                target=torch.stack(targets[::-1])
                advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
            states={key:torch.stack([b[0][key] for b in batch]) for key in batch[0][0]}
            actions=torch.stack([b[1] for b in batch])
            dist=Categorical(logits=model.policy(states))
            values=model.value(states)
            actor_loss=-(dist.log_prob(actions)*advantage).mean()
            critic_loss=(values-target).square().mean()
            entropy=dist.entropy().mean()
            loss=actor_loss+0.5*critic_loss-0.01*entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),0.5)
            optimizer.step()
    checkpoint=output/f"{name}.pt"
    torch.save({"method":args.method,"n_robots":args.robots,"model":model.state_dict(),
                "seed":args.seed,"arrival_rate":args.arrival_rate,"dynamic":not args.static,"layout":args.layout,"horizon":args.horizon},checkpoint)
    print(f"Saved {checkpoint}")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=["independent","ctde"],required=True)
    p.add_argument("--robots",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--updates",type=int,default=150)
    p.add_argument("--rollout",type=int,default=32)
    p.add_argument("--horizon",type=int,default=160)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--gamma",type=float,default=.99)
    p.add_argument("--gae-lambda",type=float,default=.95)
    p.add_argument("--arrival-rate",type=float,default=.15)
    p.add_argument("--static",action="store_true")
    p.add_argument("--layout",choices=["standard","bottleneck"],default="standard")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",default="results")
    train(p.parse_args())
if __name__=="__main__":
    main()
