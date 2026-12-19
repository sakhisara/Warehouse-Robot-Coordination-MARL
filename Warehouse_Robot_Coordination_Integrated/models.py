"""Independent Actor-Critic and attention-based centralized-training Actor-Critic."""
import torch
from torch import nn
from torch.distributions import Categorical

def mask_static_actions(logits,obs):
    # Wait always available. Static wall/obstacle flags occupy local columns 5:9.
    blocked=obs["local"][...,5:9] > 0.5
    wait=torch.zeros_like(blocked[...,:1])
    return logits.masked_fill(torch.cat((wait,blocked),dim=-1),-1e9)

def mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),
                         nn.Tanh(),nn.Linear(hidden,out_dim))

def tensors(obs, device):
    return {k:torch.as_tensor(v,device=device,dtype=torch.bool if k=="neighbor_mask"
                             else torch.float32) for k,v in obs.items()}

class IndependentAC(nn.Module):
    """Separate actor and critic parameters per robot; local observations only."""
    def __init__(self,n_robots,local_dim=10,n_actions=5,hidden=64):
        super().__init__()
        self.n_robots = n_robots
        self.actors = nn.ModuleList([mlp(local_dim,hidden,n_actions) for _ in range(n_robots)])
        self.critics = nn.ModuleList([mlp(local_dim,hidden,1) for _ in range(n_robots)])

    def policy(self,obs):
        x=obs["local"]
        if x.shape[-2]!=self.n_robots:
            raise ValueError("Independent baseline must be trained for this fleet size.")
        logits=torch.stack([m(x[...,i,:]) for i,m in enumerate(self.actors)],dim=-2)
        return mask_static_actions(logits,obs)

    def value(self,obs):
        x=obs["local"]
        return torch.stack([m(x[...,i,:]).squeeze(-1) for i,m in enumerate(self.critics)],dim=-1)

class AttentionCTDE(nn.Module):
    """Shared local actor with masked neighbor attention, and a centralized, per-robot critic."""
    def __init__(self,local_dim=10,neighbor_dim=6,n_actions=5,hidden=64):
        super().__init__()
        self.hidden=hidden
        self.self_encoder=nn.Sequential(nn.Linear(local_dim,hidden),nn.Tanh())
        self.neighbor_encoder=nn.Sequential(nn.Linear(neighbor_dim,hidden),nn.Tanh())
        self.query=nn.Linear(hidden,hidden)
        self.key=nn.Linear(hidden,hidden)
        self.val=nn.Linear(hidden,hidden)
        self.actor=mlp(2*hidden,hidden,n_actions)
        self.global_encoder=nn.Sequential(nn.Linear(local_dim,hidden),nn.Tanh())
        self.global_critic=mlp(3*hidden+1,hidden,1)

    def attention(self,obs):
        x=self.self_encoder(obs["local"])
        e=self.neighbor_encoder(obs["neighbors"])
        q=self.query(x).unsqueeze(-2)
        scores=(q*self.key(e)).sum(-1)/(self.hidden**0.5)
        mask=obs["neighbor_mask"]
        weights=torch.softmax(scores.masked_fill(~mask,-1e9),dim=-1)*mask
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        context=(weights.unsqueeze(-1)*self.val(e)).sum(-2)
        return x,context,weights

    def policy(self,obs):
        x,context,_=self.attention(obs)
        return mask_static_actions(self.actor(torch.cat((x,context),dim=-1)),obs)

    def value(self,obs):
        z=self.global_encoder(obs["global_state"])
        n=torch.ones_like(z[...,:1,0])*z.shape[-2]/16
        features=torch.cat((z.mean(-2),z.max(-2).values,n),dim=-1)
        team=features.unsqueeze(-2).expand(*z.shape[:-1],features.shape[-1])
        return self.global_critic(torch.cat((z,team),dim=-1)).squeeze(-1)

def act(model,obs,device,greedy=False):
    # Execution uses policy ONLY, never the central critic.
    with torch.no_grad():
        logits=model.policy(tensors({k:v for k,v in obs.items() if k!="global_state"},device))
        actions=logits.argmax(-1) if greedy else Categorical(logits=logits).sample()
    return actions.cpu().numpy()
