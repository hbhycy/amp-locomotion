"""Exercise simplified AMP/PPO updates on a synthetic, two-channel CPU task."""
import json
import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, outputs))


def actor_dist(actor, obs):
    return Independent(Normal(actor(obs), 0.35), 1)


def snapshot(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def main(seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    # Unit circle transitions and a damped point mass. No robot, clip or checkpoint.
    phase = np.arange(513) * (2 * np.pi / 64)
    ref = np.stack((np.sin(phase), np.cos(phase)), axis=1)
    expert = tensor(np.column_stack([ref[:-1], ref[1:]]))
    actor = network(3, 1)
    discriminator = network(4, 1)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    disc_opt = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
    actor_start, disc_start = snapshot(actor), snapshot(discriminator)
    obs, actions, log_probs, pairs, task_rewards, ends = [], [], [], [], [], []
    command = 0.30
    pos = vel = 0.0
    for step in range(256):
        state = tensor([pos, vel, command])
        with torch.no_grad():
            dist = actor_dist(actor, state)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
        before = (pos, vel)
        vel = 0.90 * vel + 0.10 * action.tanh().item()
        pos += 0.02 * vel
        obs.append(state)
        actions.append(action)
        pairs.append((*before, pos, vel))
        task_rewards.append(np.exp(-((vel - command) / 0.25)**2))
        ends.append((step + 1) % 64 == 0)
        if ends[-1]:
            pos = vel = 0.0

    policy_pairs = tensor(pairs)
    for _ in range(4):
        real = discriminator(expert[torch.randint(len(expert), (64,))])
        fake = discriminator(policy_pairs[torch.randint(len(pairs), (64,))])
        loss = 0.5 * ((real - 1).square().mean() + (fake + 1).square().mean())
        disc_opt.zero_grad()
        loss.backward()
        disc_opt.step()

    with torch.no_grad():
        style = (1 - 0.25 * (discriminator(policy_pairs).flatten() - 1).square()).clamp_min(0)
        rewards = 0.5 * (tensor(task_rewards) + style)
        returns = torch.empty_like(rewards)
        future = 0.0
        for i in reversed(range(len(rewards))):
            future = rewards[i] + 0.99 * future * (not ends[i])
            returns[i] = future
        advantage = (returns - returns.mean()) / (returns.std() + 1e-8)
    for _ in range(3):
        ratio = (actor_dist(actor, torch.stack(obs)).log_prob(torch.stack(actions))
                 - torch.stack(log_probs)).exp()
        objective = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        actor_opt.zero_grad()
        (-objective.mean()).backward()
        actor_opt.step()

    result = dict(seed=seed, expert_pairs=len(expert), policy_pairs=len(pairs),
                  style_reward_mean=style.mean().item(),
                  task_reward_mean=float(np.mean(task_rewards)),
                  actor_change=(snapshot(actor)-actor_start).norm().item(),
                  discriminator_change=(snapshot(discriminator)-disc_start).norm().item())
    assert result["actor_change"] > 0 and result["discriminator_change"] > 0
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    return result


if __name__ == "__main__":
    main()
