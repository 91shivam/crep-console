"""§10.5 Guided joint sender-receiver learning (REINFORCE + Gumbel-softmax aux loss, Table 6).

Requires PyTorch: `pip install torch`.
"""
import argparse

GOALS_LIST = [(0, 0), (0, 7), (7, 0), (7, 7)]
HORIZON = 30

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
except ImportError as exc:
    raise SystemExit("PyTorch is required to run crep_10_5_guided_joint.py (pip install torch).") from exc


def vector_state(pos):
    return pos.float() / 7.0


def sender_state(pos, goal):
    return torch.cat((vector_state(pos), F.one_hot(goal, 4).float()), dim=1)


def receiver_state(pos, payload, check, t):
    rem = torch.full((pos.shape[0], 1), (HORIZON - t) / HORIZON, device=pos.device)
    return torch.cat((vector_state(pos), F.one_hot(payload, 4).float(), F.one_hot(check, 5).float(), rem), dim=1)


def critic_state(pos, goal, t):
    rem = torch.full((pos.shape[0], 1), (HORIZON - t) / HORIZON, device=pos.device)
    return torch.cat((vector_state(pos), F.one_hot(goal, 4).float(), rem), dim=1)


def next_pos(pos, destination):
    delta = destination - pos
    dx, dy = delta[:, 0], delta[:, 1]
    use_x = dx.abs() > dy.abs()
    step_x = torch.where(use_x, dx.sign(), torch.zeros_like(dx))
    step_y = torch.where(~use_x, dy.sign(), torch.zeros_like(dy))
    return (pos + torch.stack((step_x, step_y), dim=-1)).clamp(0, 7)


def corrupt(symbols, count, p, gen=None):
    u = torch.rand(symbols.shape, device=symbols.device, generator=gen)
    alt = torch.randint(count - 1, symbols.shape, device=symbols.device, generator=gen)
    replaced = torch.where(alt < symbols, alt, alt + 1)
    return torch.where(u < p, replaced, symbols)


def guided_symbol(onehot, count, p):
    # Straight-through categorical replacement for the auxiliary decoder.
    idx = onehot.argmax(-1)
    noisy = F.one_hot(corrupt(idx, count, p), count).float()
    return noisy + (onehot - onehot.detach())


class JointModel(nn.Module):
    def __init__(self, hidden=64, allow_ask=True):
        super().__init__()
        self.allow_ask = allow_ask
        self.sender = nn.Sequential(nn.Linear(6, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 9))
        self.receiver = nn.Sequential(nn.Linear(12, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 5 if allow_ask else 4))
        self.critic = nn.Sequential(nn.Linear(7, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))


def sample_sender(model, pos, goal, p, greedy=False, sender_gen=None, noise_gen=None,
                  scramble_checksum=False, scramble_gen=None):
    logits = model.sender(sender_state(pos, goal))
    first, second = Categorical(logits=logits[:, :4]), Categorical(logits=logits[:, 4:])
    if greedy:
        a, b = logits[:, :4].argmax(-1), logits[:, 4:].argmax(-1)
    elif sender_gen is None:
        a, b = first.sample(), second.sample()
    else:
        a = torch.multinomial(first.probs, 1, generator=sender_gen).squeeze(-1)
        b = torch.multinomial(second.probs, 1, generator=sender_gen).squeeze(-1)
    logp = first.log_prob(a) + second.log_prob(b)
    entropy = first.entropy() + second.entropy()
    received_a = corrupt(a, 4, p, noise_gen)
    received_b = corrupt(b, 5, p, noise_gen)
    if scramble_checksum:
        received_b = torch.randint(5, received_b.shape, device=received_b.device, generator=scramble_gen)
    return received_a, received_b, logp, entropy


def goal_decoding_auxiliary(model, n, p, device):
    goal = torch.randint(4, (n,), device=device)
    pos = torch.randint(1, 7, (n, 2), device=device)
    sender_logits = model.sender(sender_state(pos, goal))
    payload = F.gumbel_softmax(sender_logits[:, :4], tau=1.0, hard=True)
    check = F.gumbel_softmax(sender_logits[:, 4:], tau=1.0, hard=True)
    payload = guided_symbol(payload, 4, p)
    check = guided_symbol(check, 5, p)
    remaining = torch.ones((n, 1), device=device)
    observation = torch.cat((vector_state(pos), payload, check, remaining), dim=1)
    logits = model.receiver(observation)[:, :4]
    return F.cross_entropy(logits, goal)


def train_batch(model, optimizer, n, p, device, gamma=0.99, entropy_weight=0.01, aux_weight=0.3):
    goal_coords = torch.tensor(GOALS_LIST, dtype=torch.long, device=device)
    goal = torch.randint(4, (n,), device=device)
    pos = torch.randint(1, 7, (n, 2), device=device)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    payload, check, sender_logp, sender_ent = sample_sender(model, pos, goal, p)
    pending_sender = alive
    records = []
    for t in range(HORIZON):
        value = model.critic(critic_state(pos, goal, t)).squeeze(-1)
        dist = Categorical(logits=model.receiver(receiver_state(pos, payload, check, t)))
        action = dist.sample()
        ask = (action == 4) & alive if model.allow_ask else torch.zeros_like(alive)
        destination = goal_coords[action.clamp(max=3)]
        new_pos = next_pos(pos, destination)
        pos_after = torch.where((alive & ~ask).unsqueeze(-1), new_pos, pos)
        distance = (goal_coords[goal] - pos_after).abs().sum(-1)
        achieved = alive & (distance == 0)
        reward = (-distance.float() / 14.0 + achieved.float()) * alive.float()
        records.append((alive, reward, value, dist.log_prob(action), dist.entropy(),
                        pending_sender, sender_logp, sender_ent))
        alive_after = alive & ~achieved
        pos = pos_after
        if model.allow_ask and t < HORIZON - 1:
            new_a, new_b, new_logp, new_ent = sample_sender(model, pos, goal, p)
            transmit_mask = ask & alive_after
            payload = torch.where(transmit_mask, new_a, payload)
            check = torch.where(transmit_mask, new_b, check)
            sender_logp, sender_ent = new_logp, new_ent
            pending_sender = transmit_mask
        else:
            pending_sender = torch.zeros_like(alive)
        alive = alive_after

    returns = torch.zeros(n, device=device)
    receiver_loss = torch.zeros((), device=device)
    sender_loss = torch.zeros((), device=device)
    value_loss = torch.zeros((), device=device)
    receiver_ent = torch.zeros((), device=device)
    sender_ent_total = torch.zeros((), device=device)
    receiver_count = torch.zeros((), device=device)
    sender_count = torch.zeros((), device=device)
    for alive, reward, value, rlog, rent, send_mask, slog, sent in reversed(records):
        m = alive.float()
        returns = reward + gamma * returns * m
        advantage = returns - value
        receiver_loss = receiver_loss - (m * rlog * advantage.detach()).sum()
        sm = send_mask.float()
        sender_loss = sender_loss - (sm * slog * advantage.detach()).sum()
        value_loss = value_loss + (m * advantage.square()).sum()
        receiver_ent = receiver_ent + (m * rent).sum()
        sender_ent_total = sender_ent_total + (sm * sent).sum()
        receiver_count = receiver_count + m.sum()
        sender_count = sender_count + sm.sum()

    loss = (receiver_loss / receiver_count.clamp_min(1) + sender_loss / sender_count.clamp_min(1)
            + 0.5 * value_loss / receiver_count.clamp_min(1)
            - entropy_weight * (receiver_ent / receiver_count.clamp_min(1)
                                + sender_ent_total / sender_count.clamp_min(1)))
    if aux_weight:
        loss = loss + aux_weight * goal_decoding_auxiliary(model, n, p, device)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


def main():
    parser = argparse.ArgumentParser(description="CReP §10.5 guided joint sender-receiver training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p", type=float, default=0.20)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--batches", type=int, default=313)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-ask", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JointModel(hidden=64, allow_ask=not args.no_ask).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    for _ in range(args.warmup):
        loss = goal_decoding_auxiliary(model, 256, args.p, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for b in range(1, args.batches + 1):
        loss = train_batch(model, optimizer, args.batch_size, args.p, device)
        if b % 50 == 0 or b == args.batches:
            print(f"batch {b}/{args.batches} loss={loss:.4f}")


if __name__ == "__main__":
    main()
