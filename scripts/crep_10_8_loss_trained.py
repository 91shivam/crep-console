"""§10.8 Guided joint sender-receiver training under return-channel loss (Table 7).

Requires PyTorch: `pip install torch`.
"""
import argparse

from crep_10_5_guided_joint import (
    GOALS_LIST, HORIZON, JointModel, critic_state, goal_decoding_auxiliary,
    next_pos, receiver_state, sample_sender,
)

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
except ImportError as exc:
    raise SystemExit("PyTorch is required to run crep_10_8_loss_trained.py (pip install torch).") from exc


def train_batch(model, optimizer, n, p, device, gamma=0.99, entropy_weight=0.01, aux_weight=0.3, train_loss=0.0):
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
            delivered = torch.rand(n, device=device) >= train_loss
            transmit_mask = ask & alive_after & delivered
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
    parser = argparse.ArgumentParser(description="CReP §10.8 loss-trained guided joint sender-receiver")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p", type=float, default=0.20)
    parser.add_argument("--train-loss", type=float, default=0.50)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--batches", type=int, default=313)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JointModel(hidden=64, allow_ask=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    for _ in range(args.warmup):
        loss = goal_decoding_auxiliary(model, 256, args.p, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for b in range(1, args.batches + 1):
        loss = train_batch(model, optimizer, args.batch_size, args.p, device, train_loss=args.train_loss)
        if b % 50 == 0 or b == args.batches:
            print(f"train_loss={args.train_loss:.2f} batch {b}/{args.batches} loss={loss:.4f}")


if __name__ == "__main__":
    main()
