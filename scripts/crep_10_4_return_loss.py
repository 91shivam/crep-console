"""§10.4 Return-channel loss and capped repair (Table 5)."""
import argparse
import random

from crep_10_1_grid import GOALS, MAX_STEPS, bucket, move, transmit


def run_episode(p, policy, episode_seed, ask_probability=0.0, return_loss=0.0):
    scenario_rng = random.Random(episode_seed)
    channel_rng = random.Random(episode_seed + 1_000_000_007)
    policy_rng = random.Random(episode_seed + 2_000_000_011)
    return_rng = random.Random(episode_seed + 3_000_000_019)
    goal = scenario_rng.randrange(4)
    pos = (scenario_rng.randrange(1, 7), scenario_rng.randrange(1, 7))
    payload, checksum, flag, wrong = transmit(goal, pos, p, channel_rng)
    transmissions = 1

    tp = int(wrong and flag)
    wrong_deliveries = wrong
    fp = int(not wrong and flag)
    correct_deliveries = int(not wrong)
    asks = steps = mismatch_steps = match_steps = asks_on_flag = asks_on_match = 0
    delivered_requests = lost_requests = 0
    flag_attempts = 0
    episode_return = 0.0
    success = False

    while steps < MAX_STEPS:
        if policy in ("no_repair", "privileged_oracle"):
            ask = False
        elif policy == "mismatch_rule":
            ask = bool(flag)
        elif policy == "mismatch_cap3":
            ask = bool(flag) and flag_attempts < 3
        elif policy == "random_repair":
            ask = policy_rng.random() < ask_probability
        elif policy == "ask_once":
            ask = steps == 0
        else:
            raise ValueError(policy)

        if flag:
            mismatch_steps += 1
            asks_on_flag += int(ask)
        else:
            match_steps += 1
            asks_on_match += int(ask)

        if ask:
            asks += 1
            if flag:
                flag_attempts += 1
            if return_rng.random() < return_loss:
                lost_requests += 1
            else:
                delivered_requests += 1
                payload, checksum, flag, wrong = transmit(goal, pos, p, channel_rng)
                transmissions += 1
                tp += int(wrong and flag)
                wrong_deliveries += wrong
                fp += int(not wrong and flag)
                correct_deliveries += int(not wrong)
                if not flag:
                    flag_attempts = 0
        else:
            target = GOALS[goal] if policy == "privileged_oracle" else GOALS[payload]
            action = bucket(target[0] - pos[0], target[1] - pos[1])
            pos = move(pos, action)

        distance = abs(GOALS[goal][0] - pos[0]) + abs(GOALS[goal][1] - pos[1])
        reward = -distance / 14.0
        steps += 1
        if distance == 0:
            reward += 1.0
            success = True
        episode_return += reward
        if success:
            break

    return dict(
        success=int(success), episode_return=episode_return, steps=steps,
        asks=asks, delivered=delivered_requests, lost=lost_requests,
        transmissions=transmissions, mismatch_steps=mismatch_steps,
        match_steps=match_steps, asks_on_flag=asks_on_flag, asks_on_match=asks_on_match,
        tp=tp, wrong_deliveries=wrong_deliveries, fp=fp,
        correct_deliveries=correct_deliveries,
    )


def main():
    parser = argparse.ArgumentParser(description="CReP §10.4 return-channel loss sweep (Table 5)")
    parser.add_argument("--episodes", type=int, default=400)
    args = parser.parse_args()

    for p in (0.20, 0.45):
        print(f"\n=== p = {p:.2f} ===")
        print(f"{'loss':>5} {'no_rep':>8} {'mismatch':>9} {'cap3':>8} {'mr_asks':>8}")
        for r in (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0):
            nr = sum(run_episode(p, "no_repair", 1 + i, return_loss=r)["success"] for i in range(args.episodes)) / args.episodes
            mr_res = [run_episode(p, "mismatch_rule", 1 + i, return_loss=r) for i in range(args.episodes)]
            mr = sum(x["success"] for x in mr_res) / args.episodes
            ak = sum(x["asks"] for x in mr_res) / args.episodes
            c3 = sum(run_episode(p, "mismatch_cap3", 1 + i, return_loss=r)["success"] for i in range(args.episodes)) / args.episodes
            print(f"{r:5.2f} {nr:8.3f} {mr:9.3f} {c3:8.3f} {ak:8.2f}")


if __name__ == "__main__":
    main()
