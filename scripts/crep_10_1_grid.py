"""§10.1 Grid channel, repair policies, calibration, and forward-noise sweep (Table 2)."""
import argparse
import random

GOALS = [(0, 0), (0, 7), (7, 0), (7, 7)]
M = 5
MAX_STEPS = 30


def bucket(dx, dy):
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) > abs(dy):
        return 1 if dx > 0 else 2
    return 3 if dy > 0 else 4


def move(pos, action):
    x, y = pos
    if action == 0:
        return (x, y)
    if action == 1:
        return (x + 1, y)
    if action == 2:
        return (x - 1, y)
    if action == 3:
        return (x, y + 1)
    return (x, y - 1)


def corrupt(value, count, p, rng):
    u = rng.random()
    alt = rng.randrange(count - 1)
    if u >= p:
        return value
    return alt if alt < value else alt + 1


def transmit(goal, pos, p, channel_rng):
    actual_checksum = bucket(GOALS[goal][0] - pos[0], GOALS[goal][1] - pos[1])
    payload = corrupt(goal, 4, p, channel_rng)
    checksum = corrupt(actual_checksum, M, p, channel_rng)
    expected = bucket(GOALS[payload][0] - pos[0], GOALS[payload][1] - pos[1])
    flag = int(expected != checksum)
    return payload, checksum, flag, int(payload != goal)


def average(xs):
    return sum(xs) / len(xs) if xs else 0.0


def run_episode(p, policy, episode_seed, ask_probability=0.0, extra_ask_cost=0.0):
    scenario_rng = random.Random(episode_seed)
    channel_rng = random.Random(episode_seed + 1_000_000_007)
    policy_rng = random.Random(episode_seed + 2_000_000_011)
    goal = scenario_rng.randrange(4)
    pos = (scenario_rng.randrange(1, 7), scenario_rng.randrange(1, 7))
    payload, checksum, flag, wrong = transmit(goal, pos, p, channel_rng)
    transmissions = 1

    tp = int(wrong and flag)
    wrong_deliveries = wrong
    fp = int(not wrong and flag)
    correct_deliveries = int(not wrong)
    asks = steps = mismatch_steps = match_steps = asks_on_flag = asks_on_match = 0
    episode_return = 0.0
    success = False

    while steps < MAX_STEPS:
        if policy == "no_repair":
            ask = False
        elif policy == "mismatch_rule":
            ask = bool(flag)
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
            payload, checksum, flag, wrong = transmit(goal, pos, p, channel_rng)
            transmissions += 1
            tp += int(wrong and flag)
            wrong_deliveries += wrong
            fp += int(not wrong and flag)
            correct_deliveries += int(not wrong)
        else:
            target = GOALS[payload]
            action = bucket(target[0] - pos[0], target[1] - pos[1])
            pos = move(pos, action)

        distance = abs(GOALS[goal][0] - pos[0]) + abs(GOALS[goal][1] - pos[1])
        reward = -distance / 14.0 - (extra_ask_cost if ask else 0.0)
        steps += 1
        if distance == 0:
            reward += 1.0
            success = True
        episode_return += reward
        if success:
            break

    return dict(
        success=int(success), episode_return=episode_return, steps=steps,
        asks=asks, transmissions=transmissions, mismatch_steps=mismatch_steps,
        match_steps=match_steps, asks_on_flag=asks_on_flag, asks_on_match=asks_on_match,
        tp=tp, wrong_deliveries=wrong_deliveries, fp=fp,
        correct_deliveries=correct_deliveries,
    )


def channel_check(p, n, seed):
    scenario = random.Random(seed)
    channel = random.Random(seed + 7_000_001)
    tp = wrongs = fp = correct = 0
    for _ in range(n):
        pos = (scenario.randrange(1, 7), scenario.randrange(1, 7))
        goal = scenario.randrange(4)
        _, _, flag, wrong = transmit(goal, pos, p, channel)
        wrongs += wrong
        correct += 1 - wrong
        tp += int(wrong and flag)
        fp += int(not wrong and flag)
    q = 1 / 6
    predicted_recall = q * p + (1 - q) * (1 - p / (M - 1))
    return {
        "noise": p, "trials": n, "wrong_payloads": wrongs, "correct_payloads": correct,
        "predicted_recall": predicted_recall if p > 0 else "",
        "observed_recall": tp / wrongs if wrongs else "",
        "predicted_false_alarm": p if p < 1 else "",
        "observed_false_alarm": fp / correct if correct else "",
    }


def calibrate(p, seed, episodes, candidates):
    base = 60_000_000 + seed * 100_000
    seeds = [base + i for i in range(episodes)]
    target = average([run_episode(p, "mismatch_rule", s)["asks"] for s in seeds])
    scored = []
    for probability in candidates:
        actual = average([run_episode(p, "random_repair", s, probability)["asks"] for s in seeds])
        scored.append((abs(actual - target), probability, actual))
    _, probability, mean_asks = min(scored)
    return probability, target, mean_asks


def main():
    parser = argparse.ArgumentParser(description="CReP §10.1 forward-noise sweep")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--channel-trials", type=int, default=10000)
    args = parser.parse_args()

    candidates = [i * 0.025 for i in range(41)]
    print(f"{'p':>5} {'no_rep':>8} {'mismatch':>9} {'random':>8} {'ask_once':>9} {'asks':>6} {'R_pred':>7} {'R_obs':>7}")
    for p in (0.05, 0.10, 0.20, 0.30, 0.45):
        nr = mr = rr = ao = ak = 0.0
        for b in range(args.batches):
            base = 1000 + b * 100_000
            q_prob, _, _ = calibrate(p, b, min(100, args.episodes), candidates)
            seeds = [base + i for i in range(args.episodes)]
            nr += average([run_episode(p, "no_repair", s)["success"] for s in seeds])
            m_res = [run_episode(p, "mismatch_rule", s) for s in seeds]
            mr += average([r["success"] for r in m_res])
            ak += average([r["asks"] for r in m_res])
            rr += average([run_episode(p, "random_repair", s, q_prob)["success"] for s in seeds])
            ao += average([run_episode(p, "ask_once", s)["success"] for s in seeds])
        k = args.batches
        ch = channel_check(p, args.channel_trials, 9_000_000 + int(p * 1000))
        print(f"{p:5.2f} {nr/k:8.3f} {mr/k:9.3f} {rr/k:8.3f} {ao/k:9.3f} {ak/k:6.3f} "
              f"{ch['predicted_recall']:7.4f} {ch['observed_recall']:7.4f}")


if __name__ == "__main__":
    main()
