"""§10.2 Checksum designs (parity, directional, no_checksum) and exact collision measurement."""
import argparse
import itertools
import random

GOALS = [(0, 0), (0, 7), (7, 0), (7, 7)]
HORIZON = 30


def bucket(dx, dy):
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) > abs(dy):
        return 1 if dx > 0 else 2
    return 3 if dy > 0 else 4


def move(pos, goal_idx):
    tx, ty = GOALS[goal_idx]
    x, y = pos
    action = bucket(tx - x, ty - y)
    if action == 1:
        return (x + 1, y)
    if action == 2:
        return (x - 1, y)
    if action == 3:
        return (x, y + 1)
    if action == 4:
        return (x, y - 1)
    return (x, y)


def replace_symbol(value, count, p, rng):
    u = rng.random()
    alt = rng.randrange(count - 1)
    if u >= p:
        return value
    return alt if alt < value else alt + 1


def checksum(goal, pos, scheme):
    if scheme == "parity":
        return goal % 2
    if scheme == "directional":
        return bucket(GOALS[goal][0] - pos[0], GOALS[goal][1] - pos[1])
    raise ValueError(scheme)


def transmit(goal, pos, p, scheme, rng):
    received_payload = replace_symbol(goal, 4, p, rng)
    if scheme == "no_checksum":
        rng.random()
        rng.random()
        return received_payload, None, int(received_payload != goal)
    classes = 2 if scheme == "parity" else 5
    sent_check = checksum(goal, pos, scheme)
    received_check = replace_symbol(sent_check, classes, p, rng)
    flag = int(checksum(received_payload, pos, scheme) != received_check)
    return received_payload, flag, int(received_payload != goal)


def episode(p, scheme, policy, episode_seed, random_probability=0.0):
    if scheme == "no_checksum" and policy == "mismatch_rule":
        raise ValueError("Mismatch rule is undefined when no checksum is sent.")
    initial_rng = random.Random(episode_seed)
    channel_rng = random.Random(episode_seed + 1_000_000_007)
    policy_rng = random.Random(episode_seed + 2_000_000_011)
    goal = initial_rng.randrange(4)
    pos = (initial_rng.randrange(1, 7), initial_rng.randrange(1, 7))
    payload, flag, wrong = transmit(goal, pos, p, scheme, channel_rng)
    total_return = 0.0
    asks = 0
    success = False
    for step in range(HORIZON):
        if policy == "no_repair":
            ask = False
        elif policy == "mismatch_rule":
            ask = bool(flag)
        elif policy == "random_repair":
            ask = policy_rng.random() < random_probability
        elif policy == "ask_once":
            ask = step == 0
        else:
            raise ValueError(policy)
        if ask:
            asks += 1
            payload, flag, wrong = transmit(goal, pos, p, scheme, channel_rng)
        else:
            pos = move(pos, payload)
        dist = abs(GOALS[goal][0] - pos[0]) + abs(GOALS[goal][1] - pos[1])
        total_return += -dist / 14.0
        if dist == 0:
            total_return += 1.0
            success = True
            break
    return {"success": int(success), "return": total_return, "asks": asks, "steps": step + 1}


def collisions(scheme):
    same = total = 0
    for x, y, goal, other in itertools.product(range(1, 7), range(1, 7), range(4), range(4)):
        if goal == other:
            continue
        total += 1
        same += int(checksum(goal, (x, y), scheme) == checksum(other, (x, y), scheme))
    return same, total


def channel_test(p, scheme, trials):
    scenario_rng = random.Random(9_000_000)
    channel_rng = random.Random(9_000_000 + 7_000_001)
    wrong_count = correct_count = tp = fp = 0
    for _ in range(trials):
        pos = (scenario_rng.randrange(1, 7), scenario_rng.randrange(1, 7))
        goal = scenario_rng.randrange(4)
        _, flag, wrong = transmit(goal, pos, p, scheme, channel_rng)
        wrong_count += wrong
        correct_count += 1 - wrong
        tp += int(wrong and flag)
        fp += int(not wrong and flag)
    count, total = collisions(scheme)
    q = count / total
    m = 2 if scheme == "parity" else 5
    recall = q * p + (1 - q) * (1 - p / (m - 1))
    return {
        "noise": p, "scheme": scheme, "q": q, "M": m,
        "expected_recall": recall if p > 0 else None,
        "observed_recall": tp / wrong_count if wrong_count else None,
        "expected_false_alarm": p if p < 1 else None,
        "observed_false_alarm": fp / correct_count if correct_count else None,
        "wrong_count": wrong_count, "correct_count": correct_count,
    }


def main():
    parser = argparse.ArgumentParser(description="CReP §10.2 checksum comparison (Table 3)")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--trials", type=int, default=20000)
    args = parser.parse_args()

    for sc in ("parity", "directional"):
        same, total = collisions(sc)
        ct = channel_test(0.20, sc, args.trials)
        print(f"{sc:11s} collisions={same}/{total} q={ct['q']:.4f} "
              f"R_pred={ct['expected_recall']:.4f} R_obs={ct['observed_recall']:.4f}")
    print(f"\n{'p':>5} {'par_succ':>9} {'dir_succ':>9} {'par_asks':>9} {'dir_asks':>9} {'gap':>8}")
    for p in (0.05, 0.10, 0.20, 0.30, 0.45):
        par = [episode(p, "parity", "mismatch_rule", 1 + i) for i in range(args.episodes)]
        dr = [episode(p, "directional", "mismatch_rule", 1 + i) for i in range(args.episodes)]
        ps = sum(r["success"] for r in par) / args.episodes
        ds = sum(r["success"] for r in dr) / args.episodes
        pa = sum(r["asks"] for r in par) / args.episodes
        da = sum(r["asks"] for r in dr) / args.episodes
        print(f"{p:5.2f} {ps:9.3f} {ds:9.3f} {pa:9.3f} {da:9.3f} {ds-ps:+8.3f}")


if __name__ == "__main__":
    main()
