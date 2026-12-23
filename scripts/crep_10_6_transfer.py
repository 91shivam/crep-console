"""§10.6 Transfer across grid size and goal configurations (Table 8)."""
import argparse
import itertools
import random


def check(pos, goal):
    dx, dy = goal[0] - pos[0], goal[1] - pos[1]
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) > abs(dy):
        return 1 if dx > 0 else 2
    return 3 if dy > 0 else 4


def move(pos, target):
    x, y = pos
    a = check(pos, target)
    if a == 1:
        return (x + 1, y)
    if a == 2:
        return (x - 1, y)
    if a == 3:
        return (x, y + 1)
    if a == 4:
        return (x, y - 1)
    return (x, y)


def starts(n, goals):
    goal_set = set(goals)
    return [(x, y) for x in range(1, n - 1) for y in range(1, n - 1) if (x, y) not in goal_set]


def corrupt(value, count, p, rng):
    u = rng.random()
    alt = rng.randrange(count - 1)
    if u >= p:
        return value
    return alt if alt < value else alt + 1


def transmit(goal, pos, goals, p, rng):
    actual = check(pos, goals[goal])
    payload = corrupt(goal, len(goals), p, rng)
    received_check = corrupt(actual, 5, p, rng)
    expected = check(pos, goals[payload])
    return payload, int(expected != received_check), int(payload != goal)


def collision_counts(n, goals):
    hit = total = 0
    for pos, g, other in itertools.product(starts(n, goals), range(len(goals)), range(len(goals))):
        if g == other:
            continue
        total += 1
        hit += int(check(pos, goals[g]) == check(pos, goals[other]))
    return hit, total


def episode(n, goals, horizon, p, r, policy, seed, random_probability=0.0):
    scenario = random.Random(seed)
    channel = random.Random(seed + 1_000_000_007)
    decision = random.Random(seed + 2_000_000_011)
    returns = random.Random(seed + 3_000_000_019)
    positions = starts(n, goals)
    goal = scenario.randrange(len(goals))
    pos = positions[scenario.randrange(len(positions))]
    payload, flag, _ = transmit(goal, pos, goals, p, channel)
    asks = lost = flag_attempts = 0
    total = 0.0
    success = 0
    for step in range(horizon):
        if policy == "mismatch":
            ask = bool(flag)
        elif policy == "cap3":
            ask = bool(flag) and flag_attempts < 3
        elif policy == "random":
            ask = decision.random() < random_probability
        elif policy in ("no_repair", "oracle"):
            ask = False
        else:
            raise ValueError(policy)
        if ask:
            asks += 1
            if flag:
                flag_attempts += 1
            if returns.random() < r:
                lost += 1
            else:
                payload, flag, _ = transmit(goal, pos, goals, p, channel)
                if not flag:
                    flag_attempts = 0
        else:
            target = goals[goal] if policy == "oracle" else goals[payload]
            pos = move(pos, target)
        d = abs(goals[goal][0] - pos[0]) + abs(goals[goal][1] - pos[1])
        total -= d / (2 * (n - 1))
        if d == 0:
            total += 1.0
            success = 1
            break
    return {"success": success, "return": total, "asks": asks, "lost": lost, "steps": step + 1}


def main():
    parser = argparse.ArgumentParser(description="CReP §10.6 grid transfer (Table 8)")
    parser.add_argument("--p", type=float, default=0.20)
    parser.add_argument("--episodes", type=int, default=400)
    args = parser.parse_args()

    configs = [
        ("8x8_4g", 8, [(0, 0), (0, 7), (7, 0), (7, 7)], 30),
        ("12x12_4g", 12, [(0, 0), (0, 11), (11, 0), (11, 11)], 46),
        ("12x12_5g", 12, [(0, 0), (0, 11), (11, 0), (11, 11), (6, 6)], 46),
    ]
    for name, n, goals, h in configs:
        hit, total = collision_counts(n, goals)
        q = hit / total
        rec = q * args.p + (1 - q) * (1 - args.p / 4)
        print(f"\n=== {name} (collisions={hit}/{total}, q={q:.5f}, R_pred={rec:.4f}) ===")
        for r in (0.0, 0.5, 1.0):
            nr = sum(episode(n, goals, h, args.p, r, "no_repair", 1 + i)["success"] for i in range(args.episodes)) / args.episodes
            mr = sum(episode(n, goals, h, args.p, r, "mismatch", 1 + i)["success"] for i in range(args.episodes)) / args.episodes
            c3 = sum(episode(n, goals, h, args.p, r, "cap3", 1 + i)["success"] for i in range(args.episodes)) / args.episodes
            print(f"  r={r:.1f}  no_repair={nr:.3f}  mismatch={mr:.3f}  cap3={c3:.3f}")


if __name__ == "__main__":
    main()
