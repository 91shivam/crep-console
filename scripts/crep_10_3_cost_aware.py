"""§10.3 Finite-horizon cost-aware policy (backward induction) and extra-cost sweep (Table 4)."""
import argparse

from crep_10_1_grid import GOALS, M, MAX_STEPS, bucket, move, transmit
import random


def theory_policy(p, extra, cm=0.09515, cq=0.07143, loss=0.0):
    q = 1 / 6
    recall = q * p + (1 - q) * (1 - p / (M - 1))
    pi1 = p * recall + (1 - p) * p
    pi0 = 1 - pi1
    b1 = p * recall / pi1 if pi1 > 0 else 0.0
    b0 = p * (1 - recall) / pi0 if pi0 > 0 else 0.0
    pi = (pi0, pi1)
    belief = (b0, b1)
    value = [[0.0] * (MAX_STEPS + 1) for _ in range(2)]
    ask = [[False] * (MAX_STEPS + 1) for _ in range(2)]
    for m in range(1, MAX_STEPS + 1):
        fresh = pi[0] * value[0][m - 1] + pi[1] * value[1][m - 1]
        for flag in (0, 1):
            refresh = cq + extra + (1.0 - loss) * fresh + loss * value[flag][m - 1]
            act = cm * belief[flag] + value[flag][m - 1]
            ask[flag][m] = refresh < act
            value[flag][m] = min(refresh, act)
    return ask


def run_cost_episode(p, policy, seed, extra_ask_cost=0.0, ask_table=None):
    sc_rng = random.Random(seed)
    ch_rng = random.Random(seed + 1_000_000_007)
    goal = sc_rng.randrange(4)
    pos = (sc_rng.randrange(1, 7), sc_rng.randrange(1, 7))
    payload, _, flag, _ = transmit(goal, pos, p, ch_rng)
    ret = 0.0
    asks = 0
    for step in range(MAX_STEPS):
        remaining = MAX_STEPS - step
        if policy == "no_repair":
            ask = False
        elif policy == "mismatch_rule":
            ask = bool(flag)
        elif policy == "cost_aware":
            ask = bool(ask_table[flag][remaining])
        else:
            raise ValueError(policy)
        if ask:
            asks += 1
            payload, _, flag, _ = transmit(goal, pos, p, ch_rng)
        else:
            tx, ty = GOALS[payload]
            pos = move(pos, bucket(tx - pos[0], ty - pos[1]))
        d = abs(GOALS[goal][0] - pos[0]) + abs(GOALS[goal][1] - pos[1])
        ret += -d / 14.0 - (extra_ask_cost if ask else 0.0)
        if d == 0:
            ret += 1.0
            break
    return ret, asks


def main():
    parser = argparse.ArgumentParser(description="CReP §10.3 cost-aware sweep (Table 4)")
    parser.add_argument("--p", type=float, default=0.20)
    parser.add_argument("--episodes", type=int, default=400)
    args = parser.parse_args()

    ask0 = theory_policy(args.p, 0.0)
    print(f"Backward induction @ p={args.p:.2f}, extra=0:")
    print(f"  F=0 ASK steps: {[m for m in range(1, MAX_STEPS + 1) if ask0[0][m]]}")
    print(f"  F=1 ASK steps: {[m for m in range(1, MAX_STEPS + 1) if ask0[1][m]]}\n")
    print(f"{'extra':>6} {'NR_ret':>9} {'MR_ret':>9} {'CA_ret':>9} {'CA_asks':>8}")
    for extra in (0.0, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 8.0):
        tbl = theory_policy(args.p, extra)
        nr = sum(run_cost_episode(args.p, "no_repair", 1 + i, extra)[0] for i in range(args.episodes)) / args.episodes
        mr = sum(run_cost_episode(args.p, "mismatch_rule", 1 + i, extra)[0] for i in range(args.episodes)) / args.episodes
        ca_res = [run_cost_episode(args.p, "cost_aware", 1 + i, extra, tbl) for i in range(args.episodes)]
        ca = sum(r[0] for r in ca_res) / args.episodes
        ca_asks = sum(r[1] for r in ca_res) / args.episodes
        print(f"{extra:6.2f} {nr:9.3f} {mr:9.3f} {ca:9.3f} {ca_asks:8.2f}")


if __name__ == "__main__":
    main()
