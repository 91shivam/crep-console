"""§10.7 MPE2 simple_speaker_listener_v4 custom CReP overlay (Table 9).

Requires MPE2 / NumPy: `pip install mpe2 numpy`.
"""
import argparse
import math
import random
import numpy as np


def landmarks(listener_obs):
    # MPE2 listener_obs (11,): [vel_x, vel_y, lm0_dx, lm0_dy, lm1_dx, lm1_dy, lm2_dx, lm2_dy, comm0, comm1, comm2]
    return np.asarray(listener_obs[2:8], dtype=float).reshape(3, 2)


def goal_from_speaker(obs):
    return int(np.argmax(obs["speaker_0"]))


def dir_bucket(dx, dy):
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0
    if abs(dx) > abs(dy):
        return 1 if dx > 0 else 2
    return 3 if dy > 0 else 4


def corrupt(value, count, p, rng):
    u = rng.random()
    alt = rng.randrange(count - 1)
    if u >= p:
        return value
    return alt if alt < value else alt + 1


def transmit(goal, listener_obs, p, rng):
    lms = landmarks(listener_obs)
    actual = dir_bucket(lms[goal, 0], lms[goal, 1])
    payload = corrupt(goal, 3, p, rng)
    received_check = corrupt(actual, 5, p, rng)
    expected = dir_bucket(lms[payload, 0], lms[payload, 1])
    return payload, int(expected != received_check), int(payload != goal)


def controller(listener_obs, target):
    velocity = np.asarray(listener_obs[:2], dtype=float)
    error = landmarks(listener_obs)[target]
    desired = error - 0.2 * velocity
    if np.max(np.abs(desired)) < 0.05:
        return 0
    if abs(desired[0]) > abs(desired[1]):
        return 2 if desired[0] > 0 else 1
    return 4 if desired[1] > 0 else 3


def episode(env, p, r, policy, seed, threshold=0.2, random_prob=0.0):
    obs, _ = env.reset(seed=seed)
    if set(obs) != {"speaker_0", "listener_0"} or obs["listener_0"].shape != (11,):
        raise RuntimeError("Unexpected MPE2 speaker/listener observations; inspect environment version.")
    goal = goal_from_speaker(obs)
    listener = obs["listener_0"]
    channel = random.Random(seed + 1_000_000_007)
    ret_rng = random.Random(seed + 2_000_000_011)
    ask_rng = random.Random(seed + 3_000_000_019)
    payload, flag, _ = transmit(goal, listener, p, channel)
    attempts = asks = lost = 0
    total_reward = 0.0
    hit = False
    final_distance = float("nan")
    cycles = 0
    while env.agents:
        if policy == "mismatch":
            ask = bool(flag)
        elif policy == "cap3":
            ask = bool(flag) and attempts < 3
        elif policy == "random":
            ask = ask_rng.random() < random_prob
        elif policy in ("oracle", "no_repair"):
            ask = False
        else:
            raise ValueError(policy)
        action = 0 if ask else controller(listener, goal if policy == "oracle" else payload)
        if ask:
            asks += 1
            if flag:
                attempts += 1
            lost_request = ret_rng.random() < r
            lost += int(lost_request)
        else:
            lost_request = False
        obs, reward, termination, truncation, _ = env.step({"speaker_0": 0, "listener_0": action})
        if "listener_0" not in reward:
            raise RuntimeError("Native listener reward missing from environment step.")
        native_reward = float(reward["listener_0"])
        if native_reward > 1e-7:
            raise RuntimeError("Unexpected positive native reward; inspect MPE2 version.")
        total_reward += native_reward
        final_distance = math.sqrt(max(0.0, -native_reward))
        hit = hit or final_distance <= threshold
        cycles += 1
        if env.agents:
            listener = obs["listener_0"]
            if ask and not lost_request:
                payload, flag, _ = transmit(goal, listener, p, channel)
                if not flag:
                    attempts = 0
    return {
        "final_success": int(final_distance <= threshold),
        "ever_success": int(hit),
        "return": total_reward,
        "final_distance": final_distance,
        "asks": asks, "lost": lost, "cycles": cycles,
    }


def main():
    parser = argparse.ArgumentParser(description="CReP §10.7 MPE2 custom overlay (Table 9)")
    parser.add_argument("--p", type=float, default=0.20)
    parser.add_argument("--episodes", type=int, default=150)
    args = parser.parse_args()

    try:
        from mpe2 import simple_speaker_listener_v4
    except ImportError as exc:
        raise SystemExit("mpe2 is required to run crep_10_7_mpe2_overlay.py (pip install mpe2).") from exc

    env = simple_speaker_listener_v4.parallel_env(max_cycles=25, continuous_actions=False)
    for r in (0.0, 0.5, 1.0):
        for pol in ("no_repair", "mismatch", "cap3"):
            res = [episode(env, args.p, r, pol, 1 + i) for i in range(args.episodes)]
            succ = sum(x["final_success"] for x in res) / args.episodes
            ret = sum(x["return"] for x in res) / args.episodes
            asks = sum(x["asks"] for x in res) / args.episodes
            print(f"r={r:.1f} {pol:10s} succ={succ:.3f} ret={ret:.3f} asks={asks:.3f}")


if __name__ == "__main__":
    main()
