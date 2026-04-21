from __future__ import annotations

import collections
import math
import random
import threading
import time

from flask import Flask, jsonify, render_template

app = Flask(__name__)

STRATEGY_PROBS = {
    "A": 0.2,
    "B": 0.5,
    "C": 0.8,
}

NUM_ROUNDS = 200
EPSILON = 0.1
DECAY = 0.01
BURN_IN = 5
SEED = 42

bandit_state = {
    "running": False,
    "round_num": 0,
    "policy": None,
    "arm_ids": list(STRATEGY_PROBS.keys()),
    "selected_arm": None,
    "reward": 0.0,
    "history": [],
    "converged": False,
    "error": None,
}

state_lock = threading.Lock()


class Mean:
    def __init__(self):
        self._count = 0
        self._sum = 0.0
    
    def update(self, x):
        self._count += 1
        self._sum += x
    
    def get(self):
        if self._count == 0:
            return 0.0
        return self._sum / self._count
    
    def clone(self):
        return Mean()


class EpsilonGreedy:
    def __init__(self, epsilon=0.1, decay=0.0, reward_obj=None, burn_in=0, seed=None):
        self.epsilon = epsilon
        self.decay = decay
        self._reward_obj = reward_obj or Mean
        self.burn_in = burn_in
        self._seed = seed
        self._rng = random.Random(seed)
        
        self._rewards = collections.defaultdict(self._reward_obj)
        self._counts = collections.Counter()
        self._n = 0
    
    @property
    def current_epsilon(self):
        if self.decay:
            return self.epsilon * math.exp(-self._n * self.decay)
        return self.epsilon
    
    def pull(self, arm_ids):
        for arm_id in arm_ids:
            if self._counts[arm_id] < self.burn_in:
                return arm_id
        
        if self._rng.random() < self.current_epsilon:
            return self._rng.choice(arm_ids)
        else:
            best_mean = -float('inf')
            best_arms = []
            
            for arm in arm_ids:
                mean = self._rewards[arm].get()
                if mean > best_mean:
                    best_mean = mean
                    best_arms = [arm]
                elif mean == best_mean:
                    best_arms.append(arm)
            
            return self._rng.choice(best_arms)
    
    def update(self, arm, reward):
        self._rewards[arm].update(reward)
        self._counts[arm] += 1
        self._n += 1


def simulate_reward(strategy_id: str) -> float:
    prob = STRATEGY_PROBS[strategy_id]
    return 1.0 if random.random() < prob else 0.0


def get_policy_state(policy: EpsilonGreedy, arm_ids: list[str]) -> dict:
    state = {
        "round_num": bandit_state["round_num"],
        "total_rounds": NUM_ROUNDS,
        "current_epsilon": policy.current_epsilon if hasattr(policy, 'current_epsilon') else EPSILON,
        "strategies": {},
        "selected_arm": bandit_state["selected_arm"],
        "reward": bandit_state["reward"],
        "converged": bandit_state["converged"],
    }
    
    for arm in arm_ids:
        mean_reward = policy._rewards[arm].get() if arm in policy._rewards else 0.0
        pulls = policy._counts.get(arm, 0)
        share = pulls / policy._n if policy._n > 0 else 0.0
        state["strategies"][arm] = {
            "mean_reward": mean_reward,
            "pulls": pulls,
            "share": share,
            "true_prob": STRATEGY_PROBS[arm],
        }
    
    return state


def run_bandit_simulation():
    global bandit_state
    
    random.seed(SEED)
    
    arm_ids = list(STRATEGY_PROBS.keys())
    
    policy = EpsilonGreedy(
        epsilon=EPSILON,
        decay=DECAY,
        reward_obj=Mean,
        burn_in=BURN_IN,
        seed=SEED,
    )
    
    with state_lock:
        bandit_state["policy"] = policy
        bandit_state["running"] = True
        bandit_state["round_num"] = 0
        bandit_state["converged"] = False
        bandit_state["error"] = None
        bandit_state["history"] = []
    
    try:
        for round_num in range(1, NUM_ROUNDS + 1):
            selected_arm = policy.pull(arm_ids)
            reward = simulate_reward(selected_arm)
            policy.update(selected_arm, reward)
            
            with state_lock:
                bandit_state["round_num"] = round_num
                bandit_state["selected_arm"] = selected_arm
                bandit_state["reward"] = reward
                
                state_snapshot = get_policy_state(policy, arm_ids)
                bandit_state["history"].append(state_snapshot)
            
            time.sleep(0.05)
        
        final_counts = {arm: policy._counts.get(arm, 0) for arm in arm_ids}
        best_arm = max(final_counts, key=final_counts.get)
        
        converged = best_arm == "C" and all(
            final_counts["C"] >= final_counts[arm] for arm in arm_ids if arm != "C"
        )
        
        with state_lock:
            bandit_state["converged"] = converged
            bandit_state["running"] = False
            
    except Exception as e:
        with state_lock:
            bandit_state["running"] = False
            bandit_state["error"] = str(e)
            import traceback
            traceback.print_exc()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/state')
def get_state():
    with state_lock:
        if bandit_state["policy"] is None:
            return jsonify({
                "running": False,
                "round_num": 0,
                "total_rounds": NUM_ROUNDS,
                "strategies": {
                    arm: {
                        "mean_reward": 0.0,
                        "pulls": 0,
                        "share": 0.0,
                        "true_prob": STRATEGY_PROBS[arm],
                    } for arm in bandit_state["arm_ids"]
                },
                "selected_arm": None,
                "reward": 0.0,
                "converged": False,
                "history": [],
            })
        
        state = get_policy_state(bandit_state["policy"], bandit_state["arm_ids"])
        state["running"] = bandit_state["running"]
        state["error"] = bandit_state["error"]
        state["history"] = bandit_state["history"]
        return jsonify(state)


@app.route('/api/start', methods=['POST'])
def start_simulation():
    with state_lock:
        if bandit_state["running"]:
            return jsonify({"status": "already running"})
    
    thread = threading.Thread(target=run_bandit_simulation)
    thread.daemon = True
    thread.start()
    
    return jsonify({"status": "started"})


@app.route('/api/reset', methods=['POST'])
def reset_simulation():
    global bandit_state
    
    with state_lock:
        bandit_state = {
            "running": False,
            "round_num": 0,
            "policy": None,
            "arm_ids": list(STRATEGY_PROBS.keys()),
            "selected_arm": None,
            "reward": 0.0,
            "history": [],
            "converged": False,
            "error": None,
        }
    
    return jsonify({"status": "reset"})


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5001)
