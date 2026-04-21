from __future__ import annotations

import collections
import math
import random
import time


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


STRATEGY_PROBS = {
    "A": 0.2,
    "B": 0.5,
    "C": 0.8,
}

NUM_ROUNDS = 200
EPSILON = 0.1
DECAY = 0.01
SEED = 42


def simulate_reward(strategy_id: str) -> float:
    prob = STRATEGY_PROBS[strategy_id]
    return 1.0 if random.random() < prob else 0.0


def run_test():
    random.seed(SEED)
    
    arm_ids = list(STRATEGY_PROBS.keys())
    
    policy = EpsilonGreedy(
        epsilon=EPSILON,
        decay=DECAY,
        reward_obj=Mean,
        burn_in=5,
        seed=SEED,
    )
    
    for round_num in range(1, NUM_ROUNDS + 1):
        selected_arm = policy.pull(arm_ids)
        reward = simulate_reward(selected_arm)
        policy.update(selected_arm, reward)
        
        if round_num % 40 == 0 or round_num == NUM_ROUNDS:
            print(f"\nRound {round_num}/{NUM_ROUNDS}")
            print(f"{'Strategy':<10} {'Mean Reward':<15} {'Pulls':<10} {'Share':<10}")
            print("-" * 50)
            for arm in arm_ids:
                mean = policy._rewards[arm].get()
                pulls = policy._counts[arm]
                share = pulls / policy._n if policy._n > 0 else 0.0
                print(f"{arm:<10} {mean:.4f}{'':<6} {pulls:<10} {share:.2%}")
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    final_counts = {arm: policy._counts.get(arm, 0) for arm in arm_ids}
    final_means = {arm: policy._rewards[arm].get() for arm in arm_ids}
    
    for arm in sorted(arm_ids, key=lambda x: final_counts[x], reverse=True):
        print(f"Strategy {arm}:")
        print(f"  Pulls: {final_counts[arm]}")
        print(f"  Mean Reward: {final_means[arm]:.4f}")
        print(f"  True Probability: {STRATEGY_PROBS[arm]}")
        print()
    
    best_arm = max(final_counts, key=final_counts.get)
    max_pulls = final_counts[best_arm]
    
    print(f"Most selected strategy: {best_arm} ({max_pulls} times)")
    
    assert best_arm == "C", f"Expected strategy C to be most selected, but got {best_arm}"
    assert all(final_counts["C"] >= final_counts[arm] for arm in arm_ids if arm != "C"), \
        "Strategy C should have the highest selection count"
    
    print("\n" + "="*60)
    print("✅ BANDIT CONVERGED")
    print("="*60)
    print(f"\nSummary:")
    print(f"- Total rounds: {NUM_ROUNDS}")
    print(f"- Strategy C (true prob={STRATEGY_PROBS['C']}) was correctly identified as best")
    print(f"- Final epsilon: {policy.current_epsilon:.4f}")
    
    return True


if __name__ == "__main__":
    print("="*60)
    print("MULTI-ARMED BANDIT - RECOMMENDATION STRATEGY SELECTION")
    print("="*60)
    print(f"\nStrategies:")
    for arm, prob in STRATEGY_PROBS.items():
        print(f"  - Strategy {arm}: true reward probability = {prob}")
    print(f"\nAlgorithm: EpsilonGreedy (epsilon={EPSILON}, decay={DECAY}, burn_in=5)")
    print(f"Total rounds: {NUM_ROUNDS}")
    print("\nStarting simulation...")
    
    try:
        success = run_test()
        if success:
            print("\n✓ Test PASSED!")
    except AssertionError as e:
        print(f"\n✗ Test FAILED: {e}")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
