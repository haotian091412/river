from __future__ import annotations

import random
import sys

from river import bandit, stats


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


def print_status(
    round_num: int,
    policy: bandit.EpsilonGreedy,
    arm_ids: list[str],
    selected_arm: str,
    reward: float,
):
    print(f"\n{'='*60}")
    print(f"Round {round_num:3d}/{NUM_ROUNDS} | Selected: {selected_arm} | Reward: {reward:.1f}")
    print(f"{'='*60}")
    print(f"{'Strategy':<10} {'Weight (Mean)':<15} {'Pulls':<10} {'Share':<10}")
    print("-" * 50)
    
    for arm in arm_ids:
        mean_reward = policy._rewards[arm].get() if arm in policy._rewards else 0.0
        pulls = policy._counts[arm]
        share = pulls / policy._n if policy._n > 0 else 0.0
        print(f"{arm:<10} {mean_reward:.4f}{'':<6} {pulls:<10} {share:.2%}")
    
    print(f"\nCurrent epsilon: {policy.current_epsilon:.4f}")
    sys.stdout.flush()


def run_bandit():
    random.seed(SEED)
    
    arm_ids = list(STRATEGY_PROBS.keys())
    
    policy = bandit.EpsilonGreedy(
        epsilon=EPSILON,
        decay=DECAY,
        reward_obj=stats.Mean(),
        seed=SEED,
    )
    
    for round_num in range(1, NUM_ROUNDS + 1):
        selected_arm = policy.pull(arm_ids)
        
        reward = simulate_reward(selected_arm)
        
        policy.update(selected_arm, reward)
        
        if round_num % 20 == 0 or round_num == NUM_ROUNDS:
            print_status(round_num, policy, arm_ids, selected_arm, reward)
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    final_counts = {arm: policy._counts[arm] for arm in arm_ids}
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
    print("BANDIT CONVERGED")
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
    print(f"\nAlgorithm: EpsilonGreedy (epsilon={EPSILON}, decay={DECAY})")
    print(f"Total rounds: {NUM_ROUNDS}")
    print("\nStarting simulation...")
    
    try:
        success = run_bandit()
        if success:
            print("\n✓ Test PASSED!")
            sys.exit(0)
    except AssertionError as e:
        print(f"\n✗ Test FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
