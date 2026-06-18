"""
Train the Q-Learning agent by running many fast games.
Saves the trained Q-table to q_table.pkl.

Run with: python train_qlearning.py
"""

from snake_arena import SnakeArena

NUM_EPISODES = 5000
MAX_STEPS = 2000

def main():
    arena = SnakeArena(use_q_learning=True)
    arena.q_agent.training = True
    arena.q_agent.epsilon = 0.3  # higher exploration during training

    best_score = 0

    for ep in range(1, NUM_EPISODES + 1):
        arena.reset()
        arena.q_agent.training = True
        arena.q_agent.epsilon = max(0.05, 0.3 - (ep / NUM_EPISODES) * 0.25)

        while not arena.game_over and arena.steps < MAX_STEPS:
            arena.update()

        if arena.score3 > best_score:
            best_score = arena.score3

        if ep % 200 == 0:
            print(f"Episode {ep:5d}: Red score={arena.score3:3d}, "
                  f"best={best_score}, Q-table size={len(arena.q_agent.q_table)}, "
                  f"epsilon={arena.q_agent.epsilon:.3f}")

    arena.q_agent.save("q_table.pkl")
    print(f"\nTraining complete! Q-table saved with {len(arena.q_agent.q_table)} entries.")
    print(f"Best Red score: {best_score}")

if __name__ == "__main__":
    main()
