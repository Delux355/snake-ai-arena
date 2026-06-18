"""
Headless evaluation script for the Snake A* agent.
Runs multiple games WITHOUT a display and reports statistics
(average score, max score, average survival steps).

Useful for the report's "Results" / "Conclusion" section.

Run with: python evaluate.py
"""

from snake_astar import SnakeGame

NUM_GAMES = 100
MAX_STEPS = 2000  # safety cap to avoid infinite loops


def run_one_game():
    game = SnakeGame()
    while not game.game_over and game.steps < MAX_STEPS:
        game.update()
    return game.score, game.steps


def main():
    scores = []
    steps_list = []

    for i in range(NUM_GAMES):
        score, steps = run_one_game()
        scores.append(score)
        steps_list.append(steps)
        print(f"Game {i+1:3d}: score={score:3d}, steps={steps:4d}")

    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    min_score = min(scores)
    avg_steps = sum(steps_list) / len(steps_list)

    print("\n--- Summary over", NUM_GAMES, "games ---")
    print(f"Average score: {avg_score:.2f}")
    print(f"Max score:     {max_score}")
    print(f"Min score:     {min_score}")
    print(f"Average steps: {avg_steps:.2f}")


if __name__ == "__main__":
    main()
   