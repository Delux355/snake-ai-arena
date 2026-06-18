"""
Professional Analysis & Chart Generator
========================================
Generates publication-quality charts from match_history.csv

Run: python analyze_results.py
Outputs: charts/ folder with PNG files for the report

If no CSV exists, runs 100 headless matches first.
"""

import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

CHART_DIR = "charts"
CSV_FILE = "match_history.csv"


def run_matches_if_needed():
    """Run 100 headless matches if no CSV exists."""
    if os.path.exists(CSV_FILE):
        return
    print("No match_history.csv found. Running 100 matches...")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from snake_arena_pro import SnakeArena
    arena = SnakeArena(use_q_learning=True)
    for i in range(100):
        arena.reset()
        while not arena.game_over and arena.steps < 2000:
            arena.update()
        arena.log_match()
        arena.game_count += 1
        if (i+1) % 20 == 0:
            print(f"  Completed {i+1}/100 matches")
    arena.save_csv(CSV_FILE)
    print(f"Saved {len(arena.match_log)} matches to {CSV_FILE}")


def load_data():
    data = []
    with open(CSV_FILE, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                "match": int(row["match"]),
                "astar": int(row["astar_score"]),
                "hybrid": int(row["hybrid_score"]),
                "qlearn": int(row["qlearning_score"]),
                "winner": row["winner"],
                "steps": int(row["steps"]),
            })
    return data


def chart_style():
    """Apply consistent professional style."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 12,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': '#FAFBFC',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.color': '#CCCCCC',
    })


def chart_win_rate(data):
    """Pie chart of win rates."""
    wins = {"A*": 0, "Hybrid": 0, "Q-Learning": 0, "Tie": 0}
    for d in data:
        w = d["winner"]
        if w == "1": wins["A*"] += 1
        elif w == "2": wins["Hybrid"] += 1
        elif w == "3": wins["Q-Learning"] += 1
        else: wins["Tie"] += 1

    labels = list(wins.keys())
    sizes = list(wins.values())
    colors = ['#3B82F6', '#22C55E', '#EF4444', '#94A3B8']
    explode = [0.03] * 4

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, explode=explode,
        autopct='%1.1f%%', startangle=140,
        textprops={'fontsize': 13}, pctdistance=0.75
    )
    for t in autotexts:
        t.set_fontweight('bold')
        t.set_color('white')
    ax.set_title("Win Rate Distribution (100 Matches)", fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/win_rate_pie.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  Created: win_rate_pie.png")


def chart_score_comparison(data):
    """Bar chart comparing average scores."""
    astar_scores = [d["astar"] for d in data]
    hybrid_scores = [d["hybrid"] for d in data]
    qlearn_scores = [d["qlearn"] for d in data]

    agents = ['A* Agent', 'Hybrid Agent', 'Q-Learning Agent']
    avgs = [np.mean(astar_scores), np.mean(hybrid_scores), np.mean(qlearn_scores)]
    maxs = [max(astar_scores), max(hybrid_scores), max(qlearn_scores)]
    colors = ['#3B82F6', '#22C55E', '#EF4444']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Average scores
    bars1 = ax1.bar(agents, avgs, color=colors, width=0.6, edgecolor='white', linewidth=1)
    ax1.set_title("Average Score per Agent", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Average Score")
    for bar, val in zip(bars1, avgs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold')

    # Max scores
    bars2 = ax2.bar(agents, maxs, color=colors, width=0.6, edgecolor='white', linewidth=1)
    ax2.set_title("Maximum Score per Agent", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Max Score")
    for bar, val in zip(bars2, maxs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/score_comparison.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  Created: score_comparison.png")


def chart_score_distribution(data):
    """Histogram of score distributions."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    agents = [
        ("A* Agent", [d["astar"] for d in data], '#3B82F6'),
        ("Hybrid Agent", [d["hybrid"] for d in data], '#22C55E'),
        ("Q-Learning Agent", [d["qlearn"] for d in data], '#EF4444'),
    ]

    for ax, (name, scores, color) in zip(axes, agents):
        ax.hist(scores, bins=15, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
        ax.axvline(np.mean(scores), color='black', linestyle='--', linewidth=1.5, label=f'Mean: {np.mean(scores):.1f}')
        ax.set_title(name, fontsize=13, fontweight='bold')
        ax.set_xlabel("Score")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=10)

    plt.suptitle("Score Distribution per Agent (100 Matches)", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/score_distribution.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  Created: score_distribution.png")


def chart_score_over_time(data):
    """Line chart of scores over matches (rolling average)."""
    window = 10
    matches = list(range(1, len(data) + 1))

    fig, ax = plt.subplots(figsize=(12, 5))

    for name, key, color in [("A*", "astar", '#3B82F6'), ("Hybrid", "hybrid", '#22C55E'), ("Q-Learning", "qlearn", '#EF4444')]:
        scores = [d[key] for d in data]
        # Rolling average
        if len(scores) >= window:
            rolling = [np.mean(scores[max(0, i-window):i+1]) for i in range(len(scores))]
        else:
            rolling = scores
        ax.plot(matches, rolling, color=color, linewidth=2, label=f'{name} (rolling avg)', alpha=0.9)
        ax.fill_between(matches, rolling, alpha=0.1, color=color)

    ax.set_title(f"Score Progression Over Matches (Rolling {window}-match Average)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Match Number")
    ax.set_ylabel("Score")
    ax.legend(loc='upper left', fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/score_over_time.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  Created: score_over_time.png")


def chart_survival_steps(data):
    """Box plot of survival steps."""
    fig, ax = plt.subplots(figsize=(8, 5))
    steps = [d["steps"] for d in data]

    bp = ax.boxplot([steps], tick_labels=["All Matches"], patch_artist=True,
                    boxprops=dict(facecolor='#3B82F6', alpha=0.6),
                    medianprops=dict(color='#EF4444', linewidth=2))
    ax.set_title("Match Duration Distribution", fontsize=14, fontweight='bold')
    ax.set_ylabel("Steps")
    ax.text(1, np.median(steps) + 20, f'Median: {np.median(steps):.0f}', ha='center', fontsize=11, color='#EF4444')
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/survival_steps.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  Created: survival_steps.png")


def print_summary(data):
    """Print text summary."""
    print("\n" + "=" * 55)
    print("MATCH ANALYSIS SUMMARY")
    print("=" * 55)

    for name, key in [("A* Agent", "astar"), ("Hybrid Agent", "hybrid"), ("Q-Learning", "qlearn")]:
        scores = [d[key] for d in data]
        print(f"\n{name}:")
        print(f"  Average: {np.mean(scores):.2f}")
        print(f"  Max:     {max(scores)}")
        print(f"  Min:     {min(scores)}")
        print(f"  StdDev:  {np.std(scores):.2f}")

    wins = {"1": 0, "2": 0, "3": 0, "tie": 0}
    for d in data:
        w = str(d["winner"])
        wins[w] = wins.get(w, 0) + 1
    print(f"\nWin Rates:")
    print(f"  A*:        {wins.get('1', 0)}%")
    print(f"  Hybrid:    {wins.get('2', 0)}%")
    print(f"  Q-Learning:{wins.get('3', 0)}%")
    print(f"  Ties:      {wins.get('tie', 0)}%")
    print("=" * 55)


def main():
    chart_style()
    os.makedirs(CHART_DIR, exist_ok=True)

    run_matches_if_needed()
    data = load_data()
    print(f"\nLoaded {len(data)} matches from {CSV_FILE}")
    print("\nGenerating charts...")

    chart_win_rate(data)
    chart_score_comparison(data)
    chart_score_distribution(data)
    chart_score_over_time(data)
    chart_survival_steps(data)

    print_summary(data)
    print(f"\nAll charts saved to {CHART_DIR}/ folder!")
    print("Use these in your report and presentation.")


if __name__ == "__main__":
    main()
