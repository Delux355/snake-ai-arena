# 🐍 Snake AI Arena — A* vs Hybrid vs Q-Learning

> **AI in Computer Games** — An intelligent Snake game platform comparing multiple AI strategies in a competitive multi-agent environment.

📚 *Zhejiang University of Technology — Introduction to Artificial Intelligence (2026)*

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **3 AI Agents** | A* Search, Hybrid (A* + Hamiltonian), Q-Learning |
| **Competitive Arena** | All agents compete on the same grid simultaneously |
| **Obstacle Maps** | 5 map layouts: Empty, Center Walls, Maze, Cross, 4 Rooms |
| **Power-ups** | Speed Boost, Shrink Snake, Score Doubler |
| **Human Player** | Take control of the red snake with WASD |
| **Path Visualization** | See A* planned paths and explored nodes in real-time |
| **Heat Map** | Toggle to visualize most-visited cells |
| **Web Version** | Play in any browser — no installation needed |
| **Auto Analysis** | Generate publication-quality charts from match data |
| **Q-Learning Training** | Train the RL agent with customizable parameters |

---

## 🚀 Quick Start

### Requirements
```
Python 3.8+
pip install pygame matplotlib
```

### Run the Arena
```bash
# Professional arena with side panel
python snake_arena_pro.py

# Or open the web version in any browser
open snake_web.html
```

### Train Q-Learning Agent
```bash
python train_qlearning.py
```

### Generate Analysis Charts
```bash
python analyze_results.py
```

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| `H` | Toggle human mode (WASD to move Red snake) |
| `T` | Toggle Q-Learning training mode |
| `S` | Save Q-table |
| `M` | Toggle heat map overlay |
| `P` | Pause / Resume |
| `UP/DOWN` | Adjust game speed (1-60 FPS) |
| `R` | Restart match |
| `ESC` | Quit |

---

## 🤖 AI Agents

### A* Agent (Blue)
Uses the A* search algorithm with Manhattan distance heuristic to find the shortest path to food. Includes a **safety verification** step: after finding a path, it simulates the move and checks if the snake can still reach its own tail — preventing self-trapping.

### Hybrid Agent (Green)
Combines A* search with a **Hamiltonian cycle fallback**. When A* cannot find a safe path, the agent follows a pre-computed Hamiltonian path that visits every cell on the grid, guaranteeing survival until a safe path reopens.

### Q-Learning Agent (Red)
A reinforcement learning agent that learns from experience. State representation includes food direction and danger detection in 4 directions. Uses an epsilon-greedy policy with configurable learning rate and discount factor.

---

## 📊 Results

Over 100 competitive matches on a 20×20 grid:

| Metric | A* (Blue) | Hybrid (Green) | Q-Learning (Red) |
|--------|-----------|----------------|-------------------|
| **Win Rate** | 27% | 44% | 0% |
| **Avg Score** | 1522 | 1699 | 468 |
| **Max Score** | 2000 | 2000 | 2000 |

The Hybrid agent consistently outperforms pure A* due to its Hamiltonian fallback preventing late-game self-trapping.

---

## 📁 Project Structure

```
ai-project/
├── snake_astar.py          # Single A* agent (basic version)
├── snake_arena.py           # 3-snake arena (basic)
├── snake_arena_pro.py       # Professional arena with side panel
├── snake_web.html           # Web browser version
├── evaluate.py              # Single agent evaluation (100 games)
├── evaluate_arena.py        # Arena evaluation (100 matches)
├── analyze_results.py       # Generate matplotlib charts
├── train_qlearning.py       # Q-Learning training script
├── q_table.pkl              # Pre-trained Q-table
├── match_history.csv        # Match results data
└── charts/                  # Generated analysis charts
    ├── win_rate_pie.png
    ├── score_comparison.png
    ├── score_distribution.png
    ├── score_over_time.png
    └── survival_steps.png
```

---

## 👥 Team

| Student ID | Name |
|-----------|------|
| 312023704005 | Abderrahmane Meksem |
| 312023704012 | Hadil Ouhmidou |
| 312023705010 | Hamza Ait Oufkir |

---

## 📝 License

This project was developed as a course assignment for Introduction to Artificial Intelligence at Zhejiang University of Technology (ZJUT), June 2026.
