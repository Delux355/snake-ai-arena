"""
AI in Computer Games - Professional 3-Snake Arena
==================================================
Features:
 1. 3 AI Agents: A* (Blue), Hybrid (Green), Q-Learning (Red)
 2. Side Panel with live stats, win rates, algorithm descriptions
 3. Path Visualization (planned path shown as dots)
 4. Heat Map Mode (press M - shows most visited cells)
 5. Human Player Mode (press H, control Red with WASD)
 6. Speed Control (UP/DOWN arrows)
 7. Auto-Restart with match history
 8. Death Markers (X where each snake died)
 9. CSV Export (every match saved to match_history.csv)
10. Pause (press P)

Controls:
  H = Toggle human mode (WASD to move Red)
  T = Toggle Q-Learning training
  S = Save Q-table
  M = Toggle heat map overlay
  P = Pause/Resume
  UP/DOWN = Speed control
  ESC = Quit
"""

import pygame
import random
import heapq
import pickle
import os
import time
import csv
import math

# ======================== CONFIG ========================
GRID_WIDTH = 20
GRID_HEIGHT = 20
CELL_SIZE = 28
FPS = 10

GAME_W = GRID_WIDTH * CELL_SIZE
GAME_H = GRID_HEIGHT * CELL_SIZE
PANEL_W = 260
WIDTH = GAME_W + PANEL_W
HEIGHT = GAME_H

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (60, 120, 255)
DARK_BLUE = (30, 70, 220)
GREEN = (50, 220, 100)
DARK_GREEN = (25, 170, 60)
RED = (255, 70, 70)
DARK_RED = (220, 30, 30)
YELLOW = (255, 220, 50)
ORANGE = (255, 165, 0)
GRAY = (35, 35, 40)
LIGHT_GRAY = (120, 120, 130)
DARK_GRAY = (20, 22, 28)
PANEL_BG = (18, 20, 30)
PANEL_BORDER = (40, 45, 60)
FOOD_COLOR = (255, 255, 255)
FOOD_GLOW = (255, 255, 200)
GOLD = (255, 200, 50)

UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)

# ======================== HAMILTONIAN PATH ========================
def generate_hamiltonian_path(w, h):
    path = []
    for y in range(h):
        if y % 2 == 0:
            for x in range(w):
                path.append((x, y))
        else:
            for x in range(w - 1, -1, -1):
                path.append((x, y))
    return path

HAMILTONIAN_PATH = generate_hamiltonian_path(GRID_WIDTH, GRID_HEIGHT)
PATH_INDEX_MAP = {pos: idx for idx, pos in enumerate(HAMILTONIAN_PATH)}

# ======================== A* SEARCH ========================
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def a_star(start, goal, obstacles, grid_w, grid_h):
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    visited = set()
    explored_nodes = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path, explored_nodes
        if current in visited:
            continue
        visited.add(current)
        explored_nodes.add(current)

        for dx, dy in [UP, DOWN, LEFT, RIGHT]:
            neighbor = (current[0] + dx, current[1] + dy)
            if not (0 <= neighbor[0] < grid_w and 0 <= neighbor[1] < grid_h):
                continue
            if neighbor in obstacles or neighbor in visited:
                continue
            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
    return None, explored_nodes

# ======================== Q-LEARNING AGENT ========================
class QLearningAgent:
    def __init__(self, epsilon=0.1, alpha=0.1, gamma=0.9):
        self.q_table = {}
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.training = False
        self.total_reward = 0

    def get_state(self, head, food, snake_body, other_bodies, grid_w, grid_h):
        dx = food[0] - head[0]
        dy = food[1] - head[1]
        food_dir = 0
        if abs(dx) > abs(dy):
            food_dir = 0 if dx > 0 else 1
        else:
            food_dir = 2 if dy > 0 else 3

        danger = []
        for ddx, ddy in [UP, DOWN, LEFT, RIGHT]:
            neighbor = (head[0] + ddx, head[1] + ddy)
            safe = True
            if not (0 <= neighbor[0] < grid_w and 0 <= neighbor[1] < grid_h):
                safe = False
            if neighbor in set(snake_body[:-1]):
                safe = False
            for body in other_bodies:
                if neighbor in set(body):
                    safe = False
            danger.append(1 if safe else 0)
        return (food_dir, danger[0], danger[1], danger[2], danger[3])

    def get_action(self, state, possible_actions=None):
        if possible_actions is None:
            possible_actions = [UP, DOWN, LEFT, RIGHT]
        if random.random() < self.epsilon and self.training:
            return random.choice(possible_actions)
        best_action = possible_actions[0]
        best_value = -999
        for action in possible_actions:
            q_value = self.q_table.get((state, action), 0)
            if q_value > best_value:
                best_value = q_value
                best_action = action
        return best_action

    def update(self, state, action, reward, next_state):
        if self.training:
            old_q = self.q_table.get((state, action), 0)
            next_max = max([self.q_table.get((next_state, a), 0) for a in [UP, DOWN, LEFT, RIGHT]])
            new_q = old_q + self.alpha * (reward + self.gamma * next_max - old_q)
            self.q_table[(state, action)] = new_q
            self.total_reward += reward

    def save(self, filename="q_table.pkl"):
        with open(filename, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, filename="q_table.pkl"):
        if os.path.exists(filename):
            with open(filename, "rb") as f:
                self.q_table = pickle.load(f)
            return True
        return False

# ======================== AGENT STRATEGIES ========================
def is_move_safe(next_head, snake_body, grid_w, grid_h, other_bodies):
    simulated_body = [next_head] + snake_body[:-1]
    new_tail = simulated_body[-1]
    obstacles = set(simulated_body[:-1])
    for body in other_bodies:
        obstacles.update(body)
    path, _ = a_star(next_head, new_tail, obstacles, grid_w, grid_h)
    return path is not None

def agent_astar(head, food, snake_body, grid_w, grid_h, other_bodies):
    obstacles = set(snake_body[:-1])
    for body in other_bodies:
        obstacles.update(body)
    path, explored = a_star(head, food, obstacles, grid_w, grid_h)
    if path:
        next_step = path[0]
        if is_move_safe(next_step, snake_body, grid_w, grid_h, other_bodies):
            return (next_step[0] - head[0], next_step[1] - head[1]), path, explored
    return survival_move(head, snake_body, grid_w, grid_h, other_bodies), None, explored

def agent_hybrid(head, food, snake_body, grid_w, grid_h, other_bodies):
    obstacles = set(snake_body[:-1])
    for body in other_bodies:
        obstacles.update(body)
    path, explored = a_star(head, food, obstacles, grid_w, grid_h)
    if path:
        next_step = path[0]
        if is_move_safe(next_step, snake_body, grid_w, grid_h, other_bodies):
            return (next_step[0] - head[0], next_step[1] - head[1]), path, explored
    head_idx = PATH_INDEX_MAP.get(head, 0)
    next_idx = (head_idx + 1) % len(HAMILTONIAN_PATH)
    next_cell = HAMILTONIAN_PATH[next_idx]
    blocked = next_cell in set(snake_body[:-1])
    for body in other_bodies:
        if next_cell in set(body):
            blocked = True
            break
    if blocked:
        return survival_move(head, snake_body, grid_w, grid_h, other_bodies), None, explored
    return (next_cell[0] - head[0], next_cell[1] - head[1]), None, explored

def survival_move(head, snake_body, grid_w, grid_h, other_bodies):
    obstacles = set(snake_body[:-1])
    for body in other_bodies:
        obstacles.update(body)
    best_move = None
    best_score = -999
    for dx, dy in [UP, DOWN, LEFT, RIGHT]:
        neighbor = (head[0] + dx, head[1] + dy)
        if not (0 <= neighbor[0] < grid_w and 0 <= neighbor[1] < grid_h):
            continue
        if neighbor in obstacles:
            continue
        dist_to_tail = heuristic(neighbor, snake_body[-1])
        score = -dist_to_tail
        if score > best_score:
            best_score = score
            best_move = (dx, dy)
    if best_move is None:
        return (0, 0)
    return best_move

def agent_qlearning(head, food, snake_body, grid_w, grid_h, other_bodies, q_agent):
    state = q_agent.get_state(head, food, snake_body, other_bodies, grid_w, grid_h)
    obstacles = set(snake_body[:-1])
    for body in other_bodies:
        obstacles.update(body)
    safe_actions = []
    for dx, dy in [UP, DOWN, LEFT, RIGHT]:
        neighbor = (head[0] + dx, head[1] + dy)
        if (0 <= neighbor[0] < grid_w and 0 <= neighbor[1] < grid_h
            and neighbor not in obstacles):
            safe_actions.append((dx, dy))
    if not safe_actions:
        return (0, -1), state
    action = q_agent.get_action(state, safe_actions)
    return action, state

# ======================== HUMAN AGENT ========================
human_direction = RIGHT
def agent_human():
    global human_direction
    return human_direction

# ======================== SNAKE ARENA ========================
class SnakeArena:
    def __init__(self, use_q_learning=True):
        self.grid_w = GRID_WIDTH
        self.grid_h = GRID_HEIGHT
        self.use_q_learning = use_q_learning
        self.win_history = []
        self.score_history = {"astar": [], "hybrid": [], "qlearning": []}
        self.game_count = 0
        self.heat_map = [[0]*GRID_HEIGHT for _ in range(GRID_WIDTH)]
        self.death_markers = []
        self.match_log = []
        self.reset()

    def reset(self):
        start1 = (4, self.grid_h // 2)
        self.snake1 = [start1, (start1[0]-1, start1[1]), (start1[0]-2, start1[1])]
        self.dir1 = RIGHT
        self.score1 = 0
        self.alive1 = True
        self.path1 = None
        self.explored1 = set()

        start2 = (self.grid_w - 5, self.grid_h // 2)
        self.snake2 = [start2, (start2[0]+1, start2[1]), (start2[0]+2, start2[1])]
        self.dir2 = LEFT
        self.score2 = 0
        self.alive2 = True
        self.path2 = None
        self.explored2 = set()

        start3 = (self.grid_w // 2, self.grid_h // 2 - 4)
        self.snake3 = [start3, (start3[0], start3[1]+1), (start3[0], start3[1]+2)]
        self.dir3 = DOWN
        self.score3 = 0
        self.alive3 = True
        self.path3 = None

        self.q_agent = QLearningAgent()
        if self.use_q_learning:
            self.q_agent.load()
            self.q_agent.training = False

        self.human_mode = False
        self.prev_state3 = None
        self.prev_action3 = None
        self.steps = 0
        self.spawn_food()
        self.game_over = False
        self.winner = None
        self.game_over_time = 0
        self.death_markers = []
        self.paused = False

    def spawn_food(self):
        all_bodies = set(self.snake1) | set(self.snake2) | set(self.snake3)
        empty = [(x,y) for x in range(self.grid_w) for y in range(self.grid_h) if (x,y) not in all_bodies]
        if empty:
            self.food = random.choice(empty)
        else:
            self.food = (0, 0)

    def move_snake(self, snake, direction, snake_id):
        head = snake[0]
        new_head = (head[0] + direction[0], head[1] + direction[1])
        if not (0 <= new_head[0] < self.grid_w and 0 <= new_head[1] < self.grid_h):
            return False, snake
        if new_head in set(snake[:-1]):
            return False, snake
        others = {1: [self.snake2, self.snake3], 2: [self.snake1, self.snake3], 3: [self.snake1, self.snake2]}
        for other in others.get(snake_id, []):
            if new_head in set(other):
                return False, snake
        new_snake = [new_head] + snake
        if new_head == self.food:
            return True, new_snake
        else:
            new_snake.pop()
            return True, new_snake

    def log_match(self):
        self.match_log.append({
            "match": self.game_count,
            "astar_score": self.score1,
            "hybrid_score": self.score2,
            "qlearning_score": self.score3,
            "winner": self.winner,
            "steps": self.steps
        })
        self.score_history["astar"].append(self.score1)
        self.score_history["hybrid"].append(self.score2)
        self.score_history["qlearning"].append(self.score3)

    def save_csv(self, filename="match_history.csv"):
        if not self.match_log:
            return
        with open(filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["match","astar_score","hybrid_score","qlearning_score","winner","steps"])
            writer.writeheader()
            writer.writerows(self.match_log)

    def update(self):
        if self.paused:
            return
        if self.game_over:
            if time.time() - self.game_over_time > 2.0:
                self.log_match()
                if self.winner is not None and self.winner != 'tie':
                    self.win_history.append(self.winner)
                if len(self.win_history) > 50:
                    self.win_history.pop(0)
                self.game_count += 1
                self.save_csv()
                self.reset()
            return

        ob1 = [self.snake2, self.snake3]
        ob2 = [self.snake1, self.snake3]
        ob3 = [self.snake1, self.snake2]

        if self.alive1:
            self.dir1, self.path1, self.explored1 = agent_astar(
                self.snake1[0], self.food, self.snake1, self.grid_w, self.grid_h, ob1)
        if self.alive2:
            self.dir2, self.path2, self.explored2 = agent_hybrid(
                self.snake2[0], self.food, self.snake2, self.grid_w, self.grid_h, ob2)
        if self.alive3:
            if self.human_mode:
                self.dir3 = agent_human()
            elif self.use_q_learning:
                self.dir3, state3 = agent_qlearning(
                    self.snake3[0], self.food, self.snake3, self.grid_w, self.grid_h, ob3, self.q_agent)
                self.prev_state3 = state3
                self.prev_action3 = self.dir3

        # Move snakes + update heat map
        for sid, (snake, direction, alive_attr) in enumerate([
            (self.snake1, self.dir1, 'alive1'),
            (self.snake2, self.dir2, 'alive2'),
            (self.snake3, self.dir3, 'alive3')], 1):
            if not getattr(self, alive_attr):
                continue
            ate, new_snake = self.move_snake(snake, direction, sid)
            if ate:
                if sid == 1: self.snake1 = new_snake; self.score1 += 1
                elif sid == 2: self.snake2 = new_snake; self.score2 += 1
                else: self.snake3 = new_snake; self.score3 += 1
                self.spawn_food()
                reward = 10
            elif new_snake != snake:
                if sid == 1: self.snake1 = new_snake
                elif sid == 2: self.snake2 = new_snake
                else: self.snake3 = new_snake
                reward = -0.1
            else:
                setattr(self, alive_attr, False)
                self.death_markers.append((snake[0], sid, self.steps))
                reward = -100

            # Heat map update
            if getattr(self, alive_attr):
                head = [self.snake1, self.snake2, self.snake3][sid-1][0]
                self.heat_map[head[0]][head[1]] += 1

            # Q-learning update for snake3
            if sid == 3 and self.use_q_learning and self.prev_state3 and not self.human_mode:
                new_state = self.q_agent.get_state(
                    self.snake3[0], self.food, self.snake3, [self.snake1, self.snake2], self.grid_w, self.grid_h)
                self.q_agent.update(self.prev_state3, self.prev_action3, reward, new_state)

        self.steps += 1
        alive_count = sum([self.alive1, self.alive2, self.alive3])
        if alive_count == 0 or self.steps >= 2000:
            self.game_over = True
            self.game_over_time = time.time()
            scores = [self.score1, self.score2, self.score3]
            max_score = max(scores)
            if scores.count(max_score) > 1:
                self.winner = 'tie'
            else:
                self.winner = scores.index(max_score) + 1

# ======================== RENDERING ========================
def draw_rounded_rect(surface, color, rect, radius=4):
    pygame.draw.rect(surface, color, rect, border_radius=radius)

def draw_arena(screen, arena, show_heat_map=False, frame=0):
    # Game area background
    game_surface = pygame.Surface((GAME_W, GAME_H))
    game_surface.fill(DARK_GRAY)

    # Grid
    for x in range(0, GAME_W, CELL_SIZE):
        pygame.draw.line(game_surface, (30, 32, 38), (x, 0), (x, GAME_H))
    for y in range(0, GAME_H, CELL_SIZE):
        pygame.draw.line(game_surface, (30, 32, 38), (0, y), (GAME_W, y))

    # Heat map overlay
    if show_heat_map:
        max_heat = max(max(row) for row in arena.heat_map) or 1
        for x in range(GRID_WIDTH):
            for y in range(GRID_HEIGHT):
                v = arena.heat_map[x][y]
                if v > 0:
                    intensity = min(255, int(v / max_heat * 200))
                    heat_surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
                    heat_surf.fill((255, 100, 0, intensity))
                    game_surface.blit(heat_surf, (x * CELL_SIZE, y * CELL_SIZE))

    # Explored nodes (faint dots)
    if hasattr(arena, 'explored1') and arena.explored1 and arena.alive1:
        for pos in arena.explored1:
            x, y = pos
            pygame.draw.circle(game_surface, (30, 50, 80),
                (x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2), 2)

    # Paths
    if arena.path1 and arena.alive1:
        for pos in arena.path1[:15]:
            x, y = pos
            pygame.draw.circle(game_surface, YELLOW,
                (x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2), 4)
    if arena.path2 and arena.alive2:
        for pos in arena.path2[:15]:
            x, y = pos
            pygame.draw.circle(game_surface, ORANGE,
                (x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2), 4)

    # Snakes
    def draw_snake(surface, snake, alive, head_color, body_color):
        if not alive:
            body_color = tuple(c // 3 for c in body_color)
            head_color = tuple(c // 3 for c in head_color)
        for i, (x, y) in enumerate(snake):
            color = head_color if i == 0 else body_color
            rect = pygame.Rect(x * CELL_SIZE + 1, y * CELL_SIZE + 1, CELL_SIZE - 2, CELL_SIZE - 2)
            draw_rounded_rect(surface, color, rect, 5)
            if i == 0 and alive:
                # Eye
                cx = x * CELL_SIZE + CELL_SIZE // 2
                cy = y * CELL_SIZE + CELL_SIZE // 2
                pygame.draw.circle(surface, WHITE, (cx - 3, cy - 3), 3)
                pygame.draw.circle(surface, BLACK, (cx - 3, cy - 3), 1)

    draw_snake(game_surface, arena.snake1, arena.alive1, DARK_BLUE, BLUE)
    draw_snake(game_surface, arena.snake2, arena.alive2, DARK_GREEN, GREEN)
    draw_snake(game_surface, arena.snake3, arena.alive3, DARK_RED, RED)

    # Death markers
    for pos, sid, step in arena.death_markers:
        x, y = pos
        cx = x * CELL_SIZE + CELL_SIZE // 2
        cy = y * CELL_SIZE + CELL_SIZE // 2
        pygame.draw.line(game_surface, (255, 255, 255), (cx-6, cy-6), (cx+6, cy+6), 2)
        pygame.draw.line(game_surface, (255, 255, 255), (cx-6, cy+6), (cx+6, cy-6), 2)

    # Food (pulsing glow)
    fx, fy = arena.food
    pulse = abs(math.sin(frame * 0.08)) * 4
    glow_rect = pygame.Rect(fx * CELL_SIZE + 2 - pulse, fy * CELL_SIZE + 2 - pulse,
                            CELL_SIZE - 4 + pulse*2, CELL_SIZE - 4 + pulse*2)
    glow_surf = pygame.Surface((int(glow_rect.w + 4), int(glow_rect.h + 4)), pygame.SRCALPHA)
    pygame.draw.ellipse(glow_surf, (255, 255, 200, 60), glow_surf.get_rect())
    game_surface.blit(glow_surf, (glow_rect.x - 2, glow_rect.y - 2))
    food_rect = pygame.Rect(fx * CELL_SIZE + 6, fy * CELL_SIZE + 6, CELL_SIZE - 12, CELL_SIZE - 12)
    pygame.draw.ellipse(game_surface, FOOD_COLOR, food_rect)

    screen.blit(game_surface, (0, 0))

def draw_panel(screen, arena, font_sm, font_md, font_lg, current_fps, show_heat_map):
    panel = pygame.Surface((PANEL_W, HEIGHT))
    panel.fill(PANEL_BG)
    pygame.draw.line(panel, PANEL_BORDER, (0, 0), (0, HEIGHT), 2)

    y = 10
    # Title
    title = font_md.render("SNAKE AI ARENA", True, GOLD)
    panel.blit(title, (PANEL_W//2 - title.get_width()//2, y))
    y += 35

    # Divider
    pygame.draw.line(panel, PANEL_BORDER, (15, y), (PANEL_W - 15, y), 1)
    y += 10

    # Current match scores
    scores = [
        ("A*", BLUE, arena.score1, arena.alive1, "Blue"),
        ("Hybrid", GREEN, arena.score2, arena.alive2, "Green"),
        ("Q-Learn" if not arena.human_mode else "Human", RED, arena.score3, arena.alive3, "Red"),
    ]
    for name, color, score, alive, label in scores:
        status = "" if alive else " [DEAD]"
        txt = font_sm.render(f"{name}: {score}{status}", True, color if alive else LIGHT_GRAY)
        panel.blit(txt, (15, y))
        y += 22

    y += 5
    txt = font_sm.render(f"Steps: {arena.steps} / 2000", True, WHITE)
    panel.blit(txt, (15, y))
    y += 25

    # Divider
    pygame.draw.line(panel, PANEL_BORDER, (15, y), (PANEL_W - 15, y), 1)
    y += 10

    # Win stats
    wins = {1: 0, 2: 0, 3: 0}
    for w in arena.win_history:
        if w in wins:
            wins[w] += 1
    total = max(1, len(arena.win_history))

    txt = font_md.render("WIN RATES", True, GOLD)
    panel.blit(txt, (15, y))
    y += 25

    # Mini bar chart
    bar_w = PANEL_W - 40
    bar_h = 16
    agents = [
        ("A*", BLUE, wins.get(1, 0)),
        ("Hybrid", GREEN, wins.get(2, 0)),
        ("Q-L/Human", RED, wins.get(3, 0)),
    ]
    for name, color, w in agents:
        pct = w / total if total > 0 else 0
        # Background bar
        pygame.draw.rect(panel, (40, 42, 50), (15, y, bar_w, bar_h), border_radius=3)
        # Fill bar
        fill_w = int(bar_w * pct)
        if fill_w > 0:
            pygame.draw.rect(panel, color, (15, y, fill_w, bar_h), border_radius=3)
        # Label
        lbl = font_sm.render(f"{name}: {w} ({pct*100:.0f}%)", True, WHITE)
        panel.blit(lbl, (15, y + bar_h + 2))
        y += bar_h + 22

    y += 5
    txt = font_sm.render(f"Matches: {arena.game_count}", True, LIGHT_GRAY)
    panel.blit(txt, (15, y))
    y += 25

    # Divider
    pygame.draw.line(panel, PANEL_BORDER, (15, y), (PANEL_W - 15, y), 1)
    y += 10

    # Controls
    txt = font_md.render("CONTROLS", True, GOLD)
    panel.blit(txt, (15, y))
    y += 22
    controls = [
        "H: Human mode",
        "T: Train Q-Learning",
        "S: Save Q-table",
        "M: Heat map",
        "P: Pause",
        "UP/DOWN: Speed",
        "ESC: Quit",
    ]
    for c in controls:
        txt = font_sm.render(c, True, LIGHT_GRAY)
        panel.blit(txt, (20, y))
        y += 18

    y += 8
    # Status
    pygame.draw.line(panel, PANEL_BORDER, (15, y), (PANEL_W - 15, y), 1)
    y += 8
    statuses = [
        f"Speed: {current_fps} FPS",
        f"Training: {'ON' if arena.q_agent.training else 'OFF'}",
        f"Human: {'ON' if arena.human_mode else 'OFF'}",
        f"Heat map: {'ON' if show_heat_map else 'OFF'}",
        f"Q-table: {len(arena.q_agent.q_table)} entries",
    ]
    for s in statuses:
        txt = font_sm.render(s, True, LIGHT_GRAY)
        panel.blit(txt, (15, y))
        y += 17

    # Game over overlay
    if arena.game_over:
        y = HEIGHT - 55
        if arena.winner == 1:
            msg, col = "A* WINS!", BLUE
        elif arena.winner == 2:
            msg, col = "HYBRID WINS!", GREEN
        elif arena.winner == 3:
            msg, col = ("HUMAN" if arena.human_mode else "Q-LEARN") + " WINS!", RED
        else:
            msg, col = "TIE!", WHITE
        txt = font_lg.render(msg, True, col)
        panel.blit(txt, (PANEL_W//2 - txt.get_width()//2, y))
        txt2 = font_sm.render("Restarting...", True, LIGHT_GRAY)
        panel.blit(txt2, (PANEL_W//2 - txt2.get_width()//2, y + 28))

    screen.blit(panel, (GAME_W, 0))

# ======================== MAIN ========================
def main():
    global human_direction
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake AI Arena — A* vs Hybrid vs Q-Learning")
    clock = pygame.time.Clock()

    font_sm = pygame.font.SysFont("arial", 13)
    font_md = pygame.font.SysFont("arial", 16, bold=True)
    font_lg = pygame.font.SysFont("arial", 22, bold=True)

    arena = SnakeArena(use_q_learning=True)
    running = True
    current_fps = FPS
    show_heat_map = False
    frame = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_r:
                    arena.reset()
                if event.key == pygame.K_t:
                    arena.q_agent.training = not arena.q_agent.training
                if event.key == pygame.K_s:
                    arena.q_agent.save()
                if event.key == pygame.K_h:
                    arena.human_mode = not arena.human_mode
                if event.key == pygame.K_m:
                    show_heat_map = not show_heat_map
                if event.key == pygame.K_p:
                    arena.paused = not arena.paused
                if event.key == pygame.K_UP:
                    current_fps = min(60, current_fps + 5)
                if event.key == pygame.K_DOWN:
                    current_fps = max(1, current_fps - 5)

        keys = pygame.key.get_pressed()
        if arena.human_mode and arena.alive3:
            if keys[pygame.K_w]: human_direction = UP
            elif keys[pygame.K_s]: human_direction = DOWN
            elif keys[pygame.K_a]: human_direction = LEFT
            elif keys[pygame.K_d]: human_direction = RIGHT

        arena.update()
        draw_arena(screen, arena, show_heat_map, frame)
        draw_panel(screen, arena, font_sm, font_md, font_lg, current_fps, show_heat_map)

        pygame.display.flip()
        clock.tick(current_fps)
        frame += 1

    arena.save_csv()
    pygame.quit()

if __name__ == "__main__":
    main()
