"""
AI in Computer Games - Snake Agent using A* Pathfinding
Group Project - Application/System Report

This program implements:
1. A classic Snake game on a grid
2. An A* search agent that finds the shortest path from the snake's head to the food
3. A safety fallback strategy: if A* path is unsafe (leads to a dead-end),
   the agent follows its own tail to survive (basic Hamiltonian-cycle-like behavior)

Run with: python snake_astar.py
Requires: pygame  (pip install pygame)
"""

import pygame
import random
import heapq

# ---------------------------- CONFIG ----------------------------
GRID_WIDTH = 20
GRID_HEIGHT = 20
CELL_SIZE = 25
FPS = 10

WIDTH = GRID_WIDTH * CELL_SIZE
HEIGHT = GRID_HEIGHT * CELL_SIZE

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 200, 0)
DARK_GREEN = (0, 120, 0)
RED = (220, 20, 60)
GRAY = (40, 40, 40)

UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)


# ---------------------------- A* SEARCH ----------------------------
def heuristic(a, b):
    """Manhattan distance heuristic."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def a_star(start, goal, obstacles, grid_w, grid_h):
    """
    A* search on a grid.
    start, goal: (x, y) tuples
    obstacles: set of (x, y) cells that cannot be entered (snake body)
    Returns: list of (x, y) positions from start to goal (excluding start),
             or None if no path exists.
    """
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path

        if current in visited:
            continue
        visited.add(current)

        for dx, dy in [UP, DOWN, LEFT, RIGHT]:
            neighbor = (current[0] + dx, current[1] + dy)

            if not (0 <= neighbor[0] < grid_w and 0 <= neighbor[1] < grid_h):
                continue
            if neighbor in obstacles:
                continue
            if neighbor in visited:
                continue

            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None  # no path found


# ---------------------------- SNAKE GAME ----------------------------
class SnakeGame:
    def __init__(self):
        self.grid_w = GRID_WIDTH
        self.grid_h = GRID_HEIGHT
        self.reset()

    def reset(self):
        start = (self.grid_w // 2, self.grid_h // 2)
        self.snake = [start, (start[0] - 1, start[1]), (start[0] - 2, start[1])]
        self.direction = RIGHT
        self.score = 0
        self.steps = 0
        self.spawn_food()
        self.game_over = False

    def spawn_food(self):
        while True:
            pos = (random.randint(0, self.grid_w - 1), random.randint(0, self.grid_h - 1))
            if pos not in self.snake:
                self.food = pos
                break

    def get_obstacles(self, exclude_tail=False):
        """Return set of cells occupied by the snake body (obstacles for A*)."""
        body = self.snake[:-1] if exclude_tail else self.snake
        return set(body)

    def choose_direction(self):
        """
        AI decision logic:
        1. Try A* path to food, avoiding the snake's body.
        2. If a path exists AND moving towards food keeps the snake 'safe'
           (i.e., there is still a path from the new head to the tail),
           follow the first step of that path.
        3. Otherwise, fall back to following the tail (survival mode):
           pick the move that maximizes distance/keeps the snake alive longest.
        """
        head = self.snake[0]
        tail = self.snake[-1]

        # Obstacles excluding the tail cell (tail will move away next step)
        obstacles = self.get_obstacles(exclude_tail=True)

        path_to_food = a_star(head, self.food, obstacles, self.grid_w, self.grid_h)

        if path_to_food:
            next_step = path_to_food[0]
            # Safety check: after moving to next_step, can the snake still
            # reach its own tail (i.e., avoid trapping itself)?
            if self.is_move_safe(next_step):
                return self.step_to_direction(head, next_step)

        # Fallback: survival mode - move towards the tail to avoid trapping
        return self.survival_move(head, obstacles)

    def is_move_safe(self, next_head):
        """
        Simulate moving the head to next_head and check if a path
        still exists from the new head to the (new) tail.
        This is a simple heuristic to avoid the snake trapping itself.
        """
        # Simulated new snake body after the move
        new_body = [next_head] + self.snake[:-1]
        new_tail = new_body[-1]
        obstacles = set(new_body[:-1])  # exclude tail (it will move away)

        path_to_tail = a_star(next_head, new_tail, obstacles, self.grid_w, self.grid_h)
        return path_to_tail is not None

    def survival_move(self, head, obstacles):
        """
        Fallback strategy: pick the safe neighboring cell that is
        farthest from the snake's own body (maximize open space),
        preferring the direction that follows the tail.
        """
        best_move = None
        best_score = -1

        for dx, dy in [UP, DOWN, LEFT, RIGHT]:
            neighbor = (head[0] + dx, head[1] + dy)
            if not (0 <= neighbor[0] < self.grid_w and 0 <= neighbor[1] < self.grid_h):
                continue
            if neighbor in obstacles:
                continue

            # Score by distance to tail (encourages following tail / open space)
            dist_to_tail = heuristic(neighbor, self.snake[-1])
            score = -dist_to_tail  # closer to tail = higher score

            if score > best_score:
                best_score = score
                best_move = neighbor

        if best_move is None:
            # No safe move - game will end
            return self.direction

        return self.step_to_direction(head, best_move)

    def step_to_direction(self, head, next_cell):
        dx = next_cell[0] - head[0]
        dy = next_cell[1] - head[1]
        return (dx, dy)

    def update(self):
        if self.game_over:
            return

        self.direction = self.choose_direction()
        head = self.snake[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])

        # Check collisions
        if not (0 <= new_head[0] < self.grid_w and 0 <= new_head[1] < self.grid_h):
            self.game_over = True
            return
        if new_head in self.snake:
            self.game_over = True
            return

        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score += 1
            self.spawn_food()
        else:
            self.snake.pop()

        self.steps += 1


# ---------------------------- RENDERING ----------------------------
def draw_grid(screen, game):
    screen.fill(BLACK)

    # grid lines
    for x in range(0, WIDTH, CELL_SIZE):
        pygame.draw.line(screen, GRAY, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, CELL_SIZE):
        pygame.draw.line(screen, GRAY, (0, y), (WIDTH, y))

    # snake
    for i, (x, y) in enumerate(game.snake):
        color = DARK_GREEN if i == 0 else GREEN
        rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(screen, color, rect)

    # food
    fx, fy = game.food
    rect = pygame.Rect(fx * CELL_SIZE, fy * CELL_SIZE, CELL_SIZE, CELL_SIZE)
    pygame.draw.rect(screen, RED, rect)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake AI - A* Pathfinding Agent")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 20)

    game = SnakeGame()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r and game.game_over:
                    game.reset()
                if event.key == pygame.K_ESCAPE:
                    running = False

        if not game.game_over:
            game.update()

        draw_grid(screen, game)

        # score text
        text = font.render(f"Score: {game.score}  Steps: {game.steps}", True, WHITE)
        screen.blit(text, (5, 5))

        if game.game_over:
            over_text = font.render("GAME OVER - Press R to restart", True, WHITE)
            screen.blit(over_text, (WIDTH // 2 - 140, HEIGHT // 2))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
