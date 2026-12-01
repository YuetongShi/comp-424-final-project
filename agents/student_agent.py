"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key)
from constants import *
import numpy as np
import time
# Constants
WIN = 10000
TIME_BUDGET = 1.3

# Wrapper/helper functions to ease implementation change for later
def legal_moves(board, reserves, player):
   return get_valid_moves(board, reserves, player)


def apply(board, reserves, player, move):
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r


def winner(board, last_mover):
    return check_winner(board, last_mover)
    
def other(player):
    return (2 if player == 1 else 1)


# ---- Evaluation Function ---- #
# TODO (Yuetong): estimate how good the position is for input player
# Returns a number, higher = better for player, from player's viewpoint
# Must stay well below WIN (see constants above) in absolute value. only called on non-terminal positions
# Ideas: open lines and threats, top-piece control, reserves, obstacle-aware

# The score according to piece size
storage = {}
SIZE_POINTS = {SMALL: 10, MEDIUM: 20, LARGE: 30}


def get_board_geometry(owners):
    # Get the index of the obstacle, enable quick search in O(1)
    obstacle_key = (0,0)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if owners[r][c] == OBSTACLE:
                obstacle_key = (r, c)
                break

    if obstacle_key in storage:
        return storage[obstacle_key]

    # Collect valid lines, considering the position of the obstacle, rows and columns
    valid_lines = []
    for i in range(BOARD_SIZE):
        row = [(i, j) for j in range(BOARD_SIZE)]
        if all(owners[r][c] != OBSTACLE for r, c in row):
            valid_lines.append(row)
        col = [(j, i) for j in range(BOARD_SIZE)]
        if all(owners[r][c] != OBSTACLE for r, c in col):
            valid_lines.append(col)

    # The diagonals
    diag1 = [(i, i) for i in range(BOARD_SIZE)]
    if all(owners[r][c] != OBSTACLE for r, c in diag1):
        valid_lines.append(diag1)
    diag2 = [(i, BOARD_SIZE - 1 - i) for i in range(BOARD_SIZE)]
    if all(owners[r][c] != OBSTACLE for r, c in diag2):
        valid_lines.append(diag2)

    # store static position score (line_counts * 7 + center_bonus)
    center_bonus = (
        (3, 0, 0, 3),
        (0, 5, 5, 0),
        (0, 5, 5, 0),
        (3, 0, 0, 3),
    )
    line_weight = 7
    pos_weights = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for line in valid_lines:
        for i, j in line:
            pos_weights[i][j] += line_weight

    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            pos_weights[i][j] += center_bonus[i][j]

    storage[obstacle_key] = (valid_lines, pos_weights)
    return valid_lines, pos_weights


def evaluate(board, reserves, player):
    opponent = other(player)
    owners, sizes = top_view(board)

    owners_list = owners.tolist()
    sizes_list = sizes.tolist()
    valid_lines, pos_weights = get_board_geometry(owners_list)

    score = 0
    size_pts = SIZE_POINTS

    # Calculate score in terms of piece size and position
    for i in range(BOARD_SIZE):
        row_o = owners_list[i]
        row_s = sizes_list[i]
        row_w = pos_weights[i]
        for j in range(BOARD_SIZE):
            owner = row_o[j]
            if owner == player:
                score += size_pts[row_s[j]] + row_w[j]
            elif owner == opponent:
                score -= size_pts[row_s[j]] + row_w[j]

    my_3, my_2 = 0, 0
    opp_3 = 0
    for line in valid_lines:
        p_count = 0
        o_count = 0
        p_blocked_by_large = False
        o_blocked_by_large = False
        for r, c in line:
            owner = owners_list[r][c]
            if owner == player:
                p_count += 1
                if sizes_list[r][c] == LARGE:
                    o_blocked_by_large = True
            elif owner == opponent:
                o_count += 1
                if sizes_list[r][c] == LARGE:
                    p_blocked_by_large = True

        # Still be able to win at current line
        if not p_blocked_by_large:
            if p_count == 3:
                my_3 += 1
            elif p_count == 2:
                my_2 += 1

        # Opponent is still able to win
        if not o_blocked_by_large:
            if o_count == 3:
                opp_3 += 1

    # 1. Opponent has three pieces in a line, -8000 penalty, highest!
    if opp_3 >= 1:
        score -= 8000

    # 2. Three pieces in a line, +4000 bonus for single, +6500 bonus for double
    if my_3 >= 2:
        score += 6500
    elif my_3 == 1:
        score += 4000

    # Two pieces in a line, +300 bonus
    if my_2 >= 2:
        score += 600
    elif my_2 == 1:
        score += 300

    # make sure it is always less than 10000
    if score > 9000:
        return 9000
    if score < -9000:
        return -9000
    return score
 
# ---- Search functions for agent implementation ---- #
class TimeUp(Exception):
    pass

# Transpoition Table
trans_table = {}

# primary search algorithm
def ab_negamax(alpha, beta, depth, state, player, ply, ply_from_root, deadline):
    board = state[0]
    reserves = state[1]
    
    if (time.perf_counter() >= deadline):
        raise TimeUp
    
    # ---- intiial checks before move evaluation ----
    result_of_last_move = check_winner(board, other(player))
    if result_of_last_move == player: return WIN - ply_from_root
    elif result_of_last_move == other(player): return -WIN + ply_from_root
    if ply >= MAX_PLIES: return 0
    
    if depth == 0: return evaluate(board, reserves, player)
    
    moves = legal_moves(board, reserves, player)
    if len(moves) == 0:
        return -WIN + ply_from_root
    
    key = state_key(board, reserves, player)
    table_move = trans_table.get(key)
    if table_move is not None and table_move in moves:
        moves.remove(table_move)
        moves.insert(0, table_move)
        
    score, best_move = float("-inf"), None
    # ---- search ----
    for move in moves:
        child = apply(board, reserves, player, move)
        move_val = -ab_negamax(-beta, -alpha, depth - 1, child, other(player), ply + 1, ply_from_root + 1, deadline)
        if move_val > score:
            score, best_move = move_val, move
        alpha = max(score, alpha)
        
        if alpha >= beta:
            break
    
    trans_table[key] = best_move
    return score

# supporting function for search algorithm to both optimize move decision and return the most favourable move
def move_search(depth, board, reserves, me, ply, deadline, root_scores):
    moves = legal_moves(board, reserves, me)
    moves_sorted = sorted(moves, key = lambda move : root_scores.get(move, float('-inf')), reverse=True)
    
    
    new_scores = {}    
    best_move, best_score = None, float("-inf")
    
    for move in moves_sorted:
        child = apply(board, reserves, me, move)
        score = -ab_negamax(-float("inf"), -best_score, depth - 1, child, other(me), ply + 1, 1, deadline)
        new_scores[move] = score
        if score > best_score:
            best_move, best_score = move, score
    
    return best_move, best_score, new_scores

    
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0 # number of times that step() is called

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        ply = 2 * self.calls + player - 1
        self.calls += 1
        start = time.perf_counter()
        deadline = start + TIME_BUDGET
        best_move = random_move(board, reserves, player)
        root_scores = {}
        depth = 1
        
        # use as much time as possible to see as far as possible
        trans_table.clear()
        while True:
            try:
                move, score, root_scores = move_search(depth, board, reserves, player, ply, deadline, root_scores)
            except TimeUp:
                break
            best_move = move
            if abs(score) >= WIN - 100: break
            if depth > 100 - ply: break
            depth += 1
        
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return best_move
