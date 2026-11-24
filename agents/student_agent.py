"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
# Constants
WIN = 10000

# Wrapper/helper functions to ease implementation change for later
def legal_moves(board, reserves, p):
   return get_valid_moves(board, reserves, p)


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
def evaluate(board, reserves, player):
    opponent = other(player)
    size_points = {SMALL: 10, MEDIUM: 20, LARGE: 30}

    owners, sizes = top_view(board)
    score = 0

    # Collect valid lines, considering the position of the obstacle, rows and columns
    valid_lines = []
    for i in range(BOARD_SIZE):
        row = [(i, j) for j in range(BOARD_SIZE)]
        if all(owners[r, c] != OBSTACLE for r, c in row):
            valid_lines.append(row)
        col = [(j, i) for j in range(BOARD_SIZE)]
        if all(owners[r, c] != OBSTACLE for r, c in col):
            valid_lines.append(col)

    # The diagonals
    diag1 = [(i, i) for i in range(BOARD_SIZE)]
    if all(owners[r, c] != OBSTACLE for r, c in diag1):
        valid_lines.append(diag1)
    diag2 = [(i, BOARD_SIZE - 1 - i) for i in range(BOARD_SIZE)]
    if all(owners[r, c] != OBSTACLE for r, c in diag2):
        valid_lines.append(diag2)

    # Calculate the number of winning lines for each square
    line_counts = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=int)
    for line in valid_lines:
        for i, j in line:
            line_counts[i, j] += 1  # Add 1 to the number of available lines

    # Give a bonus score for a good position: 5 points for center, 3 for corner, 0 for edges
    # Bonus amount adjustable towards result
    center_bonus = np.array([
        [3, 0, 0, 3],
        [0, 5, 5, 0],
        [0, 5, 5, 0],
        [3, 0, 0, 3]
    ])

    # Score bonus per available line to win: 7 per line (adjustable according to result)
    line_weight = 7

    # Calculate score in terms of piece size
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if owners[i, j] == player:
                # The score for the position
                pos_score = line_counts[i, j] * line_weight + center_bonus[i, j]
                # Position score + Piece score
                score += size_points[sizes[i, j]] + pos_score
            elif owners[i, j] == opponent:
                pos_score = line_counts[i, j] * line_weight + center_bonus[i, j]
                score -= size_points[sizes[i, j]] + pos_score

    my_3, my_2 = 0, 0
    opp_3 = 0

    for line in valid_lines:
        p_count = 0
        o_count = 0
        p_blocked_by_large = False
        o_blocked_by_large = False

        for r, c in line:
            if owners[r, c] == player:
                p_count += 1
                if sizes[r, c] == LARGE:
                    o_blocked_by_large = True
            elif owners[r, c] == opponent:
                o_count += 1
                if sizes[r, c] == LARGE:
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

    # 2. Three pieces in a line, +4000 bonus for single, +6000 bonus for double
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
    return int(np.clip(score, -9000, 9000))
 
# ---- Search functions for agent implementation ---- #

# ---- mini-max ---- # 
def choose_move(board, reserves, me, ply, depth=2,):
    best = None
    
    for move in legal_moves(board, reserves, me):
        child_board, child_reserves = apply(board, reserves, me, move)
        score = minimax((child_board, child_reserves), other(me), me, depth - 1, ply + 1, 1)
        if best is None or score > best[1]:
            best = (move, score)
    
    return best[0]
        
        
        
def minimax(state, to_move, me, depth, ply, ply_from_root):
    board = state[0]
    reserves = state[1]
    
    last_mover = other(to_move)
    res = winner(board, last_mover)
    
    if res == me: return WIN - ply_from_root
    if res == other(me): return -WIN + ply_from_root
    if ply >= 100: return 0
    
    if depth == 0:
        return evaluate(board, reserves, me)
    
    moves = legal_moves(board, reserves, to_move)
    if len(moves) == 0:
        return (-WIN if to_move == me else WIN)
    
    if to_move == me:
        best = float("-inf")
        for move in moves:
            best = max(best, minimax(apply(board, reserves, to_move, move), other(to_move), me, depth - 1, ply + 1, ply_from_root + 1))
        return best
    else:
        best = float("inf")
        for move in moves:
            best = min(best, minimax(apply(board, reserves, to_move, move), other(to_move), me, depth - 1, ply + 1, ply_from_root + 1))
        return best

# ---- Alpha-Beta Pruning ---- #
def ab_choose_move(board, reserves, me, ply, depth=2,):
    best = None
    
    for move in legal_moves(board, reserves, me):
        child_board, child_reserves = apply(board, reserves, me, move)
        score = ab_minimax((child_board, child_reserves), best[1] if (best) else float("-inf"), float("inf"), other(me), me, depth - 1, ply + 1, 1)
        if best is None or score > best[1]:
            best = (move, score)
    
    return best[0]

def ab_minimax(state, alpha, beta, to_move, me, depth, ply, ply_from_root):
    board = state[0]
    reserves = state[1]
    
    last_mover = other(to_move)
    res = winner(board, last_mover)
    
    if res == me: return WIN - ply_from_root
    if res == other(me): return -WIN + ply_from_root
    if ply >= 100: return 0
    
    if depth == 0:
        return evaluate(board, reserves, me)
    
    moves = legal_moves(board, reserves, to_move)
    if len(moves) == 0:
        return (-WIN if to_move == me else WIN)
    
    if to_move == me:
        best = float("-inf")
        for move in moves:
            evaluation = ab_minimax(apply(board, reserves, to_move, move), alpha, beta, other(to_move), me, depth - 1, ply + 1, ply_from_root + 1)
            best = max(best, evaluation)
            alpha = max(alpha, evaluation)
            if beta <= alpha:
                break
        return best
    else:
        best = float("inf")
        for move in moves:
            evaluation = ab_minimax(apply(board, reserves, to_move, move), alpha, beta, other(to_move), me, depth - 1, ply + 1, ply_from_root + 1)
            best = min(best, evaluation)
            beta = min(beta, evaluation)
            if beta <= alpha:
                break
        return best


# ---- Iterative helper functions ---- #
class TimeUp(Exception):
    pass

def ab_search(state, alpha, beta, to_move, me, depth, ply, ply_from_root, deadline, node_count):
    board = state[0]
    reserves = state[1]
    
    if (node_count[0] % 256 == 0 and time.perf_counter() >= deadline):
        raise TimeUp
    
    last_mover = other(to_move)
    res = winner(board, last_mover)
    
    if res == me: return WIN - ply_from_root
    if res == other(me): return -WIN + ply_from_root
    if ply >= 100: return 0
    
    if depth == 0:
        return evaluate(board, reserves, me)
    
    moves = legal_moves(board, reserves, to_move)
    if len(moves) == 0:
        return (-WIN if to_move == me else WIN)
    
    if to_move == me:
        best = float("-inf")
        for move in moves:
            node_count[0] += 1
            evaluation = ab_search(apply(board, reserves, to_move, move), alpha, beta, other(to_move), me, depth - 1, ply + 1, ply_from_root + 1, deadline, node_count)
            best = max(best, evaluation)
            alpha = max(alpha, evaluation)
            if beta <= alpha:
                break
        return best
    else:
        best = float("inf")
        for move in moves:
            node_count[0] += 1
            evaluation = ab_search(apply(board, reserves, to_move, move), alpha, beta, other(to_move), me, depth - 1, ply + 1, ply_from_root + 1, deadline, node_count)
            best = min(best, evaluation)
            beta = min(beta, evaluation)
            if beta <= alpha:
                break
        return best


def root_search(board, reserves, me, ply, depth, deadline, prev_best, node_count):
    moves = legal_moves(board, reserves, me)
    if (prev_best in moves):
        moves.remove(prev_best)
        moves.insert(0, prev_best)
    best_move, best_score = None, float('-inf')
    
    for move in moves:
        child = apply(board, reserves, me, move)
        score = ab_search(child, best_score, float('inf'), other(me), me, depth - 1, ply + 1, 1, deadline, node_count)
        if score > best_score:
            best_move, best_score = move, score
            
    return best_move, best_score
    
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0
        self.nodes = [0]

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        ply = 2 * self.calls + player - 1
        self.calls += 1
        start = time.perf_counter()
        deadline = start + 1.3
        best_move = random_move(board, reserves, player)
        prev_best = None
        depth = 1
        while (True):
            try:
                move, score = root_search(board, reserves, player, ply, depth, deadline, prev_best, self.nodes)
            except TimeUp:
                break
            best_move = move
            prev_best = move
            if abs(score) >= WIN - 100: break
            if depth > 100 - ply: break
            depth += 1
        
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return best_move
