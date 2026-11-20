"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        valid_moves = get_valid_moves(board, reserves, player)
        if not valid_moves:
            # IMPORTANT!!!! Change before submission, only for identification
            raise ValueError("No valid moves available.")

        # Initialization
        size_points = {SMALL: 10, MEDIUM: 20, LARGE: 30}
        best_move = valid_moves[0]
        best_score = -float("inf")

        for move in valid_moves:
            next_board, next_reserves = copy_state(board, reserves) # used as the state after a move
            execute_move(next_board, next_reserves, player, move)

            winner = check_winner(next_board, player)
            # Case: Losing step - skip
            if winner == opponent:
                continue
            # Case: One move towards win - go directly
            elif winner == player:
                return move

            # Otherwise, calculate score and compare
            owners, sizes = top_view(next_board)
            score = 0
            # i for row and j for column
            for i in range(BOARD_SIZE):
                for j in range(BOARD_SIZE):
                    if owners[i, j] == player:
                        score += size_points[sizes[i, j]]
                    elif owners[i, j] == opponent:
                        score -= size_points[sizes[i, j]]

            # Update when a higher score is found
            if score > best_score:
                best_score = score
                best_move = move
        return best_move