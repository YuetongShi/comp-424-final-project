import math
import time
import numpy as np

import constants
from agents.agent import Agent
from store import register_agent
from helpers import (
    LINES,
    check_winner,
    copy_state,
    execute_move,
    get_valid_moves,
    top_view,
)

WIN_SCORE = 100_000.0


class _SearchTimeout(Exception):
    """Raised internally when the per-move time budget is reached."""


#reused decorator pattern and many starters, based very similarly to greedy_agent, but implmeneted
# with mini maxing ab pruning algorithm, trying to mimic what testing internally would be to better our student ai's time
@register_agent("standin_ab")
class StandInAlphaBetaAgent(Agent):
    def __init__(self, max_depth: int = 2, time_margin: float = 0.5):
        super().__init__()
        self.name = "StandInAlphaBeta"
        self.max_depth = max_depth
        self.time_margin = time_margin
        self.rng = np.random.default_rng()

    def step(self, board, reserves, player, opponent):
        deadline = time.perf_counter() + constants.STEP_TIME_LIMIT - self.time_margin
        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0]
        self.rng.shuffle(moves)
        try:
            _, chosen = self._max_value(
                board,
                reserves,
                depth=self.max_depth,
                alpha=-math.inf,
                beta=math.inf,
                root_player=player,
                opponent=opponent,
                deadline=deadline,
                moves_override=moves,
            )
            if chosen is not None:
                best_move = chosen
        except _SearchTimeout:
            pass
        return best_move

    def _max_value(
        self,
        board,
        reserves,
        depth,
        alpha,
        beta,
        root_player,
        opponent,
        deadline,
        moves_override=None,
    ):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout()

        moves = (
            moves_override
            if moves_override is not None
            else get_valid_moves(board, reserves, root_player)
        )
        if not moves:
            return 0.0, None

        best_val = -math.inf
        best_move = moves[0]

        for mv in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, root_player, mv)

            winner = check_winner(b, root_player)
            if winner == root_player:
                val = WIN_SCORE + depth
            elif winner == opponent:
                val = -WIN_SCORE - depth
            elif depth <= 1:
                val = self._evaluate(b, root_player, opponent)
            else:
                val, _ = self._min_value(
                    b, r, depth - 1, alpha, beta, root_player, opponent, deadline
                )

            if val > best_val:
                best_val = val
                best_move = mv

            alpha = max(alpha, best_val)
            if alpha >= beta:
                break

        return best_val, best_move

    def _min_value(
        self, board, reserves, depth, alpha, beta, root_player, opponent, deadline
    ):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout()

        moves = get_valid_moves(board, reserves, opponent)
        if not moves:
            return 0.0, None

        best_val = math.inf
        best_move = moves[0]

        for mv in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, opponent, mv)

            winner = check_winner(b, opponent)
            if winner == root_player:
                val = WIN_SCORE + depth
            elif winner == opponent:
                val = -WIN_SCORE - depth
            elif depth <= 1:
                val = self._evaluate(b, root_player, opponent)
            else:
                val, _ = self._max_value(
                    b, r, depth - 1, alpha, beta, root_player, opponent, deadline
                )

            if val < best_val:
                best_val = val
                best_move = mv

            beta = min(beta, best_val)
            if beta <= alpha:
                break

        return best_val, best_move

    def _evaluate(self, board, root_player, opponent) -> float:
        owners, sizes = top_view(board)
        score = 0.0

        for line in LINES[constants.WIN_LENGTH]:
            my_cnt = 0
            opp_cnt = 0
            blocked = False
            for r, c in line:
                cell_owner = owners[r, c]
                if cell_owner == constants.OBSTACLE:
                    blocked = True
                    break
                elif cell_owner == root_player:
                    my_cnt += 1
                elif cell_owner == opponent:
                    opp_cnt += 1

            if blocked:
                continue
            if opp_cnt == 0 and my_cnt > 0:
                score += 10.0**my_cnt
            elif my_cnt == 0 and opp_cnt > 0:
                score -= 10.0**opp_cnt

        my_top = (owners == root_player)
        opp_top = (owners == opponent)
        score += float(np.sum(sizes[my_top] + 1) - np.sum(sizes[opp_top] + 1))
        return score