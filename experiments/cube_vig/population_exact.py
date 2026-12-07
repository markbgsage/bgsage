"""Prove the next roll settles at a fixed award, before estimating cube vig."""
from features import native


def forced_settlement(board, owner, jacoby):
    """Every legal checker play for every roll must end the game at one award."""
    if board[25] or any(v>0 for v in board[7:25]) or sum(max(v,0) for v in board[1:25])>2:
        return None  # At most two men can leave the board on a non-double.
    payout=None
    for d1 in range(1,7):
        for d2 in range(1,d1+1):
            moves=native.possible_moves(board,d1,d2)
            if not moves:
                return None
            for b in moves:
                result=native.check_game_over(b)
                if not result or (payout is not None and result!=payout):
                    return None
                payout=result
    if payout is None:
        return None
    # Finishing on the roller's own checker play entails a win. A double can
    # earn at most one when the opponent passes and cannot improve on ND.
    assert payout>0
    nd=1 if owner=="centered" and jacoby else payout
    return dict(cl=payout,nd=nd,dt=2*payout,cf=nd,vig=nd-payout)
