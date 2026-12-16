"""Native Swift decision player. Run from this folder in a fresh Python process."""
import os
os.environ["SWIFT_BUILD"] = "1"
from bench import player,cpp,OUT


class Swift:
    """Uncapped unlimited Jacoby/beavers. Coordinates follow bgsage mover perspective."""

    def __init__(self,level="1ply",threads=1):
        if level not in ("1ply","2ply","3ply","4ply","truncated1","truncated2","truncated3","rollout"):
            raise ValueError(level)
        if threads<1 or str(OUT/"build") not in cpp.__file__:
            raise ValueError("Use the isolated extension and a positive thread count")
        self.bot = player("scoutE",level,threads)

    def choose_move(self,board,die1,die2,cube_value=1,cube_owner="centered"):
        """Return the chosen post-play board, or None on a forced pass."""
        if not 1<=die1<=6 or not 1<=die2<=6:
            raise ValueError("Invalid dice")
        moves = self.bot.checker_play(board,die1,die2,cube_value,cube_owner)
        return list(moves[0].board) if moves else None

    def cube_action(self,board,cube_value=1,cube_owner="centered"):
        """Return a CubeAssessment with should_double and should_take."""
        if cube_owner=="opponent":
            raise ValueError("The roller does not own the cube")
        return self.bot.cube_action(board,cube_value,cube_owner)


if __name__=="__main__":
    from bgsage import STARTING_BOARD
    engine = Swift()
    print("Opening 3-1",engine.choose_move(STARTING_BOARD,3,1))
