"""Standard money game, isolated Swift and S13 policies, stock H2H luck scorer."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import process_time
from types import SimpleNamespace

os.environ["SWIFT_BUILD"] = "1"
from bench import player,cpp
from bgsage import h2h
from bgsage.board import possible_moves, STARTING_BOARD


def choose(bot,board,dice,context):
    if dice:
        legal = possible_moves(board,*dice)
        if len(legal)==1:
            return legal[0]
        return list(bot.checker_play(board,*dice,**context)[0].board)
    r = bot.cube_action(board,**context)
    return [bool(r.should_double),bool(r.should_take)]


def serve(level,threads):
    swift = player("scoutE",level,threads)._analyzer
    if os.environ.get("SWIFT_RO")!="6":
        raise RuntimeError("Missing Swift rollout filter")
    for request in sys.stdin:
        print(json.dumps(choose(swift,*json.loads(request))),flush=True)


class Policy:
    def __init__(self,bot=None,worker=None):
        self.bot = bot
        self.worker = worker
        self.checkers = self.cubes = 0

    def request(self,board,dice,ctx):
        if self.worker is None:
            return choose(self.bot,board,dice,ctx)
        print(json.dumps([board,dice,ctx]),file=self.worker.stdin,flush=True)
        return json.loads(self.worker.stdout.readline())

    def checker_play(self,board,d1,d2,**ctx):
        self.checkers += 1
        move = self.request(board,[d1,d2],ctx)
        return SimpleNamespace(moves=[SimpleNamespace(board=move)])

    def cube_action(self,board,**ctx):
        self.cubes += 1
        offer,take = self.request(board,None,ctx)
        return SimpleNamespace(should_double=offer,should_take=take)


class Runner(h2h._GameRunner):
    def __init__(self,players):
        self.players = players
        self.config = h2h._game_config()
        self.scorer = h2h._LuckScorer(player("S13","2ply",1)._analyzer,self.config)
        self.beta = 1.
        self.cpu_clock = process_time


def run(seeds,level="truncated3",probe=False):
    if level not in ("truncated3","3ply"):
        raise ValueError("Unsupported comparison")
    threads = int(os.environ["BGBOT_MULTIPLY_THREADS"])
    stock = Policy(bot=player("S13",level,threads)._analyzer)
    if "SWIFT_DIR" in os.environ:
        raise RuntimeError("S13 configuration leaked")
    with subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--serve",level,str(threads)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
        try:
            swift = Policy(worker=child)
            # All signed quantities are from Swift's perspective.
            runner = Runner((swift,stock))
            if probe:
                ctx = dict(cube_value=1,cube_owner="centered",jacoby=True,beaver=False,max_cube_value=1024)
                board = list(STARTING_BOARD)
                for policy in (swift,stock):
                    after = policy.checker_play(board,3,1,**ctx).moves[0].board
                    if after not in possible_moves(board,3,1):
                        raise ValueError("Illegal opening")
                    policy.cube_action(h2h.flip_board(after),**ctx)
                runner.scorer._opening_table()
            games = []
            for seed in seeds:
                for p in runner.players:
                    p.cubes = p.checkers = 0
                game = runner.play(seed)
                # The parent process CPU clock excludes the other policy.
                for key in ("play_cpu_seconds","luck_cpu_seconds"):
                    del game[key]
                game["calls"] = [[p.checkers,p.cubes] for p in runner.players]
                games.append(game)
        finally:
            child.stdin.close()
            child.wait()
    if child.returncode:
        raise RuntimeError("Swift process failed")
    return dict(games=games,threads=threads,level=level,vnni=bool(stock.bot.engine.uses_avx_vnni))


if __name__=="__main__":
    if sys.argv[1:2]==["--serve"]:
        serve(sys.argv[2],int(sys.argv[3]))
    else:
        print(json.dumps(run(**json.load(sys.stdin)),allow_nan=False))
