"""Choose a two-ply temporal ensemble coefficient on separate development games."""
import os
import numpy as np
os.environ["SWIFT_BUILD"] = "1"
from bench import Player,money


class Blend(money.SageBot):
    def __init__(self,shallow,search,weight=.35,cube_weight=.50):
        self.s,self.d = shallow,search
        self.w = weight
        self.cw = cube_weight
        self._analyzer = search._analyzer
        self.eval_level = search.eval_level

    def checker_play(self,*args):
        lo = {tuple(m.board):m.equity for m in self.s.checker_play(*args)}
        hi = self.d.checker_play(*args)
        return sorted(hi,key=lambda m: self.w*lo[tuple(m.board)]+(1-self.w)*m.equity,reverse=True)

    def cube_action(self,*args):
        b,v,o = args
        s,d = [a._analyzer.cube_action(b,cube_value=v,cube_owner=o,jacoby=True,beaver=True)
               for a in (self.s,self.d)]
        nd = self.cw*s.equity_nd+(1-self.cw)*d.equity_nd
        dt = self.cw*s.equity_dt+(1-self.cw)*d.equity_dt
        return money.CubeAssessment(min(1.,dt)>nd,dt<=1.)


def tune():
    from paths import DATA
    from fresh import games
    s,d = Player("scoutC","1ply",1),Player("scoutC","2ply",1)
    s.pick = False
    grid = np.arange(-.1,.61,.05)
    loss = np.zeros((len(grid),2))
    count = np.zeros(2)
    for row in games():
        b,v,o = row["board"],row["cube_value"],row["cube_owner"]
        if row["kind"]=="checker":
            a = [p.checker_play(b,*row["dice"],v,o) for p in (s,d)]
            lo = {tuple(m.board):m.equity for m in a[0]}
            ref = {tuple(m["board"]):m["equity"] for m in row["moves"]}
            x,y,t = np.array([(lo[tuple(m.board)],m.equity,ref[tuple(m.board)]) for m in a[1]]).T
            idx = (grid[:,None]*(x-y)+y).argmax(1)
            loss[:,0]+=t.max()-t[idx]
            count[0]+=1
        else:
            from cube import losses
            a,c = [p._analyzer.cube_action(b,cube_value=v,cube_owner=o,jacoby=True,beaver=True) for p in (s,d)]
            x = np.array([a.equity_nd,a.equity_dt])
            y = np.array([c.equity_nd,c.equity_dt])
            ref = np.array([row.get(k,False) for k in ("equity_nd","equity_dt","equity_dp","has_double","has_take")])
            loss[:,1]+=losses(grid[:,None]*(x-y)+y,np.tile(ref,(len(grid),1)))
            count[1]+=ref[3:].sum()
    print(count,np.column_stack([grid,500*loss/count,500*loss.sum(1)/count.sum()]))


if __name__=="__main__":
    tune()
