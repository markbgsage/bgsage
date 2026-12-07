"""Render the two largest rollout-probability Janowski envelope misses."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "logs" / "cube_vig"
CARDS = {
    "special/massive backgame/9a4d162d2f19dd7c1e7f6a08572b1cfc/checker/f1afe96772d4d2ee":
        ("Massive backgame", "Largest held-out gap", "heldout_massive_backgame.png"),
    "special/snake/5b0f0231de90bf7b6058751808fe1eba/checker/a64ddda716662b4d":
        ("Snake", "Largest full-corpus gap · training position", "full_corpus_snake.png"),
}
INK = "#192e32"
SUB = "#465c5c"
TEAL = "#006d65"
FRAME = "#4e453e"


def text(ax, x, y, s, **kwargs):
    kwargs.setdefault("color", INK)
    return ax.text(x, y, s, **kwargs)


def disc(ax, x, y, white, count=0):
    fill, edge = ("#faf7e9","#534e44") if white else ("#263536","#182427")
    ax.add_patch(Circle((x,y), .42, fc=fill, ec=edge, lw=1.25, zorder=5))
    ax.add_patch(Circle((x,y), .327, fill=False, ec="#d5cdbb" if white else "#5b6865",
                        lw=.65, zorder=6))
    if count:
        text(ax,x,y,str(count),ha="center",va="center",fontsize=12,weight="bold",
             color=INK if white else "white",zorder=8)


def board(ax, b):
    ax.set_xlim(-.12,13.12)
    ax.set_ylim(-.82,9.78)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0,0),13,9,facecolor=FRAME,edgecolor=FRAME,lw=1))
    for left in (.12,6.98):
        ax.add_patch(Rectangle((left,.12),5.90,8.76,fc="#e2d5bd",ec="none"))
    for p in range(1,25):
        top = p>=13
        col = p-13 if top else 12-p
        x = (.12 if col<6 else .98) + (col+.5)*.984
        base = 8.88 if top else .12
        s = -1 if top else 1
        tip = base + s*3.86
        ax.add_patch(Polygon([(x-.47,base),(x+.47,base),(x,tip)],
                     fc="#987053" if p%2 else "#c4a47c",ec="none"))
        text(ax,x,9.33 if top else -.41,str(p),ha="center",va="center",
             fontsize=10,color=SUB)
        n = abs(b[p])
        for j in range(min(n,5)):
            disc(ax,x,base+s*(.46+j*.735),b[p]>0,n if n>5 and j==4 else 0)
    ax.add_patch(FancyBboxPatch((6.13,4.14),.74,.74,boxstyle="round,pad=0.04,rounding_size=0.10",
                 facecolor="#f6eee0",edgecolor="#272621",lw=1.1,zorder=7))
    text(ax,6.50,4.50,"1",ha="center",va="center",fontsize=14,weight="bold",zorder=8)
    if b[0]:
        disc(ax,6.50,6.55,False,b[0] if b[0]>1 else 0)
    if b[25]:
        disc(ax,6.50,2.45,True,b[25] if b[25]>1 else 0)


def draw(row, dead, live, output):
    title, subtitle, filename = CARDS[row["id"]]
    assert row["kind"]=="checker" and row["perspective"]=="post_move"
    assert row["owner"]=="centered" and row["cube_value"]==1 and row["jacoby"] and row["beaver"]
    assert row["away1"]==row["away2"]==0
    b=row["board"]
    off_w=15-b[25]-sum(max(k,0) for k in b[1:25])
    off_b=15-b[0]-sum(max(-k,0) for k in b[1:25])
    cf,cl=row["target_cf"],row["target_cl"]
    p,gw,bgw,gl,bgl=row["rollout_probs"]
    fig=plt.figure(figsize=(12.8,6.45),facecolor="#fffdf8")
    fig.text(.035,.92,title,fontsize=25,weight="bold",color=INK)
    fig.text(.035,.866,subtitle,fontsize=12,color=SUB)
    fig.text(.965,.926,"Black on roll  ·  Centered cube 1",ha="right",
             fontsize=14,color=INK,weight="bold")
    fig.text(.965,.87,"Unlimited  ·  Jacoby and beavers",ha="right",fontsize=11,color=SUB)
    ax=fig.add_axes((.029,.112,.594,.72))
    board(ax,b)
    fig.text(.04,.092,"White moves 24 → 1",fontsize=10.5,color=INK)
    fig.text(.04,.047,f"Bar   White {b[25]}   Black {b[0]}       Off   White {off_w}   Black {off_b}",
             fontsize=10.3,color=SUB)
    details=fig.add_axes((.644,.055,.322,.76))
    details.set_xlim(0,1); details.set_ylim(0,1); details.axis("off")
    text(details,0,.95,"Rollout probabilities",fontsize=15,weight="bold")
    for i,label in enumerate(("Win","Gammon¹","Backgammon")):
        text(details,(.42,.68,1)[i],.875,label,ha="right",fontsize=10,color=SUB)
    for y,color,vals in ((.80,"White",(p,gw,bgw)),(.73,"Black",(1-p,gl,bgl))):
        text(details,0,y,color,fontsize=11.5,weight="bold")
        for x,val in zip((.42,.68,1),vals):
            text(details,x,y,f"{100*val:.2f}%",ha="right",fontsize=11)
    details.axhline(.69,color="#d3cdc0",lw=.8)
    text(details,0,.617,"White equity",fontsize=15,weight="bold")
    for y,label,v in ((.542,"Cubeless",cl),(.475,"Cubeful",cf),(.408,"Cube vig",cf-cl)):
        text(details,0,y,label,fontsize=11.5)
        text(details,1,y,f"{v:+.4f}",ha="right",fontsize=12,weight="bold" if label=="Cube vig" else "normal")
    details.axhline(.368,color="#d3cdc0",lw=.8)
    text(details,0,.298,"Janowski endpoints",fontsize=13.5,weight="bold")
    text(details,0,.234,f"Dead   {dead:+.4f}       Live   {live:+.4f}",fontsize=11.5)
    text(details,0,.155,"Above upper endpoint",fontsize=11.5,color=TEAL,weight="bold")
    text(details,1,.155,f"{cf-max(dead,live):+.4f}",fontsize=15,weight="bold",ha="right",color=TEAL)
    text(details,0,.065,"¹ Gammon includes backgammon.",fontsize=9,color=SUB)
    text(details,0,.012,f"{row['n_trials']:,} trials · endpoints use rollout probabilities",fontsize=9,color=SUB)
    fig.savefig(output/filename,dpi=160,facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    with np.load(args.run/"features.npz") as z:
        ids=z["row_ids"]; dead=z["oracle_dead"]; live=z["oracle_live"]
    seen=set()
    with (args.run/"dataset.jsonl").open(encoding="utf-8-sig") as stream:
        for i,line in enumerate(stream):
            if ids[i] not in CARDS:
                continue
            row=json.loads(line)
            assert ids[i]==row["id"]
            assert row["target_cf"] > max(dead[i], live[i])
            draw(row,dead[i],live[i],args.output)
            seen.add(row["id"])
    assert seen==set(CARDS)


if __name__=="__main__":
    main()

