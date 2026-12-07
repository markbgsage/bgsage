"""Build one training observation per branch using only one-ply position information."""
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'artifacts/cube_vig_population_bounded_refresh'
FORECAST = HERE / 'artifacts_rule_transfer/forecasts'
RUN = ROOT / 'logs/cube_vig_match_fast'
os.environ.setdefault('BGSAGE_BUILD_DIR', str(ROOT / 'build'))
from features import native, OWNERS

FLIP = {'player':'opponent', 'opponent':'player', 'centered':'centered'}
NAMES = ['win','gammon_win','bg_win','gammon_loss','bg_loss','race','roller_pips','opponent_pips',
         'roller_bar','opponent_bar','roller_off','opponent_off','roller_hits','opponent_hits',
         'roller_back','opponent_back','centered','owned','roller_away_in_stakes','opponent_away_in_stakes',
         'winner_gammon','loser_gammon','winner_backgammon','loser_backgammon','winner_four','loser_four',
         'match_cl','reference_branch','static_reference','static_target','static_transfer',
         'pass_reference','pass_target','pass_transfer','reply_ref_dt','reply_target_dt']


def lines(path):
    with gzip.open(path, 'rt', encoding='utf8') as h:
        return [json.loads(line) for line in h]


@lru_cache(maxsize=None)
def payout(away1, away2, stake, prize):
    mwc = native.get_met_after(away1, away2, stake * abs(prize), prize > 0, False)
    return native.mwc2eq(mwc, away1, away2, stake, False)


@lru_cache(maxsize=None)
def stake_conversion(away1, away2, root):
    def in_root(eq):
        mwc = native.eq2mwc(eq, away1, away2, 2*root, False)
        return native.mwc2eq(mwc, away1, away2, root, False)
    offset = in_root(0.)
    return offset, in_root(1.) - offset


def prepare(split, extra=False):
    rows = lines(DATA/split/'draw.jsonl.gz')
    forecasts = lines(FORECAST/(split+'.jsonl.gz'))
    pmap = {p['id']:p for p in forecasts if p['scenario']=='money_on'}
    targets = [p for p in forecasts if p['scenario'].startswith('match_')]
    extra_path = RUN/(split+'_extra.jsonl.gz')
    if extra:
        if not extra_path.exists(): extra_path=HERE/'artifacts_match_fast'/extra_path.name
        targets = lines(extra_path)
    row_ids = {r['id']:i for i,r in enumerate(rows)}
    with np.load(DATA/split/'features/features.npz') as data:
        raw = data['bounded_probs'].tolist()
        board = data['board_inputs']
        small = data['small']
        x_values = data['cube_x']
    assert [p['id'] for p in pmap.values()] == list(row_ids)
    pairs, gold, metadata = [], [], []
    for target in targets:
        i = row_ids[target['id']]
        row = rows[i]
        base = pmap[row['id']]
        if extra:
            a,b = target['away1'],target['away2']
        else:
            a,b = map(int,target['scenario'].split('_')[1:])
        own = row['owner']; root = row['cube_value']; p = raw[i]; rev = [1.-p[0],p[3],p[4],p[1],p[2]]
        race = bool(small[i,8]); x = x_values[i]; off, opp_off = small[i,24:26]
        maxwin = 1 if opp_off else (2 if race and min(row['board'][1:7]) >= 0 else 3)
        maxloss = 1 if off else (2 if race and max(row['board'][19:25]) <= 0 else 3)
        exact = base['exact']; offset, slope = stake_conversion(a,b,root)
        legal = native.can_double_match(a,b,root,OWNERS[own],False)
        if not extra:
            assert legal == target['can_offer']
        for take,(stake,owner) in enumerate(((root,own),(2*root,'opponent'))):
            base_branch = base['static']['dt']/2 if take else base['static']['nd']
            cl = native.mwc2eq(native.cubeless_mwc(p,a,b,stake,False),a,b,stake,False)
            lo, hi = payout(a,b,stake,-maxloss), payout(a,b,stake,maxwin)
            cl = min(hi,max(lo,cl))
            dead = (owner=='opponent' or a<=stake) and (owner=='player' or b<=stake)
            if dead: lo = hi = cl
            elif owner=='player': lo=cl
            elif owner=='opponent': hi=cl
            if exact:
                cl = lo = hi = payout(a,b,stake,int(base['cl_1p']))
            own_enum = OWNERS[owner]; opp_enum=OWNERS[FLIP[owner]]
            ref = native.cl2cf(p, stake, own_enum, x, 0, 0, False, owner=='centered')
            now = native.cl2cf(p, stake, own_enum, x, a,b,False,False)
            reply0=native.cube_decision_1ply(rev,stake,opp_enum,x,0,0,False,True)
            reply=native.cube_decision_1ply(rev,stake,opp_enum,x,b,a,False,False)
            pass_ref,pass_target = -reply0.optimal_equity,-reply.optimal_equity
            static = min(hi,max(lo,base_branch+now-ref))
            proxy = min(hi,max(lo,base_branch+pass_target-pass_ref))
            common=[*p,race,*small[i,5:7],*small[i,22:26],*board[i,[102,224,105,227]],owner=='centered',owner=='player',
                    min(32,a/stake),min(32,b/stake),*(payout(a,b,stake,award) for award in (2,-2,3,-3,4,-4)),
                    cl,base_branch,ref,now,static,pass_ref,pass_target,proxy,reply0.equity_dt,reply.equity_dt]
            pairs.append(common)
            if extra and 'roll_target_nd' in target:
                key='dt' if take else 'nd'
                y=min(hi,max(lo,base_branch + target['roll_target_'+key]-target['roll_ref_'+key]))
            elif extra:
                y=target['dt' if take else 'nd']
            else:
                y=(target['roll21']['dt']-offset)/slope if take else target['roll21']['nd']
            if not extra and abs(static-((target['static']['dt']-offset)/slope if take else target['static']['nd']))>3e-6:
                raise ValueError(('static target',row['id'],a,b,take,static))
            gold.append(y)
            metadata.append([lo,hi,cl,static,proxy,legal,offset,slope,take,dead or exact,i,a,b])
    pairs=np.asarray(pairs,dtype=np.float32); gold=np.asarray(gold,dtype=np.float32); meta=np.asarray(metadata,dtype=np.float32)
    assert pairs.shape[1]==len(NAMES) and np.isfinite(pairs).all() and np.isfinite(meta).all()
    RUN.mkdir(parents=True,exist_ok=True)
    path = RUN/(split+('_extra' if extra else '')+'_features.npz')
    np.savez_compressed(path,x=pairs,y=gold,meta=meta)
    return path


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['train','validation','test']); parser.add_argument('--extra',action='store_true')
    args=parser.parse_args(); print(prepare(args.split,args.extra))
