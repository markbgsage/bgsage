"""Distill the matched-score 21-roll transfer, selecting only on validation teacher values."""
import argparse
from hashlib import sha256
import json

import numpy as np
import torch
from torch import nn

from match_fast_features import DATA, HERE, NAMES, RUN, lines


def load(split, extra):
    paths=[RUN/(split+'_features.npz')]
    if extra: paths.append(RUN/(split+'_extra_features.npz'))
    parts=[]
    for path in paths:
        with np.load(path) as data: parts.append(tuple(data[k] for k in ('x','y','meta')))
    return [np.concatenate(a) for a in zip(*parts)]


TACTICAL = [j+i for j in (0,122) for i in (100,101,103,104,106,107,108,109,110,112,114,115,116,117,118,119,120,121)]


def add_board(x, m, split, indices):
    with np.load(DATA/split/'features/features.npz') as d:
        board=d['board_inputs'][:,indices]
    return np.concatenate((x,board[m[:,10].astype(int)]),axis=1).astype('f')


def decisions(pred, m):
    nd,dt = pred[::2],m[::2,6]+m[::2,7]*pred[1::2]
    # The b640d97 teacher allows a post-Crawford trailer to be too good.
    return np.where(m[::2,5],np.maximum(nd,np.minimum(1.,dt)),nd)


def errors(y,pred,m):
    cf=decisions(pred,m); teacher=decisions(y,m)
    err=cf-teacher
    out={}
    for a,b in np.unique(m[::2,11:13].astype(int),axis=0):
        index=(m[::2,11]==a)&(m[::2,12]==b)
        gaps=np.abs(err[index]); bi=np.repeat(index,2)
        out[f'{a}:{b}']={'positions':int(index.sum()), 'vig':float(np.mean(gaps**2)**.5),
                           'branches':float(np.mean((pred-y)[bi]**2)**.5),
                           'p95_absolute_vig_difference':float(np.quantile(gaps,.95)),
                           'max_absolute_vig_difference':float(gaps.max())}
    return out


def validation_score(report):
    return np.mean([.7*v['vig']+.3*v['branches'] for v in report.values()])


def net(n, widths):
    layers=[]
    for w in widths:
        layers.extend((nn.Linear(n,w), nn.Tanh())); n=w
    layers.append(nn.Linear(n,1))
    return nn.Sequential(*layers)


def norm(x,mu,scale):
    return np.clip((x-mu)/scale,-6.,6.)


def fit(extra,epochs,batch,board):
    torch.manual_seed(12035692)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x,y,m=load('train',extra); vx,vy,vm=load('validation',extra)
    names=list(NAMES)
    if board:
        indices=TACTICAL if board=='tactical' else list(range(244))
        x=add_board(x,m,'train',indices); vx=add_board(vx,vm,'validation',indices)
        names += [f'board_{i}' for i in indices]
    active = np.flatnonzero((m[:,9]==0) & (m[:,1]-m[:,0]>1e-7))
    mean=x[active].mean(axis=0,dtype=np.float64).astype('f'); scale=np.maximum(.025,x[active].std(axis=0,dtype=np.float64)).astype('f')
    tx=torch.from_numpy(norm(x,mean,scale)[active]).to(device); val=torch.from_numpy(norm(vx,mean,scale)).to(device)
    low=torch.from_numpy(m[active,0]).to(device); high=torch.from_numpy(m[active,1]).to(device)
    # Distill branch continuations in their own stake units. Avoid giving large
    # or lopsided MET-normalized ranges unlimited leverage in the gradient.
    targets=torch.from_numpy(y[active]).to(device)
    winner=1e9; report={}; best_port=None
    for widths in (((64,32),(96,48)) if board else ((32,), (64,32))):
        for baseline in (('pass',) if board else ('static','pass')):
            torch.manual_seed(193117)
            col=3 if baseline=='static' else 4
            ref=torch.from_numpy(m[active,col]).to(device)
            model=net(x.shape[1],widths).to(device)
            nn.init.zeros_(model[-1].weight); nn.init.zeros_(model[-1].bias)
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002)
            label=baseline+'_'+'x'.join(map(str,widths)); best=1e9
            for epoch in range(1,epochs+1):
                if epoch==epochs*3//4: opt.param_groups[0]['lr']=.0007
                model.train()
                for ix in torch.randperm(len(active),device=device).split(batch):
                    raw=ref[ix]+model(tx[ix]).flatten()
                    err=raw.clamp(low[ix],high[ix])-targets[ix]
                    loss=torch.mean(torch.nn.functional.huber_loss(err,torch.zeros_like(err),delta=.1,reduction='none'))
                    # Gradients outside a physical bound should still point back to the teacher.
                    loss=loss+.12*torch.nn.functional.huber_loss(raw,targets[ix],delta=.1)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                if epoch%5 and epoch!=epochs: continue
                model.eval()
                with torch.no_grad(): pred=np.clip(vm[:,col]+model(val).flatten().cpu().numpy(),vm[:,0],vm[:,1])
                result=errors(vy,pred,vm); score=validation_score(result)
                if score<best: report[label]=dict(epoch=epoch,validation=result,score=score);best=score
                if score<winner:
                    winner=score
                    best_port=dict(names=names,mean=mean.tolist(),scale=scale.tolist(),baseline=baseline,
                                   widths=widths,weights=[p.weight.cpu().detach().tolist() for p in model if isinstance(p,nn.Linear)],
                                   biases=[p.bias.cpu().detach().tolist() for p in model if isinstance(p,nn.Linear)],
                                   epoch=epoch,validation=result,validation_score=score)
            print(label,report[label]['epoch'],report[label]['score'],flush=True)
    tag='general' if extra else 'pilot'
    if board: tag += '_'+board
    (RUN/(tag+'_model.json')).write_text(json.dumps(best_port,separators=(',',':'),allow_nan=False)+'\n')
    (RUN/(tag+'_validation.json')).write_text(json.dumps(dict(teacher_errors=report,
          static=errors(vy,vm[:,3],vm),pass_only=errors(vy,vm[:,4],vm)),indent=2)+'\n')
    print('SELECTED',best_port['widths'],best_port['baseline'],best_port['epoch'],winner,flush=True)


def predict(model,x,m):
    z=norm(x,np.asarray(model['mean'],dtype='f'),np.asarray(model['scale'],dtype='f'))
    for i,(weight,bias) in enumerate(zip(model['weights'],model['biases'],strict=True)):
        z=z@np.asarray(weight,dtype='f').T+np.asarray(bias,dtype='f')
        if i<len(model['widths']): z=np.tanh(z)
    reference=m[:,3 if model['baseline']=='static' else 4]
    return np.clip(reference+z.ravel(),m[:,0],m[:,1])


def select():
    # Read validation scores only. Files created by the three-score pilots are
    # intentionally ineligible for selection of a score-generalized model.
    candidates=sorted(RUN.glob('general*_model.json'))
    if not candidates: raise ValueError('No generalization models fit')
    contents=[(p,json.loads(p.read_bytes())) for p in candidates]
    path,model=min(contents,key=lambda v:v[1]['validation_score'])
    raw=path.read_bytes()
    (RUN/'selected_model.json').write_bytes(raw)
    (RUN/'selection.json').write_text(json.dumps(dict(source=path.name,sha256=sha256(raw).hexdigest(),
        criterion='Equal mean over validation scores of .7 × vig RMSE + .3 × own-stake branch RMSE vs the 21-roll teacher.',
        candidates={p.name:m['validation_score'] for p,m in contents}),indent=2)+'\n')
    print(path.name,sha256(raw).hexdigest(),model['validation_score'])


def score():
    from threadpoolctl import threadpool_limits
    from score_rule_transfer import load_lines
    from population_large_score import bootstrap_rmse
    with threadpool_limits(1):
        model_path=RUN/'selected_model.json'
        if not model_path.exists(): model_path=HERE/'artifacts_match_fast/selected_model.json'
        model=json.loads(model_path.read_bytes())
        lock=json.loads(model_path.with_name('selection.json').read_bytes())
        if sha256(model_path.read_bytes()).hexdigest()!=lock['sha256']: raise ValueError('Selected parameter hash changed')
        x,y,m=load('test',False)
        if len(model['names'])>len(NAMES):
            x=add_board(x,m,'test',[int(n.split('_')[-1]) for n in model['names'][len(NAMES):]])
        pred=predict(model,x,m)
        report=dict(sha256=lock['sha256'], teacher=errors(y,pred,m),rollouts={})
        if (RUN/'test_extra_features.npz').is_file():
            with np.load(RUN/'test_extra_features.npz') as d: ex,ey,em=d['x'],d['y'],d['meta']
            if len(model['names'])>len(NAMES):
                ex=add_board(ex,em,'test',[int(n.split('_')[-1]) for n in model['names'][len(NAMES):]])
            report['unseen_score_teacher']={'student':errors(ey,predict(model,ex,em),em),'static':errors(ey,em[:,3],em)}
        source=ROOT_LABELS
        lookup={(r['id'],r['scenario']):r for r in lines(source)}
        fs=load_lines(HERE/'artifacts_rule_transfer/forecasts/test.jsonl.gz')
        fs=[r for r in fs if r['scenario'].startswith('match_')]
        targets=np.array([lookup[r['id'],r['scenario']]['vig'] for r in fs]); vig=decisions(pred,m)-m[::2,2]
        for scenario in ('match_2_4','match_5_3','match_3_7'):
            mask=np.array([r['scenario']==scenario for r in fs]); refs=targets[mask]
            board_rows=[r for r in fs if r['scenario']==scenario]
            forecasts=[vig[mask]]+[np.array([r[k]['vig'] for r in board_rows]) for k in ('roll21','static','janowski')]
            err=np.stack([f-refs for f in forecasts],axis=1)
            games=[r['group'] for r in board_rows]; frame=[f'large-test/{i:03d}' for i in range(1,1601)]
            ci=bootstrap_rmse(games,frame,err)
            report['rollouts'][scenario]=dict(zip(('student','roll21','static','janowski'),np.mean(err**2,axis=0)**.5))
            report['rollouts'][scenario]['student_minus_teacher_ci']=np.quantile(ci[:,0]-ci[:,1],[.025,.975]).tolist()
            report['rollouts'][scenario]['student_minus_static_ci']=np.quantile(ci[:,0]-ci[:,2],[.025,.975]).tolist()
        (RUN/'heldout.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))


ROOT_LABELS=RUN.parent/'cube_vig_rule_transfer/test_references.jsonl.gz'
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('action',choices=['fit','select','test'])
    parser.add_argument('--extra',action='store_true'); parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--board',choices=('board','tactical'))
    parser.add_argument('--batch',type=int,default=768); args=parser.parse_args()
    if args.action=='fit': fit(args.extra,args.epochs,args.batch,args.board)
    elif args.action=='select': select()
    else: score()
