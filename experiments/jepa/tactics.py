"""Roll-conditioned tactical opportunities. All masks are computed on the current board."""
import torch

# Bits 0..23 are points 1..24. Bit 24 denotes the bar.
ALL = (1<<24)-1


class Masks:
    def __init__(self, device):
        self.bits = 1 << torch.arange(24, device=device, dtype=torch.int32)
        self.hi, self.lo = torch.tril_indices(6,6, device=device).int()+1
        self.weights = (1.+(self.hi!=self.lo))/36

    def points(self, x):
        def half(start):
            a = x[..., start:start+96].reshape(-1,24,4).float()
            return (a.sum(-1)+a[...,3]).round().int()
        return half(0)-half(98).flip(-1)

    def side(self, b, bar):
        # Six direct shifts, their pairs and legal intermediate landing masks.
        # Conservative geometric features, not a move generator. Mandatory use
        # of both dice and the third/fourth steps of doubles are not resolved.
        def mask(cond):
            return (cond.int()*self.bits).sum(-1, True, dtype=torch.int32)
        own = mask(b>0)
        single = mask(b==1)
        spare = mask(b>2)
        target = mask(b==-1)
        block = mask(b<=-2)
        free = ALL^block
        bar = bar.reshape(-1,1)
        origin = torch.where(bar>0,1<<24,own)
        cheap = torch.where(bar>0,1<<24,single|spare)
        rear = (1<<24) | (63<<18)
        h,l = self.hi,self.lo
        a,b = (origin>>h)&free,(origin>>l)&free
        cheap_a,cheap_b = (cheap>>h)&free,(cheap>>l)&free
        can_a = (bar==0) | (b!=0)
        can_b = (bar==0) | (a!=0)
        both = can_a & can_b
        # When one man starts on the bar it can enter and then move again,
        # or a checker already in play can use the second die.
        travel = torch.where(bar<2, ((a>>l)|(b>>h))&free, 0)
        start_h = torch.where((bar==1)&(b!=0), (own>>h)&free, 0)
        start_l = torch.where((bar==1)&(a!=0), (own>>l)&free, 0)
        direct = a|b|start_h|start_l
        overlap = torch.where(h==l, (torch.where(bar>1,1<<24,mask_from_two(own,single,bar))>>h)&free,
                              (a&b&-both.int())|(a&start_l)|(b&start_h))
        creates = overlap & ~own
        leave = (single >> h) | (single >> l)
        run = (((origin&rear)>>h)&free) | (((origin&rear)>>l)&free)
        escape = run | ((run & a)>>l & free) | ((run & b)>>h & free)
        hit = direct&target
        hit_two = travel&target
        hit_any = hit | hit_two
        makes = (direct&single) | creates
        # binary event channels allow packing and per-roll population counts
        z = [a&target, b&target, hit_two, hit_any&63, hit_any&4032,
             hit_any&~4095, hit_any&(hit_any-1), (cheap_a|cheap_b)&target,
             creates&target, (leave&target), direct&single, travel&single,
             makes&63, makes&120, makes&3968, creates&63, creates&4032,
             escape&((1<<18)-1), run&own, (cheap_a|cheap_b)&own,
             (a&target)&-((a&single)!=0).int() | (b&target)&-((b&single)!=0).int(),
             (a&target)&-((b&single)!=0).int() | (b&target)&-((a&single)!=0).int(),
             ((a==0)&(b==0)).int(), (a==0).int()+(b==0).int()]
        return torch.stack([event!=0 for event in z], -1)

    def encode(self,x):
        b = self.points(x)
        return torch.cat((self.side(b,(x[...,96]*2).round().int()),
                          self.side(-b.flip(-1),(x[...,194]*2).round().int())),dim=-1)


def mask_from_two(own,single,bar):
    return torch.where(bar>0,0,own&~single)
