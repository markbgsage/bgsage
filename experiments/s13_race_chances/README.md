# Stage 13 race chances

Stage 13 decides plays and cubes from cubeful values, and reports win, gammon and backgammon chances from a separate six-output head. Once contact had ended, that head was badly wrong. It could show a 99% backgammon chance in a position where a backgammon was impossible. Stage 14 uses the same network file, so it had the same fault.

## Cause

The head was trained on a slice of the Stage 12 corpus plus bear-off positions. The loader picked race rows with `reg20 == 0`, but 0 is a contact regime: races are tagged -1. It therefore selected no races at all, although the corpus has 20,420. The bear-off positions have both sides home, where a backgammon can't happen, so the backgammon outputs were never trained and the gammon outputs saw only that narrow case.

The cubeful values were trained on other data. In the same positions they agree with S11R3, so plays and cube decisions were sound.

`load_rollout_dead_slice` in `../cubeful_net/train_s13_v2_uncrushed_23m.py` now selects races correctly. Three other scripts there have the same mistake and carry a comment. They read only the half of the corpus without races, so they need another source before they are used again.

## Repair

`fit.py` fits a new linear readout of the frozen features of each race specialist, the short and the long. It writes them into six unused columns of the head and sets bit 7 of the file's flags, which tells the engine to report those. The original six outputs stay, because the settlement head reads them. In all 2,302 of 22,881,224 bytes changed, and an engine that ignores the flag gives exactly its old answers.

The weights have 8 bits and one scale per output. Rounding after an ordinary fit ruined it, so the fit rounds in its forward pass.

`collect.py` made the data: positions after contact in Stage 13 games started from corpus boards, plus synthetic stragglers in and near the winner's home board. S11R3 labels them, at 4-ply with a straggler and at 2-ply otherwise. The test set comes from separate games, and excludes positions seen in training.

```bash
python experiments/s13_race_chances/collect.py CORPUS test.npz --games 6000 --synthetic 30000 --seed 3
python experiments/s13_race_chances/collect.py CORPUS train.npz --games 90000 --synthetic 400000 --seed 2
python experiments/s13_race_chances/fit.py models/sl_s13_cubeful.dcfn train.npz test.npz OUT.dcfn
```

A new export of the network drops the readouts and the flag, so run `fit.py` again after one.

## Results

Mean error against the labels on up to 5,000 test positions from games, for Stage 13. Gammon and backgammon average the winning and losing sides. Stage 14 gives nearly the same numbers, and 3-ply repeats 2-ply.

| Positions | Level | Gammon | Backgammon | Any chance off by over 0.1 |
| --- | --- | ---: | ---: | ---: |
| All races | 1-ply | .0359 → .0030 | .0292 → .0003 | 19.1% → 0.9% |
| All races | 2-ply | .0269 → .0022 | .0239 → .0002 | 15.9% → 0.5% |
| With a straggler | 1-ply | .1280 → .0061 | .2278 → .0027 | 83.2% → 2.1% |
| With a straggler | 2-ply | .1138 → .0047 | .1761 → .0015 | 72.6% → 0.9% |

These include the engine's rule below. The largest errors left are at 1-ply where a backgammon is close to even, and are around 0.1.

## Impossible backgammons

The engine also reports a zero backgammon chance when the back checkers always escape in time (`always_escapes_backgammon` in `dcfn_v6_routed.h`). The worst roll is 2-1 every turn, and the winner bears off at most four checkers a roll. A search over every dice sequence for up to five stragglers and four rolls (2,305 cases) agrees with the rule in each one.

The rule applies only to the reported chances. Applied to the values too, it capped them and made different plays tie. `fit.py` uses the same rule to mask impossible outcomes, so it doesn't hide errors of the fit: a position the rule doesn't cover gets the network's own answer.
