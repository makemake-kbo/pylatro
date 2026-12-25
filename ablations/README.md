# Ablations: recreating the checkpoints

Only code and launch arguments are tracked here. Checkpoints, datasets, logs and results are local.
All commands run from the repo root. Compile the Cython modules first
(`nix develop -c uv run --no-sync python scripts/compile_cython.py`); compiled files take precedence over
the `.py` sources, so recompile after every checkout. Runs on MPS are not bit-reproducible: expect a
checkpoint of the same strength, not the same weights.

## Lineage of v25 u200, which v29 starts from (1799/2400 greedy wins on the confirmation panel)

| Stage | Source commit | Output | sha256 (first 16) |
|---|---|---|---|
| Teacher games + supervised clone | `8b4bb01` (v20) | `pilot_v68/arms/v20_L/checkpoints/supervised_epoch5.pt` | `38b47455fb92cab4` |
| PPO with KL anchor | `b94df14` (v22) | `v22/ppo_g/checkpoints/ppo_update550.pt` | `02a3a1eb5f7a8d57` |
| PPO on complete games | `633c0b5` (v23) | `v25/run_a/checkpoints/ppo_update200.pt` | `2a1ac21ec5287f76` |

The commit is the closest one to the run; stages were sometimes run from a working tree committed shortly after.
The ablation scripts themselves were first committed later, so take them from the commit that added this file.

### 1. Clone the teacher

```bash
ablations/v20/gen.sh          # 9,600 training games (seeds 4.0M-4.3M) + 150 held out
ablations/v20/train_chain.sh  # v20_L, 5 epochs, then the development panel
```

### 2. v22 PPO (updates 0-550)

Runs were stopped by writing `stop_request.json` into the run folder, which saves `ppo_monitor_stop.pt`.

```bash
R="python ablations/v22/ppo_run.py"; V=ablations/v22
$R $V/ppo_a --updates 400 --envs 30                                     # stopped at update 59
$R $V/ppo_b --updates 400 --envs 30 --ref-kl 0.01 \
   --resume $V/ppo_a/checkpoints/ppo_monitor_stop.pt                    # stopped at update 101
$R $V/ppo_c --updates 400 --envs 30 --ref-kl 0.01 --temp 1.5 --danger-temp 1.0 \
   --resume $V/ppo_b/checkpoints/ppo_monitor_stop.pt                    # stopped at update 276
$R $V/ppo_d --updates 400 --envs 30 --ref-kl 0.01 --temp 1.5 --danger-temp 1.0 \
   --resume $V/ppo_c/checkpoints/ppo_monitor_stop.pt
$R $V/ppo_f --updates 500 --envs 30 --ref-kl 0.01 --temp 1.5 --danger-temp 1.0 --lr 3e-6 --entropy 0.001 \
   --resume $V/ppo_d/checkpoints/ppo_update400.pt
$R $V/ppo_g --updates 600 --envs 30 --ref-kl 0.01 --temp 1.5 --danger-temp 1.0 --lr 3e-6 --entropy 0.0 \
   --resume $V/ppo_f/checkpoints/ppo_update500.pt                       # update 550 is the one kept
```

`ppo_e` (lr 6e-6) was a side branch from update 400 that did not help.

### 3. v25 PPO (200 updates from u550)

```bash
python ablations/v25/ppo_run.py ablations/v25/run_a --updates 200
```

`args.json` keeps only the last resume's arguments. The original run was resumed at updates 21, 118 and 120, and
updates 1-21 trained the value head at lr 3e-5 for all 4 epochs, before `--value-epochs` existed; later updates used
lr 1e-5 for 1 epoch. `v24/v24lib.py` gained options for v26-v28 after this run; they are off by default.
The checkpoint's top-level PPO/reward metadata was copied from u550 and does not describe this run; its `v25` entry does.

### Later runs (none beat v25 u200)

v26, v27 and v28 `ppo_run.py` each start from v25 u200; their arguments are in `v2*/run_*/args.json`, and they need the
stake/reward fix (the commit "Fix stake tiers and Red Stake rewards").

## Evaluation

`v22/eval_ckpt.sh CHECKPOINT NAME` plays the six-deck development panel (greedy) and pairs it with `REF`.
It pauses any running `ppo_run.py`. The six decks reuse the same seeds, so its z is about 6-10% too large.

### v29 (tokenizer v21, larger PPO updates)

Needs the commit that adds this section or later; recompile Cython first.

```
python ablations/v29/eval_panel.py ablations/v25/run_a/checkpoints/ppo_update200.pt u200_before --src <checkout of 884036a, compiled>
python ablations/v29/convert.py ablations/v25/run_a/checkpoints/ppo_update200.pt ablations/v29/u200_v21.pt
python ablations/v29/eval_panel.py ablations/v29/u200_v21.pt u200_v21 --ref u200_before
python ablations/v29/ppo_run.py ablations/v29/run_b --hours 4    # 27 updates
python ablations/v29/eval_panel.py ablations/v29/run_b/checkpoints/ppo_update27_last.pt run_b_last --ref u200_v21
python ablations/v29/ppo_run.py ablations/v29/run_b --hours 4 \
   --resume ablations/v29/run_b/checkpoints/ppo_update27_last.pt    # updates 28-53
python ablations/v29/eval_panel.py ablations/v29/run_b/checkpoints/ppo_update53_last.pt run_b_last2 --ref run_b_last
python ablations/v29/ppo_run.py ablations/v29/run_b --hours 4 \
   --resume ablations/v29/run_b/checkpoints/ppo_update53_last.pt    # updates 54-79
python ablations/v29/eval_panel.py ablations/v29/run_b/checkpoints/ppo_update79_last.pt run_b_last3 --ref run_b_last2
```

Greedy wins on 4,800 unshared seeds (six decks, White stake):

| Checkpoint | Environment | Wins |
|---|---|---|
| v25 u200 | v20: play suggestions and scores saw through face-down cards, tokens showed the draw order | 3,658 (76.2%) |
| v25 u200 converted | v21 | 3,523 (73.4%) |
| v29 run_b update 27 | v21 | 3,677 (76.6%), +3.21 points over the row above, paired z +5.4 |
| v29 run_b update 53 | v21 | 3,750 (78.1%), +1.52 points over update 27, paired z +2.8 |
| v29 run_b update 79 | v21 | 3,877 (80.8%), +2.65 points over update 53, paired z +5.1 |

v21 and v20 win counts are not comparable as playing strength: v20 used information a player does not have.

Update 27 with the old rule choosing pack Tarot targets instead of the policy: 3,685 against 3,677 (paired z +0.5), so no measurable difference.
