# Learning Safe Closed-Loop Driving Policies with PPO in Waymax

CSCE 642 Deep Reinforcement Learning, course project
Arvinder Singh Mundra and Debmalya Chatterjee

We train a PPO policy that drives one car (the ego) in closed loop through real scenes
from the Waymo Open Motion Dataset (WOMD) with the Waymax simulator, and compare it with
a hand-designed controller (pure pursuit with IDM speed control), Waymax's IDM policy
driving the ego, and the logged human trajectory, on the same held-out scenes.

- Code: https://github.com/arvindermundraa/csce642-waymax-ppo
- Video (5 min): https://youtu.be/zIPujvDP3oE

Everything is in one notebook, **`csce642_waymax_ppo.ipynb`**, saved with the outputs of
the full run: data analysis, environment, reward, PPO, the reference controllers, all
four experiments from the proposal, statistics, failure analysis, stretch goals, a
follow-up that fixes the main failure, and a summary with limitations (section 15). The
findings for each experiment are written directly under its results.

## Notebook contents

1. Setup (Waymax install and the two JAX compatibility patches)
2. Data: loading, scene selection, routes, traffic lights, dataset summary
3. Environment: observation, action, reward, termination, reactive IDM traffic,
   sanity checks with the logged human
4. PPO (JAX/Flax, CleanRL-style)
5. First result: one scene end to end (proposal §3.4)
6. Training: 12 runs (3 reward settings × 3 seeds, plus 3 seeds trained with IDM traffic)
7. Evaluation protocol, metrics, failure classifier, bootstrap confidence intervals
8. Experiment 1 (H1): PPO vs the hand-designed controller, paired tests, and the
   controller rerun without a desired speed taken from the logged future
9. Experiment 2 (H2): replayed vs reactive traffic, and a check of our IDM agents
   against Waymax's `IDMRoutePolicy`
10. Experiment 3 (H3): reward study and stop-and-wait
11. Experiment 4: failure analysis with rendered episodes, and a check of the failure
    labels by eye
12. Smoothness
13. Stretch goals: behaviour cloning (one fit), BC → PPO, richer observation, a policy
    trained only on intersection scenes (3 seeds each)
14. Improving the policy: lead-vehicle features, time-to-collision and red-light terms,
    and training on mixed traffic
15. Summary and limitations

## Running it

**Colab (recommended).** Put this folder in `My Drive/csce642/csce642-waymax-ppo`, put
the two shards in its `data/womd/train` and `data/womd/val` folders, open the notebook
with a GPU runtime and run all cells. The first cell mounts Drive and installs Waymax.

**Locally.**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps "git+https://github.com/waymo-research/waymax.git@a64dfec9be8576b60d9cecc94f406d9812d4a7d0#egg=waymo-waymax"
jupyter lab csce642_waymax_ppo.ipynb
```

The cells that render episodes write mp4 files through `mediapy`, which needs `ffmpeg`
on the `PATH`.

Every expensive step writes its output to disk and is skipped when it exists, so the
notebook can be rerun after an interruption. `SMOKE=1 jupyter lab ...` runs a tiny
version of every cell in about three minutes and writes its outputs under `smoke/` (its
scene cache goes to `data/cache/*_smoke.pkl`), so it does not touch the real results. The
original full run (27 PPO runs of 2M environment steps, plus evaluation and rendering)
took about 8 hours on a 2-core CPU; the training logs in `runs/` record 8 to 13 minutes
per run. The three mixed-traffic runs added later took about 3 minutes each on a 10-core
machine. The checkpoints are not in the repository, and `evaluate` reuses a per-scene CSV
in `results/` when it exists. So a rerun without checkpoints reproduces the tables and
figures from the committed CSVs, and reproducing the CSVs themselves means retraining.

## Data

Register at https://waymo.com/open, then download one training and one validation shard
of the v1.1.0 `tf_example` split:

```
data/womd/train/training_tfexample.tfrecord-00000-of-01000      (607 MB, 478 scenes)
data/womd/val/validation_tfexample.tfrecord-00000-of-00150      (368 MB, 288 scenes)
```

All 766 scenes are used: 478 for training and 288 held out (168 *driving* scenes where
the human covers at least 20 m, 120 *waiting* scenes). Each scene keeps the 64 objects
closest to the ego's path (Waymax's loader otherwise keeps the first N in file order and
drops nearby cars), the 3,000 map points closest to the route, and the traffic lights
that control the ego's route.

## Main results (288 held-out scenes, replayed traffic)

PPO: mean ± sd over 3 seeds; brackets are 95 % bootstrap CIs over scenes. The last three
rows were designed after looking at failures on these same held-out scenes, so they are
not a fresh test. The hand-designed controller's desired speed comes from the logged
future; the three rows below it use a desired speed that does not.

| Method | Collision % | Off-road % | Ran red % | Success % |
|---|---|---|---|---|
| Logged human | 0.3 | 1.7 | 1.4 | 97.9 |
| IDM (Waymax) ego | 13.2 | 8.3 | 5.2 | 77.1 |
| Hand-designed | 7.3 [4.5, 10.4] | 3.8 | 2.8 | 85.8 [81.6, 89.6] |
| same, speed from 1 s of history | 14.9 [10.8, 19.1] | 4.2 | 2.8 | 68.4 |
| same, training-set mean speed (9.9 m/s) | 19.8 [15.6, 24.7] | 7.3 | 2.8 | 66.3 |
| same, 15 m/s | 12.5 [8.7, 16.3] | 9.4 | 2.8 | 76.0 |
| PPO balanced | 28.6 ± 1.1 [24.2, 33.1] | 4.2 ± 0.3 | 10.5 ± 1.7 | 66.6 ± 0.9 [61.7, 71.3] |
| PPO progress-focused | 54.2 ± 2.8 | 11.7 ± 0.7 | 13.3 ± 0.3 | 32.1 ± 4.6 |
| PPO safety-focused | 21.4 ± 1.3 | 4.6 ± 1.7 | 5.2 ± 0.3 | 53.5 ± 3.7 |
| PPO balanced, trained with IDM | 33.0 ± 2.3 | 6.0 ± 0.3 | 6.7 ± 0.6 | 54.6 ± 3.4 |
| BC → PPO | 28.4 ± 2.6 | 5.1 ± 0.4 | 8.4 ± 0.6 | 64.8 ± 3.5 |
| PPO, K=10 + road edges | 34.5 ± 2.6 | 5.9 ± 0.9 | 9.3 ± 0.3 | 56.2 ± 2.8 |
| PPO trained on intersections | 33.4 ± 1.8 | 10.0 ± 1.1 | 13.2 ± 0.3 | 55.6 ± 2.3 |
| PPO + lead/TTC/red terms (section 14) | 9.5 ± 2.7 [6.8, 12.4] | 7.8 ± 1.2 | 2.8 ± 0.5 | 81.8 ± 2.8 [78.1, 85.4] |
| same, lead measured along the route | 11.1 ± 1.0 [8.2, 14.1] | 6.5 ± 0.4 | 3.0 ± 0.3 | 80.7 ± 1.8 [76.9, 84.4] |
| same, trained on mixed traffic | 11.3 ± 2.6 [8.6, 14.5] | 7.3 ± 1.1 | 2.5 ± 0.3 | 78.6 ± 1.5 [74.8, 82.4] |

- **H1 not supported.** PPO collides more than the hand-designed controller in every
  original setting (balanced: 68 scenes where only PPO collides vs 9, McNemar p < 0.001). The gap
  is mostly in waiting scenes (46.7 % vs 6.7 % collisions): PPO does not learn to wait.
  In driving scenes it is closer (15.7 % vs 7.7 %, progress 98 % vs 96 %). The controller
  takes its desired speed from the logged future. With a desired speed that does not, it
  collides in 12.5 % to 19.8 % of scenes; PPO balanced still collides more (64 to 66
  scenes against 20 to 41, p ≤ 0.031), but its success rate is no longer distinguishable
  from two of the three variants (`results/controller_speed.csv`,
  `results/controller_speed_paired_tests.csv`).
- **H2 not supported.** With our own reactive IDM agents replay-trained policies do not
  collide more: the safety-focused policy collides less (21.4 → 14.0 %; 32 scenes against
  11, p = 0.002) and the balanced policy shows no clear change (28.6 → 26.3 %, p = 0.74).
  With Waymax's `IDMRoutePolicy` (all three seeds, `results/h2_waymax_idm.csv`) collisions
  change in no consistent direction (balanced 28.6 → 31.4 %, safety 21.4 → 17.7 %, neither
  significant when paired), and success falls for every method, the references most
  (`results/h2_paired_tests.csv`). IDM-trained policies do worse on replayed traffic
  (33.0 %).
- **H3 supported.** Collisions fall 54.2 → 28.6 → 21.4 % as the penalty weight goes
  10 → 50 → 200 (paired p < 0.001 and p = 0.004, `results/h3_paired_tests.csv`), progress
  in driving scenes falls 105 → 98 → 73 %, and the safety-focused policy stalls in 14.5 %
  of driving scenes (all three seeds). The control weight rises with the penalties, so
  the three presets differ in more than one weight.
- **Stretch goals.** BC → PPO matches PPO from scratch; the richer observation is worse.
  Behaviour cloning is a single fit. Training only on intersection scenes gives 13.3 %
  collisions against 18.5 % on the 45 held-out intersection scenes (the intervals overlap
  widely, and the difference was not tested) and more off-road exits (11.9 % vs 3.7 %).
- **Follow-up (section 14).** Adding the gap, closing speed and time to collision to the
  vehicle or red stop line ahead, plus a time-to-collision and a red-light penalty, cuts
  collisions from 28.6 % to 9.5 % and raises success from 66.6 % to 81.8 %. On replayed
  traffic it is no longer distinguishable from the hand-designed controller on
  collisions (13 vs 13 scenes, p = 1.0), but it still leaves the road more, and under
  reactive IDM traffic it collides in 21.8 % of scenes against 7.3 %. Against the
  controller variants without the logged future it collides less on replayed traffic and
  more under reactive traffic (`results/improved_vs_controller_speed.csv`). The four
  changes were made together and were not separated. Training the same
  policy on a mix of replayed and reactive episodes lowers that to 17.0 ± 0.5 % (18 vs 5
  scenes, p = 0.011) at a small cost on replayed traffic (11.3 % collisions).
- **Checks on the analysis.** We compared the failure labels with what happened in 70
  rendered episodes and agreed in 44: *struck from behind*, *rear-end* and *off-road on
  a straight* are reliable, *collision while turning* and *off-road on a curve* are not
  (`results/classifier_check.csv`). Most off-road events of the faster policies happen
  after the ego has passed the end of the logged path; within the logged path the
  methods in `results/offroad_context.csv` are between 0.3 % and 3.2 %.
- **At-fault collisions.** Leaving out collisions where a replayed car strikes the ego from
  behind gives 4.5 % for the hand-designed controller, 27.1 % for PPO balanced and 8.2 % for
  the policy with lead/TTC/red terms (11 vs 5 scenes against the controller, p = 0.21);
  the route-frame version is worse than the controller on this measure (p = 0.008) and
  the mixed-traffic version probably is (p = 0.041; the tests are not corrected for
  multiple comparisons) (`results/at_fault.csv`, `results/at_fault_paired_tests.csv`).
- **Training against held-out scenes.** PPO balanced collides in 24.3 % of its 478 training
  scenes and 28.6 % of the held-out ones; the policy with lead/TTC/red terms in 10.0 % and
  9.5 %. The policies do not memorise their training scenes
  (`results/train_vs_heldout.csv`).

Full tables (driving, waiting, turning and intersection slices, IDM traffic, stretch
goals, the section 14 policies) are in `results/tables.md`; figures are in `figures/`.
The numbers were regenerated from the checkpoints on a second machine; 11 of 15,840
per-episode outcomes changed through floating-point differences.

## Layout

```
csce642_waymax_ppo.ipynb   the project
results/                   per-scene CSVs for every method and traffic model, summary tables
figures/                   all plots from the notebook
runs/<name>/progress.csv   training logs (checkpoints are kept locally, not in git)
videos/                    rendered episodes (local only)
```

## References

- Gulino et al. (2023). Waymax: An accelerated, data-driven simulator for large-scale
  autonomous driving research. NeurIPS Datasets and Benchmarks.
- Ettinger et al. (2021). Large scale interactive motion forecasting for autonomous
  driving: The Waymo Open Motion Dataset. ICCV.
- Schulman et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Huang et al. (2022). CleanRL: High-quality single-file implementations of deep
  reinforcement learning algorithms. JMLR 23(274).
- Treiber, Hennecke and Helbing (2000). Congested traffic states in empirical
  observations and microscopic simulations. Physical Review E 62(2).
- Peng et al. (2024). Improving agent behaviors with RL fine-tuning for autonomous
  driving. ECCV.
- Lu et al. (2022). Discovered policy optimisation. NeurIPS 35. Its code, PureJaxRL
  (https://github.com/luchris429/purejaxrl), is CleanRL's PPO written in JAX; the layout
  of our compiled PPO update is the same.

```bibtex
@inproceedings{waymax,
  title     = {Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research},
  author    = {Cole Gulino and Justin Fu and Wenjie Luo and George Tucker and Eli Bronstein and Yiren Lu and Jean Harb and Xinlei Pan and Yan Wang and Xiangyu Chen and John D. Co-Reyes and Rishabh Agarwal and Rebecca Roelofs and Yao Lu and Nico Montali and Paul Mougin and Zoey Yang and Brandyn White and Aleksandra Faust and Rowan McAllister and Dragomir Anguelov and Benjamin Sapp},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2023}
}
```

This software was made using the Waymo Open Dataset, provided by Waymo LLC under the
Waymo Dataset License Agreement for Non-Commercial Use, available at
waymo.com/open/terms, and your access and use of such work are governed by the terms
and conditions therein. The dataset and the cached scenes are not included here.
