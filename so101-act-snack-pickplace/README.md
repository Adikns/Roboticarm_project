# SO-101 Snack Pick-and-Place with ACT

Teaching a low-cost robot arm to pick up a snack and drop it in a bowl, learned entirely from my own teleoperated demonstrations.

![v2 policy rollout](media/rollout_v2.gif)
<!-- Replace with your rollout GIF. Teleop clip: media/teleop.gif -->

**Result (v1):** The trained policy learned the full task sequence (reach → grasp → carry → release → return home) from 54 demonstrations, but the grasp lands a few centimeters short of the snack. Fixing that grasp is the goal of v2.

---

## Overview

| | |
|---|---|
| **Robot** | SO-101 Pro (12V follower) + SO-101 leader, teleoperated |
| **Framework** | [LeRobot](https://github.com/huggingface/lerobot) (Hugging Face) |
| **Policy** | ACT (Action Chunking with Transformers), 52M parameters |
| **Camera** | Single front camera (MacBook webcam), 1920×1080 @ 30 fps |
| **Dataset** | 57 episodes recorded → 54 kept after cleaning, ~38.8k frames |
| **Training** | ~40k steps total on free GPUs (Google Colab T4 + Kaggle T4) |
| **Dataset link** | [adikns/snack_pickplace_v1_clean](https://huggingface.co/datasets/adikns/snack_pickplace_v1_clean) |
| **Model link** | [adikns/act_snack_part3](https://huggingface.co/adikns/act_snack_part3) (final: `checkpoints/025000`) |

## Pipeline

```
Teleoperate (leader → follower)  →  Record 57 episodes  →  Delete 5 failed episodes
        →  Upload to Hugging Face  →  Train ACT on cloud GPU  →  Deploy on the real arm
```

### 1. Hardware setup
- Follower clamped to the table edge; leader clamped at the opposite corner.
- Laptop camera fixed facing the workspace; laptop, bowl, and follower positions marked with tape so the scene stays identical between recording and testing.
- Opaque gray bowl (a clear glass bowl was swapped out because its reflections confuse vision models); a red snack packet as the target object.

![Setup](media/setup.jpg)

### 2. Data collection
- Recorded at 30 fps in batches of 6 episodes with LeRobot's `--resume` to keep everything in one dataset.
- Varied the snack's starting position between episodes so the policy has to *look* for the object rather than memorize one trajectory.
- Removed 5 episodes where the snack never reached the bowl using `lerobot-edit-dataset delete_episodes`.

### 3. Training
Training ran in three pieces because free GPU sessions kept hitting time limits. Each run started from the previous run's saved checkpoint:

| Run | Platform | Steps | Started from |
|---|---|---|---|
| 1 | Colab T4 | 10,000 (of ~14k before cutoff) | scratch |
| 2 | Colab T4 | 5,000 | run 1 checkpoint |
| 3 | Kaggle T4 | 25,000 | run 2 checkpoint |
| **Total** | | **≈ 40,000** | |

![Training loss](media/loss_curve.png)

Loss fell from **7.95 → 0.29** in the first 10k steps and reached **~0.125** by 40k, flattening out near the end.

### 4. Deployment
```bash
lerobot-rollout --strategy.type=base \
  --policy.path=$HOME/act_snack_final/checkpoints/025000/pretrained_model \
  --robot.type=so101_follower --robot.port=<follower_port> --robot.id=my_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
  --task="Pick up the snack and place it in the bowl" --duration=30 --fps=30 --device=mps
```

## Results & analysis

**What worked**
- The policy reproduces the whole task structure on its own: lift, reach toward the snack, move over the bowl, open the gripper, return to rest.
- It moves toward the snack's actual location, so it is using the camera, not replaying a fixed motion.

**What failed**
- The grasp lands a few centimeters behind the snack, and the arm then carries out the rest of the routine with an empty gripper.

**Why (my analysis)**
1. **Depth ambiguity.** A single distant camera can't judge forward/backward distance precisely; a few cm look nearly identical in the image.
2. **Open-loop action chunks.** ACT executes ~100 actions (~3 s) per prediction, so it doesn't notice a missed grasp until the chunk ends.
3. **Operator's hand in frame.** The leader arm and my hand were visible during recording but absent during testing, so the policy saw a different scene.
4. **Idle pauses at episode start.** Several demos began with a short pause. Re-planning every 20 steps (`--policy.n_action_steps=20`) made the arm barely move, consistent with the policy having learned "wait at the start pose."

## Problems I ran into (and fixes)

| Problem | Fix |
|---|---|
| Moved the `lerobot` folder, which broke the editable install | Moved it back to the path shown by `pip show lerobot` |
| First batch accidentally recorded at 10 fps (jerky motion) | Deleted and re-recorded everything at 30 fps |
| `--resume` failed: "requires an explicit root directory" | Added `--dataset.root=$HOME/.cache/huggingface/lerobot/...` |
| CUDA out of memory on T4 (1080p images, batch 8) | Batch size 4 + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Colab free GPU limit stopped training | Saved checkpoints to the Hub every 5k steps; resumed on Kaggle |
| Kaggle's preinstalled `transformers` broke LeRobot | Installed LeRobot's pinned extras: `pip install -e ".[dataset,peft]"` |
| `optimizer_fused` not valid for ACTConfig when deploying | Model trained with a newer LeRobot; removed that training-only field from `config.json` |
| `lerobot-record` no longer accepts `--policy.path` | Newer LeRobot moved deployment to `lerobot-rollout` |


## v2: what I changed
- [x] Added a **wrist camera** for close-up grasp precision (front + wrist, 640×480 @ 30 fps)
- [x] Kept the leader arm and my hands **out of the front camera's view** (a little intervention in a few episodes)
- [x] Started moving **immediately** in each episode
- [x] Recorded at **640×480** instead of 1080p (training is ~3× faster and no longer runs out of GPU memory)
- [x] Included a few **recovery demos** (miss the grasp, then re-grasp)
- [ ] Compare v1 vs v2 from the same positions — *partly done: 19 trials of v2, v1 not re-tested on the same spots*

**v2 dataset:** 61 episodes, 49,461 frames → [adikns/snack_pickplace_v2_clean](https://huggingface.co/datasets/adikns/snack_pickplace_v2_clean)
**v2 model:** trained from scratch for 50,000 steps on a Kaggle T4 (~8 h, batch 8, mixed precision), final loss ≈ 0.086 → [adikns/act_snack_v2_kaggle](https://huggingface.co/adikns/act_snack_v2_kaggle) (`checkpoints/050000`)

![v2 policy rollout](media/rollout_v2.gif)

## v2 results
19 real-robot trials, 45–60 s each, snack placed at different positions:

| Result | Count |
|---|---|
| Success (snack in bowl) | **6 / 19 (≈ 32%)** |
| Success with my help (I nudged the snack) | 1 |
| Failed | 12 (most were close: touched or briefly lifted the snack) |

v1 never completed a grasp, so the wrist camera was a clear improvement.

**Grip pads:** many early failures were the snack slipping out of the gripper. I glued rubber pads (cut from a drawer liner) onto the gripper fingers:

| | Trials | Successes |
|---|---|---|
| No pads | 1–5 | 1 / 5 (20%) |
| With pads | 6–18 | 5 / 13 (≈ 38%) |

A small sample, but a cheap physical fix roughly doubled the success rate.

**Failure patterns from my notes:**
- **Position matters most:** successes were in the middle, at the starting position, and near the bowl. The far and right-edge positions mostly failed, probably because I had fewer demos there and the front camera judges depth worse far away.
- **"Gripped only the surface":** the gripper often closed 1–2 cm too high on the flat cookie.
- **Dropped after lifting:** grip strength is limited (LeRobot limits gripper torque to protect the servo).
- **It retries on its own:** after a miss it often reached again, and one trial succeeded on a later attempt.
- **Blind zone near the base:** there the arm blocks the front camera and the wrist camera can't see below the fingers.

## v2.5: targeted fine-tuning
To fix those failures, I recorded **20 extra demos** aimed at them (8 far/edge positions, 4 near the base, 4 low/firm grips, 4 recovery demos), merged them with v2 (**81 episodes, 68,144 frames**), and **fine-tuned from the v2 model** for 15,000 steps on the lab's RTX 2080 Ti (~53 min, about 3× faster than Kaggle).

![v2.5 fine-tuning loss](media/v25_loss.png)

The training loss went down the whole time (0.131 → 0.084), but the robot didn't agree:

| Checkpoint | Real robot (quick tests) |
|---|---|
| 5,000 steps | grabbed, but struggled |
| **10,000 steps** | **grabbed best** |
| 15,000 steps | could not grab at all |

Comparing v2 and v2.5 (10k) under the same lighting, v2 was slightly better and overall there was little difference. These were quick, informal tests (a few trials each, some in direct sunlight), not a rigorous evaluation.

**Why v2.5 didn't help (my best guesses):**
- **Overfitting:** after ~10k steps the model kept getting better at copying the demos (lower loss) but worse on the real robot.
- **Recovery demos:** in those I opened the gripper on purpose to drop the snack, which may have taught it to let go.
- **Diminishing returns:** the remaining failures seem to come from the setup (flat object, weak grip, camera placement), not from too little data.

## What I learned
- A **wrist camera** made the difference between "almost" and actually grasping.
- **Cheap physical fixes** (rubber grip pads) can matter as much as more data.
- **Lower training loss ≠ a better robot.** I'll evaluate several checkpoints instead of assuming the last one is best.
- Vision policies are **very sensitive to lighting**: direct sunlight noticeably hurt both models.
- On a **shared GPU machine**, too many data-loader workers can use up all the RAM and freeze it (it happened to me). Use 1–2 workers and watch `free -h`.

## Problems in v2 / v2.5 (and fixes)
| Problem | Fix |
|---|---|
| Resuming a recording failed with a 404 | The first batch never saved (empty folder); removed it and re-recorded batch 1 |
| Lab GPU machine froze during training (RAM at 98%) | Too many data-loader workers; now `--num_workers=1-2 --prefetch_factor=2` |
| Camera error `failed to set fps=30 (actual_fps=15)` | Low light / USB bandwidth; more light, separate USB ports |
| Merging datasets crashed (`non monotonically increasing dts`) | `--operation.concatenate_videos=false` keeps video files separate |
| `Driver/library version mismatch` on the lab GPU | The NVIDIA driver had been updated; the machine needed a restart |
| `git` not installed on the lab machine (no sudo) | `conda install -c conda-forge git` inside my own environment |

## Next steps
Instead of recording more demos, I'm switching to **classical robotics**: forward and inverse kinematics plus wrist-camera **visual servoing** (detect the object, center it in the image, then grasp). No demonstrations needed, and it will be interesting to compare with the learned ACT policy.

## Repository contents
```
README.md            this file
commands.md          every command used, in order
training.ipynb       Kaggle training notebook (uses Kaggle Secrets, no tokens in code)
my_v25_analysis.py   my script: parses the v2.5 training log and plots the loss
media/               setup photo, rollout GIFs, loss curves
```

## Acknowledgements
Built with [LeRobot](https://github.com/huggingface/lerobot) and the SO-101 open-source arm design.
