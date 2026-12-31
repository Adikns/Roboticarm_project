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

## v2 plan
- [ ] Add a **wrist camera** for close-up grasp precision
- [ ] Keep the leader arm and my hands **out of the front camera's view**
- [ ] Start moving **immediately** in each episode (no idle pause)
- [ ] Record at **640×480** (1080p made training GPU-bound and slow)
- [ ] Include **recovery demos** (miss the grasp, then re-grasp)
- [ ] Compare v1 vs v2 with **10 trials each** from the same snack positions

## Repository contents
```
README.md          this file
commands.md        every command used, in order
training.ipynb     Kaggle training notebook (uses Kaggle Secrets, no tokens in code)
media/             setup photo, teleop + rollout GIFs, loss curve
```

## Acknowledgements
Built with [LeRobot](https://github.com/huggingface/lerobot) and the SO-101 open-source arm design.
