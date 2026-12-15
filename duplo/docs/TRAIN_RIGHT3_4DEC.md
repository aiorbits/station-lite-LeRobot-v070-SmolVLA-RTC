# Train the 3-colour RIGHT model (recorded 4 Dec, trained 5 Dec 2026)

The right-arm twin of `TRAIN_LEFT3_3DEC.md`: one right-arm model for all three colours, 30 yellow (middle box,
task 21), 30 teal (right box, task 22) and 30 red (left box, task 23), **each demo with its own sentence**
(`--own-sentence`). It starts from the cork-pad right model `duplo_right7_10k` (010000) and runs 45k steps with a
checkpoint every 5k. The new model is `right3_45k`.

Same converter and trainer as left3, now with `--arm right` (5 Dec add-on; default stays `left`, so the left
commands are unchanged). They were checked against the teacher's `convert_right_only_dataset.py`, which made the
`duplo_right7_10k` data: same state, same gripper scale, same action clip. Only the names change:
`cam_right_wrist`, `right_joint`/`right_gripper`, `actions.right_arm.pose`, `cam_right_wrist -> camera2`.

Uploads (laptop `C:\intern\Lego Sorting\upload\`):
- `yellow_right_20261204.tar`, `teal_right_20261204.tar`, `red_right_20261204.tar`: 30 takes each.
- `right3_tools.tar`: converter, trainer, `build_right_colour_manifest.py`, and the 90-row
  `right_colour_manifest.csv`, all checked: 90 OK, right arm, 3 sentences.

## 1. Laptop: upload to the bucket
In the Google Cloud page, go to Cloud Storage -> `vla-duplo-data` -> Upload files, and upload the 3 tars plus
`right3_tools.tar`.

## 2. VM: copy in and unpack
```bash
mkdir -p ~/rightc/raw && cd ~/rightc && for f in yellow_right_20261204.tar teal_right_20261204.tar red_right_20261204.tar right3_tools.tar; do [ -f $f ] || gcloud storage cp gs://vla-duplo-data/$f .; done && for c in yellow teal red; do tar -xf ${c}_right_20261204.tar -C raw; done && tar -xf right3_tools.tar && ls raw/20261204/*/ | grep -c zc0 && ls -d ~/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model
```
This should print **90**, then the start model's folder. If the folder is "No such file", find the right
cork-pad model with `ls ~/smolvla/outputs/` and tell Claude.

## 3. VM: disk space (about 45 GB needed: about 21 GB for the dataset plus about 21 GB of cache)
```bash
df -h ~
```
If less than about 50 GB is free, clear the cache first. The cache can be rebuilt; it only holds unpacked copies of
old datasets.
```bash
rm -rf ~/smolvla/.hf_cache/datasets && df -h ~
```

## 4. VM: convert (about 20-30 min, inside tmux)
```bash
tmux new -A -s train
```
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && python ~/rightc/right3_tools/convert_left_only_dataset.py --arm right --manifest ~/rightc/right3_tools/right_colour_manifest.csv --raw ~/rightc/raw --split train --out ~/smolvla/data/right3_90/train --repo-id local/right3_90 --expect 90 --own-sentence
```
It ends with `Converted 90 train episodes / ... frames`. Check that it is the right arm and that it has the 3
sentences:
```bash
python -c "import json; p=json.load(open('$HOME/smolvla/data/right3_90/train/station_lite_provenance.json')); print(p['view_version'], p['task_text'])" && grep -o 'cam_[a-z_]*wrist' ~/smolvla/data/right3_90/train/meta/info.json | sort -u
```
It should print `station_lite_duplo_right7_v1`, the 3 sentences (yellow middle, teal right, red left), and
`cam_right_wrist`.

## 5. VM: train (inside the same tmux)
Do a dry run first. It only prints the command, which should contain `cam_right_wrist` and `duplo_right7_train90`:
```bash
export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/right3_90/train SMOLVLA_BASE_SNAPSHOT=~/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model && python ~/rightc/right3_tools/train_left_duplo.py --arm right --episodes 90 --steps 45000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/right3_45k --dry-run
```
Then do the real run:
```bash
python ~/rightc/right3_tools/train_left_duplo.py --arm right --episodes 90 --steps 45000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/right3_45k 2>&1 | tee ~/train_right3.log
```
To leave tmux, press Ctrl+B then D. Note the time of the first checkpoints:
```bash
ls -la --time-style=+%H:%M ~/smolvla/outputs/right3_45k/checkpoints/
```

**If the VM stopped** (Spot), start it again and resume:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache && lerobot-train --config_path=$(ls -d ~/smolvla/outputs/right3_45k/checkpoints/0* | tail -1)/pretrained_model/train_config.json --resume=true
```

## 6. Done: back up the model
```bash
ls ~/smolvla/outputs/right3_45k/checkpoints/ && gcloud storage cp -r ~/smolvla/outputs/right3_45k gs://vla-duplo-data/models/
```

## 7. Before testing on the robot (Claude, laptop)
The right arm's red drops reach y = 0.396, and its midline guard is +0.310. `duplo_client.py` therefore still needs
`MODEL_DROP_BOXES["right_colours"]`: the carry/drop area from the 90 takes is min [0.229, 0.073, 0.162] and max
[0.47, 0.396, 0.317], with the midline at about +0.406. This is needed only for testing, not for training. Then
serve `right3_45k` 045000 on 8011 and test it standalone, about 10 runs per colour.
