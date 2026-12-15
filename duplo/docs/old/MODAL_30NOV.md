# DUPLO models on Modal instead of the Google Cloud VM (30 Nov) - for VICTOR to run on HIS Modal account

Why: the VM keeps logging out / stopping. Modal runs the model only while the robot asks it (a GPU container
starts on the first request, stops 10 min after the last one), so there is no VM to keep alive.

How: the teacher's own way (`station-lite\docs\MODAL_DEPLOYMENT_GUIDE.md`): a Modal container runs HIS
`station_lite_smolvla_right7_server.py` unchanged, the checkpoint sits on a Modal Volume. Ours:
`modal\modal_duplo_server.py` (two models: right + left), no laptop proxy (the robot has internet and calls the
https URL directly). Robot side: `start_duplo.sh` takes `DUPLO_RIGHT_URL` / `DUPLO_LEFT_URL`; without them it uses
the VM as before.

Training still needs a GPU machine: keep the VM for the middle-strip training (TRAIN_MIDDLE_30NOV.md).

---

## A. Checkpoints: VM -> laptop (once per model)
Only `pretrained_model` is needed (not the training state).

1. VM (browser SSH): pack both models
```bash
cd ~ && tar -C ~/smolvla/outputs/duplo_right7_10k/checkpoints/010000 -cf ~/duplo_right7_10k.tar pretrained_model && tar -C ~/smolvla/outputs/duplo_left_10k/checkpoints/010000 -cf ~/duplo_left_10k.tar pretrained_model && ls -lh ~/duplo_*_10k.tar
```
2. Same SSH window: **Download file** (top right, next to Upload file), path `/home/<VM_USER>/duplo_right7_10k.tar`,
   then again for `/home/<VM_USER>/duplo_left_10k.tar`. Save both in `C:\intern\Lego Sorting\models\`.
3. Laptop (PowerShell): unpack
```powershell
cd "C:\intern\Lego Sorting\models"; mkdir duplo_right7_10k, duplo_left_10k -Force; tar -xf duplo_right7_10k.tar -C duplo_right7_10k; tar -xf duplo_left_10k.tar -C duplo_left_10k; dir duplo_right7_10k\pretrained_model, duplo_left_10k\pretrained_model
```
   Each should list `config.json`, `model.safetensors`, `policy_preprocessor.json`, ...

## B. Modal account (Victor)
Run C-G on Victor's own Modal account (`modal token new` signs in; GPU time is charged to that account).
The checkpoints from A go to Victor (the two .tar files, ~1-2 GB each, or Victor pulls them from the VM / bucket).
Paths below are on the laptop that runs `modal`; Victor uses his own folder.

## C. Upload the checkpoints to a Modal Volume (laptop)
```powershell
modal volume put duplo-models "C:\intern\Lego Sorting\models\duplo_right7_10k\pretrained_model" /duplo_right7_10k/pretrained_model
```
```powershell
modal volume put duplo-models "C:\intern\Lego Sorting\models\duplo_left_10k\pretrained_model" /duplo_left_10k/pretrained_model
```
(the volume is created by the first deploy; if `put` says it does not exist: `modal volume create duplo-models` first)
Check: `modal volume ls duplo-models /duplo_right7_10k/pretrained_model`

## D. Deploy (laptop)
```powershell
modal deploy "C:\intern\Lego Sorting\modal\modal_duplo_server.py"
```
It prints two URLs, like `https://<name>--duplo-models-serve-right.modal.run` and `...-serve-left.modal.run`.
The first deploy builds the image (~5-10 min). Deployed = it stays available; the laptop can be off.

## E. Check it answers (laptop; first time ~2-3 min while the GPU starts and the backbone downloads)
```powershell
curl.exe -s -m 300 https://<name>--duplo-models-serve-right.modal.run/health
```
Look for `"device": "cuda"`, `"checkpoint": "/__modal/volumes/.../duplo_right7_10k/pretrained_model"`. Same for left.

## F. Robot
Laptop (yours, as always): `powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\duplo.ps1" open` (copies the new
start_duplo.sh). Robot (one line, your two URLs):
```bash
DUPLO_RIGHT_URL=https://<name>--duplo-models-serve-right.modal.run DUPLO_LEFT_URL=https://<name>--duplo-models-serve-left.modal.run bash ~/smolvla/src/start_duplo.sh both
```
Then the dashboard as always. Watch the first picks: Modal's GPUs are usually in the US, so each model answer may
take ~0.2-0.4 s longer than from the Singapore VM. If the arm stops and waits between chunks more than before,
tell me (Modal can pin a region on some plans: `region=` in modal_duplo_server.py).

## G. Cost / stop
GPU time is charged only while a container runs (+10 min after the last request). Stop everything:
```powershell
modal app stop duplo-models
```
Back to the VM any time: start the robot WITHOUT the two URLs (and `bash ~/start_models.sh` on the VM).

## Later: the middle-strip model
After training on the VM: pack/download `duplo_left84_10k` like A, `modal volume put duplo-models ...
/duplo_left84_10k/pretrained_model`, deploy with `$env:DUPLO_LEFT_MODEL="duplo_left84_10k"; modal deploy ...`, robot:
`DUPLO_LEFT_MODEL=duplo_left84_10k DUPLO_LEFT_URL=... DUPLO_RIGHT_URL=... bash ~/smolvla/src/start_duplo.sh both`.
