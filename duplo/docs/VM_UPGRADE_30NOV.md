# Upgrade the VM: Spot (4 h limit) -> Standard (30 Nov)

Why: `vla-instance` is a **Spot** VM with a **4-hour time limit**; it stops itself and Google can take it back any
time. "Spot" cannot be changed on an existing VM ("Choice is permanent"), so we make a **Standard copy of its disk**
and give the new VM the **same external IP** (the robot scripts use it, nothing else changes). The teacher agreed.

Cost: Standard is roughly 3x the Spot price per hour (exact estimate on the VM's Edit page); you pay only while it
runs, so stop it when done for the day. Time: ~20-30 min.

All commands run in **Cloud Shell** (Google Cloud page, the `>_` icon top right). Run them one block at a time.
If a block prints an error, stop and send it.

---

## 1. Read the old VM's settings into variables (the VM must be RUNNING for the IP step)
Start `vla-instance` first if it is stopped. Then:
```bash
V=vla-instance
Z=$(gcloud compute instances list --filter="name=$V" --format="value(zone.basename())"); R=${Z%-*}
MT=$(gcloud compute instances describe $V --zone $Z --format="value(machineType.basename())")
DISK=$(gcloud compute instances describe $V --zone $Z --format="value(disks[0].source.basename())")
SIZE=$(gcloud compute disks describe $DISK --zone $Z --format="value(sizeGb)")
DTYPE=$(gcloud compute disks describe $DISK --zone $Z --format="value(type.basename())")
IP=$(gcloud compute instances describe $V --zone $Z --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
AC=$(gcloud compute instances describe $V --zone $Z --format="value(networkInterfaces[0].accessConfigs[0].name)")
TAGS=$(gcloud compute instances describe $V --zone $Z --format="value(tags.items)" | tr ';' ',')
SA=$(gcloud compute instances describe $V --zone $Z --format="value(serviceAccounts[0].email)")
SCOPES=$(gcloud compute instances describe $V --zone $Z --format="value(serviceAccounts[0].scopes)" | tr ';' ',')
echo "zone=$Z region=$R machine=$MT disk=$DISK ${SIZE}GB $DTYPE ip=$IP ac=$AC tags=$TAGS sa=$SA"; echo "scopes=$SCOPES"
```
Check: machine `g2-standard-8`, an IP, a disk name, size ~200 GB. **Keep this Cloud Shell tab open** (the variables
live in it; if it closes, run block 1 again).

## 2. Keep the IP: make it static (while the VM runs)
```bash
gcloud compute addresses create vla-ip --region=$R --addresses=$IP && gcloud compute addresses list --filter="name=vla-ip"
```
Status should be `IN_USE`. (A static IP costs a little while it is not attached to a running VM.)

## 3. Stop the old VM, snapshot its disk (the backup of everything)
```bash
gcloud compute instances stop $V --zone $Z && gcloud compute snapshots create vla-snap-30nov --source-disk=$DISK --source-disk-zone=$Z && gcloud compute snapshots list --filter="name=vla-snap-30nov"
```
Snapshot takes a few minutes. Status `READY` = done.

## 4. New disk from the snapshot
```bash
gcloud compute disks create vla-standard-disk --source-snapshot=vla-snap-30nov --zone=$Z --size=${SIZE}GB --type=$DTYPE
```

## 5. Move the IP from the old VM to the new one
```bash
gcloud compute instances delete-access-config $V --zone $Z --access-config-name="$AC"
```
(The old VM stays, stopped, without an external IP. Nothing is deleted.)

## 6. Create the Standard VM (same machine, GPU, tags, account, IP; no time limit)
```bash
gcloud compute instances create vla-standard --zone=$Z --machine-type=$MT --accelerator=type=nvidia-l4,count=1 --disk=name=vla-standard-disk,boot=yes,auto-delete=no --provisioning-model=STANDARD --maintenance-policy=TERMINATE --restart-on-failure --address=$IP --tags=$TAGS --service-account=$SA --scopes=$SCOPES
```
- `ZONE_RESOURCE_POOL_EXHAUSTED` / "not enough resources": no free L4 in that zone right now; try again later
  (the old VM is still there: block 9 puts the IP back on it).

## 7. Check the new VM
Google Cloud page -> VM instances -> `vla-standard` -> **SSH**, then:
```bash
curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/scheduling/?recursive=true"; echo; nvidia-smi | head -12; ls ~/smolvla/outputs ~/smolvla/data
```
Expect `"preemptible":"FALSE"`, `"automaticRestart":"TRUE"`, the L4 in `nvidia-smi`, and your models + data
(`duplo_right7_10k`, `duplo_left_10k`, `duplo_left7_84`, `raw_left`, ...). Your home folder name is the same.

Then as always: `bash ~/start_models.sh`, robot `bash ~/smolvla/src/start_duplo.sh both` (same IP, nothing to change).
Training: TRAIN_MIDDLE_30NOV.md step 5 (still inside tmux).

## 8. Later (a few days, once happy): remove the old VM
```bash
gcloud compute instances delete vla-instance --zone $Z --keep-disks=all
```
Then, if you no longer need them: the old disk (`gcloud compute disks delete $DISK --zone $Z`) and the snapshot
(`gcloud compute snapshots delete vla-snap-30nov`). Each costs a little per month while kept.

## 9. Undo (if step 6 failed or something is wrong)
```bash
gcloud compute instances delete vla-standard --zone $Z --keep-disks=all; gcloud compute instances add-access-config $V --zone $Z --access-config-name="$AC" --address=$IP && gcloud compute instances start $V --zone $Z
```
The old Spot VM is back with the same IP.

---

**Notes**
- The startup script / metadata of the old VM (e.g. the teacher's model that starts at boot) is not copied; add it
  again under Edit -> Metadata if you want it (RUN_COMMANDS.md has the startup-script text).
- To stop paying for the GPU: stop `vla-standard` at the end of the day (the static IP stays reserved).
