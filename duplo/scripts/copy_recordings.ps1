# copy_recordings.ps1  (run on the LAPTOP)  -  4 Dec 2026
# Copies EVERY robot recording on this laptop to one folder on a thumb drive (or any folder), in one layout,
# then counts the takes on both sides. Nothing on the laptop is moved or changed.
#
#   powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\copy_recordings.ps1" -Drive E:
#   (or -Dest "D:\some\folder")
#
# Run it again after new recordings are copied to the laptop (e.g. right teal / red): robocopy only adds
# what is new or changed. Needs ~20 GB free on the drive (4 Dec). The packed .tar copies made for the
# bucket are NOT copied (same takes as the folders).
param([string]$Drive = "", [string]$Dest = "")

if (-not $Dest) {
    if (-not $Drive) { throw "Give -Drive E: (the thumb drive letter) or -Dest <folder>" }
    $Dest = Join-Path ($Drive.TrimEnd('\') + '\') "StationLite_recordings"
}
$LS = "C:\intern\Lego Sorting"
$ST = "C:\intern\Lumos Stationlite"
$AR = "$LS\_archive\review_20261204\not_for_boxes"

# what -> where on the drive. Folders are copied whole (takes + manifests); files are copied as they are.
$Sets = @(
    @{ Name = "1_cork_pad (DUPLO pick onto the cork pad, 20-27 Nov: right 102, left 64, middle 20)";
       Src = "$ST\duplo_demos";                     Dst = "1_cork_pad\duplo_demos" },
    @{ Name = "2_boxes / left yellow -> middle box (1 Dec, 30)";
       Src = "$LS\yellow_slice_left_demos";         Dst = "2_boxes\left_yellow_slice" },
    @{ Name = "2_boxes / left teal -> right box + red -> left box (3 Dec, 60)";
       Src = "$LS\left_colour_demos";               Dst = "2_boxes\left_teal_red" },
    @{ Name = "2_boxes / right arm yellow, teal, red (4 Dec on)";
       Src = "$LS\right_colour_demos";              Dst = "2_boxes\right_colours" },
    @{ Name = "3_wooden_block (35 wooden-block demos, 27 Oct)";
       Src = "$AR\review_20261027\episodes";        Dst = "3_wooden_block\episodes" },
    @{ Name = "3_wooden_block (raw_block_v1 packed recordings)";
       Src = "$ST\tools\modal\raw_block_v1.tar.gz"; Dst = "3_wooden_block" },
    @{ Name = "4_act_pen_container (Oct ACT pick-and-place recordings, packed)";
       Src = "$AR\Oct 19 Pick and Place ACT Demo\20261013_task_put_in_pen_container.tar.gz"; Dst = "4_act_pen_container" },
    @{ Name = "5_pilot (one pilot take, 20 Nov)";
       Src = "$AR\pilot";                           Dst = "5_pilot" }
)

New-Item -ItemType Directory -Force $Dest | Out-Null
$rows = @(); $bad = 0
foreach ($s in $Sets) {
    $to = Join-Path $Dest $s.Dst
    if (-not (Test-Path -LiteralPath $s.Src)) { Write-Host "SKIP (not on this laptop): $($s.Src)"; continue }
    Write-Host "`n== $($s.Name)"
    if ((Get-Item -LiteralPath $s.Src).PSIsContainer) {
        robocopy $s.Src $to /E /R:1 /W:1 /NP /NFL /NDL | Select-String "Dirs :|Files :|Bytes :" | ForEach-Object { "   " + $_.Line.Trim() }
        if ($LASTEXITCODE -ge 8) { $bad++; Write-Host "   COPY ERRORS (robocopy code $LASTEXITCODE)" }
        $n1 = (Get-ChildItem -LiteralPath $s.Src -Recurse -Directory -Filter "zc0_*").Count
        $n2 = (Get-ChildItem -LiteralPath $to -Recurse -Directory -Filter "zc0_*").Count
        $ok = $n2 -ge $n1
        if (-not $ok) { $bad++ }
        Write-Host "   takes: laptop $n1, drive $n2 $(if ($ok) {'OK'} else {'MISSING TAKES'})"
        $rows += "| $($s.Dst) | $n2 takes | $($s.Name) |"
    } else {
        $f = Get-Item -LiteralPath $s.Src
        robocopy $f.DirectoryName $to $f.Name /R:1 /W:1 /NP /NFL /NDL | Out-Null
        if ($LASTEXITCODE -ge 8) { $bad++; Write-Host "   COPY ERROR (robocopy code $LASTEXITCODE)" }
        $c = Get-Item -LiteralPath (Join-Path $to $f.Name) -ErrorAction SilentlyContinue
        $ok = $c -and $c.Length -eq $f.Length
        if (-not $ok) { $bad++ }
        Write-Host "   $($f.Name): $([math]::Round($f.Length/1MB)) MB $(if ($ok) {'OK'} else {'NOT COPIED'})"
        $rows += "| $($s.Dst)\$($f.Name) | $([math]::Round($f.Length/1MB)) MB packed | $($s.Name) |"
    }
}

$index = @"
# Station Lite robot recordings (copied $(Get-Date -Format "yyyy-MM-dd HH:mm"))

One take = one ``zc0_touch_<date>_<time>_...`` folder (data.json + camera pictures), as the robot's
``lumosteleop collect`` saved it. Manifests (.csv) next to the takes say which checklist row each take is.

| Folder | Size | What |
| --- | --- | --- |
$($rows -join "`n")

Task numbers on the robot: 12 cork-pad right, 13 cork-pad left, 15 left yellow -> middle box,
19 left teal -> right box, 20 left red -> left box, 21-23 right yellow / teal / red into their boxes.
"@
[IO.File]::WriteAllText((Join-Path $Dest "INDEX.md"), $index, (New-Object Text.UTF8Encoding $false))
$total = (Get-ChildItem -LiteralPath $Dest -Recurse -Directory -Filter "zc0_*").Count
Write-Host "`nDone: $Dest  ($total takes, INDEX.md written)"
if ($bad) { Write-Host "$bad problem(s) above: run the script again; if it repeats, tell Claude." } else { Write-Host "All copied and counted OK." }

