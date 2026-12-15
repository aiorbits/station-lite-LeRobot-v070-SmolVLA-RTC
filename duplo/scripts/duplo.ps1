# duplo.ps1  (run on the LAPTOP, from any folder)
#   .\duplo.ps1 go       10 Dec: THE ONE COMMAND (VM models must be up first). Copies the code, opens ONE robot window that
#                        runs start_duplo.sh all with the 9 Dec switches (HOLD_STILL, BOX_SPEED 0.3, RISE, SKIP_HOME) + the
#                        tunnel, then opens the dashboard. Arm goes Home after every brick instead:  .\duplo.ps1 go -GoHome
#   .\duplo.ps1 start both   7 Dec: EVERYTHING in one go: copy the code, start the cameras + dashboard on the robot, open the
#                        browser. both|right|left = cork pad, sort = the 3 boxes (left arm), sortboth = the 3 boxes with both arms, mock = no arm motion.
#                        all = ONE dashboard, both arms, with the Cork pad | Container button
#                        Ctrl+C in the robot window stops it (the arm finishes its brick, then both arms go Home)
#   .\duplo.ps1 open     copy the latest code to the robot, open the tunnel, open the dashboard in the browser
#                        (waits until the robot's dashboard answers, so you can run this first)
#   .\duplo.ps1 copy     only copy the code to the robot
#   .\duplo.ps1 logs     copy the newest run folder + run_panel.log into Lego Sorting\logs
#   .\duplo.ps1 close    close the tunnel
# If Windows refuses to run scripts:  powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\duplo.ps1" open
param([ValidateSet("go", "start", "open", "copy", "logs", "close")][string]$Action = "open",
      [ValidateSet("both", "right", "left", "sort", "sortboth", "mock", "all")][string]$Mode = "both",
      [switch]$GoHome)

$Robot = "lumos@192.168.0.101"
$Root  = "C:/intern/Lego Sorting"
$Port  = 8096
$Files = @("duplo_dashboard.html", "duplo_boxes.html", "duplo_panel.py", "duplo_bridge.py", "duplo_client.py", "duplo_aim.py",
           "duplo_recognize.py", "duplo_detect.py", "duplo_container.py", "duplo_container_move.py",
           "duplo_dual_client.py", "duplo_container_hybrid.py") | ForEach-Object { "$Root/tools/$_" }
$Files += "$Root/scripts/start_duplo.sh", "$Root/scripts/duplo_up.sh"

function Copy-Code {
    Write-Host "Copying the code to the robot..."
    # 14 Dec: the .sh files had turned to Windows line endings again (robot: "syntax error near unexpected token
    # `newline'" in duplo_up.sh). Bash needs plain LF, so they are fixed here before every copy.
    foreach ($sh in ($Files | Where-Object { $_ -like "*.sh" })) {
        $t = [IO.File]::ReadAllText($sh)
        if ($t.Contains("`r")) {
            [IO.File]::WriteAllText($sh, $t.Replace("`r`n", "`n").Replace("`r", "`n"))
            Write-Host "  fixed Windows line endings in $(Split-Path $sh -Leaf)"
        }
    }
    scp @Files "${Robot}:~/smolvla/src/"
    if ($LASTEXITCODE -ne 0) { throw "Copy failed: is the robot on and the cable in? (ping 192.168.0.101)" }
    Write-Host "Code copied."
}

function Stop-Tunnel {
    Get-CimInstance Win32_Process -Filter "Name='ssh.exe'" |
        Where-Object { $_.CommandLine -match "${Port}:127.0.0.1:${Port}" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host "Closed the old tunnel." }
}

switch ($Action) {
    "go" {
        # 10 Dec: the same as "start all", plus the switches of the by-hand start that works (RUN_COMMANDS.md, 9 Dec)
        $Switches = "DUPLO_HOLD_STILL=1 DUPLO_BOX_SPEED=0.3 DUPLO_RISE=1"
        if (-not $GoHome) { $Switches += " DUPLO_SKIP_HOME=1" }
        Copy-Code
        Stop-Tunnel
        $win = Start-Process ssh -PassThru -WindowStyle Normal -ArgumentList ("-t -o LogLevel=ERROR -o ServerAliveInterval=15 " +
            "-L ${Port}:127.0.0.1:${Port} $Robot $Switches bash ~/smolvla/src/duplo_up.sh all")
        Write-Host "Robot window opened (all: $Switches)."
        Write-Host "  Answer its questions there (password, 'yes' to stop an old panel, Home). Waiting for the dashboard..."
        $ready = $false
        for ($i = 0; $i -lt 150; $i++) {
            if ($win.HasExited) { throw "The robot window closed before the dashboard was up. Run the command again and read that window." }
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/scenes" -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) { $ready = $true; break }
            } catch { }
            Start-Sleep -Seconds 2
        }
        if ($ready) {
            Start-Process "http://127.0.0.1:$Port"
            Write-Host "Dashboard open: http://127.0.0.1:$Port   Keep the robot window open; Ctrl+C there stops it."
        } else {
            Write-Host "The dashboard did not answer in 5 min: read the robot window (VM models not started?)."
        }
    }
    "start" {
        Copy-Code
        Stop-Tunnel
        # one ssh window = the tunnel AND the robot's own window (password, questions, messages, Ctrl+C)
        $win = Start-Process ssh -PassThru -WindowStyle Normal -ArgumentList ("-t -o LogLevel=ERROR -o ServerAliveInterval=15 " +
            "-L ${Port}:127.0.0.1:${Port} $Robot bash ~/smolvla/src/duplo_up.sh $Mode")
        Write-Host "Robot window opened ($Mode): type the password there if it asks. Waiting for the dashboard..."
        $ready = $false
        for ($i = 0; $i -lt 150; $i++) {
            if ($win.HasExited) { throw "The robot window closed before the dashboard was up. Run the command again and read that window." }
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/scenes" -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) { $ready = $true; break }
            } catch { }
            Start-Sleep -Seconds 2
        }
        if ($ready) {
            Start-Process "http://127.0.0.1:$Port"
            Write-Host "Dashboard open: http://127.0.0.1:$Port   Keep the robot window open; Ctrl+C there stops it."
        } else {
            Write-Host "The dashboard did not answer in 5 min: read the robot window (VM models not started?)."
        }
    }
    "copy" { Copy-Code }
    "close" { Stop-Tunnel }
    "logs" {
        $logs = "$Root/logs"
        $d = (ssh $Robot "ls -td ~/smolvla/logs/duplo_panel_* 2>/dev/null | head -1").Trim()
        if (-not $d) { throw "No dashboard runs found on the robot." }
        scp -r "${Robot}:$d" $logs
        scp "${Robot}:~/run_panel.log" $logs
        Write-Host "Copied $(Split-Path $d -Leaf) and run_panel.log to $logs"
    }
    "open" {
        Copy-Code
        Stop-Tunnel
        # own window, so a password prompt (if any) can be answered; leave it open while you work
        Start-Process ssh -ArgumentList "-N -L ${Port}:127.0.0.1:${Port} $Robot" -WindowStyle Normal
        Write-Host "Tunnel opened (its window must stay open). Waiting for the robot's dashboard..."
        Write-Host "  On the robot run:  bash ~/smolvla/src/start_duplo.sh both   (or right / left / mock)"
        $ready = $false
        for ($i = 0; $i -lt 150; $i++) {
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/scenes" -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) { $ready = $true; break }
            } catch { }
            Start-Sleep -Seconds 2
        }
        if ($ready) {
            Start-Process "http://127.0.0.1:$Port"
            Write-Host "Dashboard open: http://127.0.0.1:$Port   (teacher's page: http://127.0.0.1:$Port/classic)"
        } else {
            Write-Host "The dashboard did not answer in 5 min. Start it on the robot, then open http://127.0.0.1:$Port"
        }
    }
}
