# duplo.ps1  (run on the LAPTOP, from any folder)
#   .\duplo.ps1 open     copy the latest code to the robot, open the tunnel, open the dashboard in the browser
#                        (waits until the robot's dashboard answers, so you can run this first)
#   .\duplo.ps1 copy     only copy the code to the robot
#   .\duplo.ps1 logs     copy the newest run folder + run_panel.log into Lego Sorting\logs
#   .\duplo.ps1 close    close the tunnel
# If Windows refuses to run scripts:  powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\duplo.ps1" open
param([ValidateSet("open", "copy", "logs", "close")][string]$Action = "open")

$Robot = "lumos@<ROBOT_IP>"
$Root  = "C:/intern/Lego Sorting"
$Port  = 8096
$Files = @("duplo_dashboard.html", "duplo_panel.py", "duplo_bridge.py", "duplo_client.py", "duplo_aim.py",
           "duplo_recognize.py", "duplo_detect.py") | ForEach-Object { "$Root/tools/$_" }
$Files += "$Root/scripts/start_duplo.sh"

function Copy-Code {
    Write-Host "Copying the code to the robot..."
    scp @Files "${Robot}:~/smolvla/src/"
    if ($LASTEXITCODE -ne 0) { throw "Copy failed: is the robot on and the cable in? (ping <ROBOT_IP>)" }
    Write-Host "Code copied."
}

function Stop-Tunnel {
    Get-CimInstance Win32_Process -Filter "Name='ssh.exe'" |
        Where-Object { $_.CommandLine -match "${Port}:127.0.0.1:${Port}" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host "Closed the old tunnel." }
}

switch ($Action) {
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
