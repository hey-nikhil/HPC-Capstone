# system_baseline_win.ps1: read-only Windows-side inventory. Changes nothing.
# Called by system_baseline.sh (via powershell.exe) or run directly:  powershell -NoProfile -File system_baseline_win.ps1
$ErrorActionPreference = 'SilentlyContinue'
function H($t) { "`n== $t" }

H "Machine"
$cs = Get-CimInstance Win32_ComputerSystem
"{0} {1}, RAM {2:N1} GB" -f $cs.Manufacturer, $cs.Model, ($cs.TotalPhysicalMemory/1GB)
(Get-CimInstance Win32_Processor | % { "{0}  cores={1} threads={2} maxMHz={3}" -f $_.Name,$_.NumberOfCores,$_.NumberOfLogicalProcessors,$_.MaxClockSpeed })
(Get-CimInstance Win32_BIOS | % { "BIOS {0} {1}" -f $_.SMBIOSBIOSVersion, $_.ReleaseDate })
"OS: " + (Get-CimInstance Win32_OperatingSystem).Caption + " " + (Get-CimInstance Win32_OperatingSystem).BuildNumber

H "Power source (BatteryStatus 2 = on AC; 1 = on battery)"
Get-CimInstance Win32_Battery | % { "BatteryStatus={0} charge={1}%" -f $_.BatteryStatus,$_.EstimatedChargeRemaining }

H "Windows power plan"
powercfg /getactivescheme
"-- CPU max state / boost mode / PCIe ASPM (AC values)"
foreach ($s in @(@('SUB_PROCESSOR','PROCTHROTTLEMAX'),@('SUB_PROCESSOR','PERFBOOSTMODE'),@('SUB_PCIEXPRESS','ASPM'))) {
  "{0}/{1}: " -f $s[0],$s[1] + ((powercfg /query SCHEME_CURRENT $s[0] $s[1] | Select-String 'Current AC').Line.Trim())
}

H "ASUS software (Armoury Crate mode lives here; the GUI is the only reliable place to read it)"
Get-Service | ? { $_.Name -match 'ArmouryCrate|AsusAppService|ASUSOptimization|ASUSSystemAnalysis|ROG Live|LightingService' } | % { "{0,-32} {1}" -f $_.Name,$_.Status }
"Windows plan names Armoury Crate maps modes to: Silent / ASUS Recommended (Performance) / Turbo"

H "GPUs (Windows view)"
Get-CimInstance Win32_VideoController | % { "{0}  driver={1}  refresh={2}Hz  res={3}x{4}" -f $_.Name,$_.DriverVersion,$_.CurrentRefreshRate,$_.CurrentHorizontalResolution,$_.CurrentVerticalResolution }
"HAGS (HwSchMode 2=on, 1=off): " + (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers').HwSchMode

H "nvidia-smi (Windows driver, WDDM)"
nvidia-smi --query-gpu=name,driver_version,driver_model.current,pstate,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,power.default_limit,power.max_limit,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks_event_reasons.active --format=csv
"-- throttle / power / clock detail"
nvidia-smi -q -d PERFORMANCE,POWER,CLOCK | Select-String -Pattern 'Performance State|Idle  |SW Power Cap  |HW Slowdown  |HW Thermal|HW Power Brake|SW Thermal Slowdown  |Reliability|Board Limit|Current Power Limit|Default Power Limit|Max Power Limit|Graphics  |Memory  ' | % { $_.Line.Trim() } | Select-Object -First 30
"-- processes holding the GPU"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
(nvidia-smi | Select-String 'C\+G|  G  |  C  ' | % { $_.Line.Trim() })

H "Top CPU processes (background load that steals CPU/RAM/GPU)"
Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Name,@{n='CPU_s';e={[int]$_.CPU}},@{n='WS_MB';e={[int]($_.WorkingSet64/1MB)}} | Format-Table -AutoSize | Out-String -Width 120

H "WSL config"
$cfg = Join-Path $env:USERPROFILE '.wslconfig'
if (Test-Path $cfg) { Get-Content $cfg } else { ".wslconfig: not present (WSL defaults: 50% of RAM, all logical CPUs, swap 25% of RAM)" }
wsl.exe --version 2>$null | ForEach-Object { $_ -replace "`0","" } | Where-Object { $_.Trim() }
