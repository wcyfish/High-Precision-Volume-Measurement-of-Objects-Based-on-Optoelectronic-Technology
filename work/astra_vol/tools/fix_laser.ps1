#Requires -RunAsAdministrator
<#
重启 Orbbec Astra Pro 的 USB 复合设备，用于恢复“深度全 0”（红外散斑激光熄灭）。
只对复合父设备（InstanceId 不以 &MI_ 结尾）做 Disable/Enable，不动 MI_00/01 子接口。
需要管理员权限；运行后等 3~5 秒设备重新枚举，再采集即可。
#>
$ErrorActionPreference = 'Stop'
$logPath = Join-Path $PSScriptRoot 'fix_laser.log'
Start-Transcript -Path $logPath -Force | Out-Null

$targets = Get-PnpDevice -PresentOnly |
    Where-Object { $_.InstanceId -like 'USB\VID_2BC5&PID_0403\*' -and $_.InstanceId -notlike '*&MI_*' }

if (-not $targets) {
    Write-Error '没找到 Astra Pro 的复合设备（USB\VID_2BC5&PID_0403\...）。请先插好相机。'
}

foreach ($d in $targets) {
    Write-Host "重启 $($d.InstanceId) [$($d.FriendlyName)]"
    Disable-PnpDevice -InstanceId $d.InstanceId -Confirm:$false
    Start-Sleep -Seconds 4
    Enable-PnpDevice -InstanceId $d.InstanceId -Confirm:$false
}
Start-Sleep -Seconds 3

Get-PnpDevice -PresentOnly |
    Where-Object { $_.InstanceId -like 'USB\VID_2BC5*' } |
    Format-Table Status, Class, FriendlyName -AutoSize

Write-Host "日志: $logPath"
Stop-Transcript | Out-Null