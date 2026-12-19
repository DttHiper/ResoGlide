# Offline prerequisite check. Never install software or change system policy.
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitProcess -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw 'Use a Windows x64 host and 64-bit PowerShell.'
}
$id = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
$found = $false
foreach ($key in @("HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\$id",
                    "HKCU:\Software\Microsoft\EdgeUpdate\Clients\$id")) {
    $pv = Get-ItemPropertyValue -LiteralPath $key -Name pv -ErrorAction SilentlyContinue
    if ($pv -and $pv -match '^\d+\.\d+\.\d+\.\d+$' -and [version]$pv -gt [version]'0.0.0.0') {
        Write-Output "WebView2 Runtime $pv"
        $found = $true
    }
}
if (-not $found) {
    Write-Warning 'Install Microsoft WebView2 Evergreen x64 after reviewing its terms. https://developer.microsoft.com/microsoft-edge/webview2/'
}
foreach ($name in 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'ucrtbase.dll') {
    $path = Join-Path ([Environment]::SystemDirectory) $name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Write-Warning "Missing $name. Check Windows Update and the x64 VC++ v14 runtime at https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist"
        $found = $false
    } else {
        Write-Output "$name $((Get-Item -LiteralPath $path).VersionInfo.FileVersion)"
    }
}
if (-not $found) { exit 1 }
Write-Output 'Prerequisites detected. Start ResoGlide.exe and verify runtime setup.'
