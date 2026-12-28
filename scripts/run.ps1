# Convenience launcher for Windows PowerShell.
#   .\scripts\run.ps1 all
# It adds src/ and the locally installed .pylibs/ (if present) to PYTHONPATH.
param([Parameter(ValueFromRemainingArguments = $true)] $args)
$root = Split-Path -Parent $PSScriptRoot
$paths = @("$root\src")
if (Test-Path "$root\.pylibs") { $paths += "$root\.pylibs" }
$env:PYTHONPATH = ($paths -join ";")
& python -m bms_ecg @args
