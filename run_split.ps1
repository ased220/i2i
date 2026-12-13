param([string]$Python="python", [int]$Jobs=3, [string]$Mode="", [switch]$Evaluate, [switch]$Train)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
function Invoke-I2iPython {
    & $Python -u @args
    if($LASTEXITCODE -ne 0){throw "Python failed $args"}
}
Add-Type -Path ./ArchiveEngine.cs -CompilerOptions '/optimize','/nowarn:0649'
if ($Evaluate -or $Train) {
    foreach ($day in 5,3,2,1) {
        Invoke-I2iPython snapshot5.py $day
        [ArchiveEngine]::Run($day,$Jobs)
        Invoke-I2iPython folds5.py $day
    }
}
if ($Evaluate) {
    Invoke-I2iPython test_split5.py
    Invoke-I2iPython split5.py 2 1 | Tee-Object comparison5.log
}
if ($Mode) {
    Invoke-I2iPython snapshot5.py 0
    [ArchiveEngine]::Run(0,$Jobs)
    if ($Train) {Invoke-I2iPython predict5.py $Mode}
    else {Invoke-I2iPython predict5.py $Mode --reuse}
}
