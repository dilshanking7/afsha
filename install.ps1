$ErrorActionPreference = "Stop"

$repository = "git+https://github.com/dilshanking7/afsha.git"
$installRoot = Join-Path $HOME ".afsha"
$venvPath = Join-Path $installRoot "venv"
$binPath = Join-Path $installRoot "bin"
$wrapperPath = Join-Path $binPath "afsha.cmd"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git for Windows is required. Install Git, then rerun install.ps1."
}

$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pythonLauncher) {
    & $pythonLauncher.Source -3 -m venv $venvPath
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python 3 was not found. Install Python 3, then rerun install.ps1."
    }
    & $pythonCommand.Source -m venv $venvPath
}
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create Afsha's isolated Python environment."
}

$venvPython = Join-Path $venvPath "Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip in Afsha's isolated environment."
}
& $venvPython -m pip install --upgrade $repository
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install Afsha from GitHub."
}

New-Item -ItemType Directory -Path $binPath -Force | Out-Null
$wrapper = "@echo off`r`n`"$venvPython`" -m cli %*`r`n"
[System.IO.File]::WriteAllText(
    $wrapperPath,
    $wrapper,
    [System.Text.Encoding]::ASCII
)

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathEntries = @()
if (-not [string]::IsNullOrWhiteSpace($userPath)) {
    $pathEntries = @($userPath -split ";" | ForEach-Object { $_.TrimEnd("\") })
}
$normalizedBinPath = $binPath.TrimEnd("\")
if ($pathEntries -notcontains $normalizedBinPath) {
    $updatedPath = if ([string]::IsNullOrWhiteSpace($userPath)) {
        $binPath
    } else {
        "$userPath;$binPath"
    }
    [Environment]::SetEnvironmentVariable("Path", $updatedPath, "User")
}
$env:Path = "$binPath;$env:Path"

Write-Host "Afsha installed. The afsha.cmd wrapper launches Python directly."
Write-Host "Global configuration and keys are stored in $installRoot\config.json."
Write-Host "Testing the command wrapper..."
& $wrapperPath --help
if ($LASTEXITCODE -ne 0) {
    throw "Afsha was installed, but the command wrapper failed."
}
