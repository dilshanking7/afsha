$ErrorActionPreference = "Stop"

$repository = "git+https://github.com/dilshanking7/afsha.git"
$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pythonLauncher) {
    $pythonPath = $pythonLauncher.Source
    $pythonArguments = @("-3")
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python 3 was not found. Install Python 3, then rerun install.ps1."
    }
    $pythonPath = $pythonCommand.Source
    $pythonArguments = @()
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git for Windows is required. Install Git, then rerun install.ps1."
}

& $pythonPath @pythonArguments -m pip install --user --upgrade pipx
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install pipx."
}
& $pythonPath @pythonArguments -m pipx install --force $repository
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install Afsha through pipx."
}

$pipxVenvs = (& $pythonPath @pythonArguments -m pipx environment --value PIPX_LOCAL_VENVS).Trim()
$pipxBin = (& $pythonPath @pythonArguments -m pipx environment --value PIPX_BIN_DIR).Trim()
if ($LASTEXITCODE -ne 0 -or -not $pipxVenvs -or -not $pipxBin) {
    throw "Unable to determine pipx's application and executable directories."
}

$afshaPython = Join-Path $pipxVenvs "afsha\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $afshaPython)) {
    throw "Afsha's pipx environment was not found at $afshaPython."
}
New-Item -ItemType Directory -Path $pipxBin -Force | Out-Null
$blockedLauncher = Join-Path $pipxBin "afsha.exe"
if (Test-Path -LiteralPath $blockedLauncher) {
    Remove-Item -LiteralPath $blockedLauncher -Force
}

$wrapperPath = Join-Path $pipxBin "afsha.cmd"
$wrapper = "@echo off`r`n`"$afshaPython`" -m cli %*`r`n"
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
$normalizedBin = $pipxBin.TrimEnd("\")
if ($pathEntries -notcontains $normalizedBin) {
    $updatedPath = if ([string]::IsNullOrWhiteSpace($userPath)) {
        $pipxBin
    } else {
        "$userPath;$pipxBin"
    }
    [Environment]::SetEnvironmentVariable("Path", $updatedPath, "User")
}
$env:Path = "$pipxBin;$env:Path"

Write-Host "Afsha installed with pipx. The afsha.cmd wrapper launches Python directly."
Write-Host "Open a new terminal if afsha is not yet available on PATH."
Write-Host "Testing the command wrapper..."
& $wrapperPath --help
if ($LASTEXITCODE -ne 0) {
    throw "Afsha was installed, but the command wrapper failed."
}
