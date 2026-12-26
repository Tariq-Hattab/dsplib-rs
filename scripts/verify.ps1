# SPDX-FileCopyrightText: 2026 Tariq Hattab
# SPDX-FileContributor: Tariq Hattab
# SPDX-License-Identifier: AGPL-3.0-or-later

<#
.SYNOPSIS
Writes the reference files that the recording tests read. Then runs the tests and Clippy with the
infomap feature, and the format check, for every crate.
.DESCRIPTION
clang and Cargo with rustfmt and Clippy must be on the PATH. A wavelib checkout also needs git.
.PARAMETER Python
Python 3.11 or 3.12 with the packages in references/requirements.txt.
.PARAMETER RunDirectory
A new directory for the logs, intermediate references and test dataset.
.PARAMETER TargetDirectory
The Cargo target directory.
.PARAMETER WavelibSource
A checkout or source archive of https://github.com/rafat/wavelib at commit
7f61bf592f3c470b2a7d8199431fde821d7253ac.
.PARAMETER FieldTripDirectory
The FieldTrip installation.
.PARAMETER MatlabExecutable
MATLAB with the Signal Processing toolbox.
.PARAMETER Recording
DA00100E.EDF (CC0) from the NihonKohden folder of https://github.com/mne-tools/mne-testing-data at
commit 33ef2a6f6345a1adf8764f8f63725f0ed9e4bb92.
.PARAMETER Arrow
Also turns on the arrow feature, which adds the Arrow storage tests.
.PARAMETER CheckInputsOnly
Checks the paths, digests and tools, then stops before it writes a file.
#>
param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$RunDirectory,
    [Parameter(Mandatory)][string]$TargetDirectory,
    [Parameter(Mandatory)][string]$WavelibSource,
    [Parameter(Mandatory)][string]$FieldTripDirectory,
    [Parameter(Mandatory)][string]$MatlabExecutable,
    [Parameter(Mandatory)][string]$Recording,
    [switch]$Arrow,
    [switch]$CheckInputsOnly
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$crateManifest = Join-Path $repoRoot 'Cargo.toml'
$recordingDigest = 'b55e6bf78fcdcd49c3e0e2cf9ed74f04218f2e5bfd532f6e2384700d2a0495ef'

# Relative paths start at the directory of the caller.
function Resolve-InputFile([string]$FilePath) {
    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) {
        throw "Required file missing: $FilePath"
    }
    (Resolve-Path -LiteralPath $FilePath).ProviderPath
}

function Resolve-ExecutablePath([string]$Name) {
    $pattern = [WildcardPattern]::Escape($Name)
    $command = Get-Command $pattern -CommandType Application -ErrorAction Stop |
        Select-Object -First 1
    if (-not $command) { throw "Required executable missing: $Name" }
    $command.Source
}

$null = Resolve-InputFile $crateManifest
$null = Resolve-InputFile (Join-Path $repoRoot 'Cargo.lock')
$Recording = Resolve-InputFile $Recording
$FieldTripDirectory = (Resolve-Path -LiteralPath $FieldTripDirectory).ProviderPath
$wavelibPath = (Resolve-Path -LiteralPath $WavelibSource).ProviderPath
$sessionPath = $ExecutionContext.SessionState.Path
$RunDirectory = $sessionPath.GetUnresolvedProviderPathFromPSPath($RunDirectory)
$TargetDirectory = $sessionPath.GetUnresolvedProviderPathFromPSPath($TargetDirectory)
if (Test-Path -LiteralPath $RunDirectory) { throw "Run directory already exists: $RunDirectory" }
if (Test-Path -LiteralPath $TargetDirectory -PathType Leaf) {
    throw "Target is a file: $TargetDirectory"
}

$Python = Resolve-ExecutablePath $Python
$MatlabExecutable = Resolve-ExecutablePath $MatlabExecutable
$null = Get-Command clang, cargo, cargo-fmt, cargo-clippy -CommandType Application -ErrorAction Stop
foreach ($file in 'ft_defaults.m', 'private/standardise.m', 'preproc/ft_preproc_rectify.m') {
    $null = Resolve-InputFile (Join-Path $FieldTripDirectory $file)
}
if ((Get-FileHash -LiteralPath $Recording -Algorithm SHA256).Hash -ne $recordingDigest) {
    throw "$Recording is not DA00100E.EDF with SHA-256 $recordingDigest"
}

# Check distribution metadata without loading toolboxes that may write caches.
$checkPython = @"
import sys
from importlib.metadata import version
if sys.version_info < (3, 11):
    raise SystemExit('Python 3.11 or newer required for hashlib.file_digest')
for name in ('numpy', 'scipy', 'pyEDFlib', 'mne'):
    version(name)
"@
& $Python -B -c $checkPython
if ($LASTEXITCODE -ne 0) { throw 'Reference Python dependency check failed' }

$wavelibNames = @(
    'conv', 'cwt', 'cwtmath', 'hsfft', 'real',
    'wavefilt', 'wavefunc', 'wavelib', 'wtmath'
)
$wavelibSources = foreach ($source in $wavelibNames) {
    Resolve-InputFile (Join-Path $wavelibPath "src/$source.c")
}
if (Test-Path -LiteralPath (Join-Path $wavelibPath '.git')) {
    $null = Get-Command git -CommandType Application -ErrorAction Stop
    $wavelibRevision = & git --no-optional-locks -C $wavelibPath rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $wavelibRevision -ne '7f61bf592f3c470b2a7d8199431fde821d7253ac') {
        throw 'The cone of influence reference requires wavelib commit 7f61bf592f3c470b2a7d8199431fde821d7253ac'
    }
    $wavelibDirty = & git --no-optional-locks -C $wavelibPath status --porcelain --untracked-files=no
    if ($LASTEXITCODE -ne 0 -or $wavelibDirty) { throw 'The wavelib checkout has local changes' }
}
else {
    # The complete rafat/wavelib archive at 7f61bf592f3c470b2a7d8199431fde821d7253ac.
    # Git tree 13d75e2becb7481e806d56a09e94ddc9c06716d1. Hash sorted paths and file digests.
    $checkArchive = @"
import hashlib
import os
from pathlib import Path
import stat
import sys

root = Path(sys.argv[1])
paths = []
for base, directories, files in os.walk(root):
    for name in directories + files:
        path = Path(base) / name
        info = path.lstat()
        attributes = getattr(info, 'st_file_attributes', 0)
        reparse = attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise SystemExit(f'Unexpected link in Wavelib source archive: {path}')
        if stat.S_ISREG(info.st_mode):
            paths.append(path.relative_to(root).as_posix())
        elif not stat.S_ISDIR(info.st_mode):
            raise SystemExit(f'Unexpected file type in Wavelib source archive: {path}')
digest = hashlib.sha256()
for name in sorted(paths):
    digest.update(name.encode('utf-8') + bytes(1))
    with (root / name).open('rb') as source:
        digest.update(hashlib.file_digest(source, 'sha256').digest())
if digest.hexdigest() != '538b4d0b2fa983ba1fc9aa21ab62a0f48e37ce374ac42523e24d3490acc4466e':
    raise SystemExit('Expected the complete source archive for Wavelib 7f61bf592f3c470b2a7d8199431fde821d7253ac')
"@
    & $Python -B -c $checkArchive $wavelibPath
    if ($LASTEXITCODE -ne 0) { throw 'Wavelib archive verification failed' }
}

if ($CheckInputsOnly) {
    Write-Output "The inputs for $crateManifest are complete."
    Write-Output 'No references were written and no tests were run.'
    return
}

$runPath = (New-Item -ItemType Directory -Path $RunDirectory).FullName
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$referencePath = (New-Item -ItemType Directory -Path (Join-Path $runPath 'references')).FullName
$recordingDirectory = New-Item -ItemType Directory -Path (Join-Path $referencePath 'recording')
$recordingReferencePath = Join-Path $recordingDirectory.FullName 'reference.json'
$timeFrequencyDirectory = New-Item -ItemType Directory -Path (
    Join-Path $referencePath 'time_frequency')
$features = @('--features', 'dsplib/infomap')
if ($Arrow) {
    $arrowDirectory = New-Item -ItemType Directory -Path (Join-Path $runPath 'arrow')
    $env:DSPLIB_ANALYSIS_SCRATCH = $arrowDirectory.FullName
    $features = @('--features', 'dsplib/infomap,dsplib/arrow')
}

$references = Join-Path $repoRoot 'crates/dsplib/scripts'

# Python writes the output of each command to its log files byte for byte.
$runCommand = @"
import subprocess
import sys
with open(sys.argv[1], 'xb') as stdout, open(sys.argv[2], 'xb') as stderr:
    result = subprocess.run(sys.argv[3:], stdout=stdout, stderr=stderr)
sys.exit(1 if result.returncode else 0)
"@

function Invoke-Check([string]$Label, [string]$Executable, [string[]]$Arguments) {
    $stdout = Join-Path $runPath "$Label.stdout.log"
    $stderr = Join-Path $runPath "$Label.stderr.log"
    $timer = [Diagnostics.Stopwatch]::StartNew()
    & $Python -B -c $runCommand $stdout $stderr $Executable @Arguments
    $result = $LASTEXITCODE
    $timer.Stop()
    $seconds = $timer.Elapsed.TotalSeconds
    Write-Output "$Label exit=$result elapsed_seconds=$seconds stdout=$stdout stderr=$stderr"
    if ($result -ne 0) { throw "$Label failed with exit $result; see $stderr" }
}

Invoke-Check 'reference' $Python @(
    (Join-Path $references 'make_reference_recording.py'),
    '--recording', $Recording,
    '--output', $recordingReferencePath
)
Invoke-Check 'long-iir-reference' $Python @(
    (Join-Path $references 'make_reference_recording.py'),
    '--long-output-dir', (Join-Path $referencePath 'long_signal')
)
Invoke-Check 'time-frequency-reference' $Python @(
    (Join-Path $references 'make_reference_time_frequency.py'),
    '--reference', $recordingReferencePath,
    '--output', (Join-Path $timeFrequencyDirectory.FullName 'reference.json')
)
Invoke-Check 'signal-reference' $Python @(
    (Join-Path $references 'make_reference_transform.py'),
    '--recording', $Recording,
    '--baseline', $recordingReferencePath,
    '--output-dir', (Join-Path $referencePath 'transforms'),
    '--fieldtrip', $FieldTripDirectory,
    '--matlab', $MatlabExecutable
)
Invoke-Check 'recorded-filter-reference' $Python @(
    (Join-Path $references 'make_reference_recorded_filter.py'),
    '--baseline', $recordingReferencePath,
    '--output-dir', (Join-Path $referencePath 'filters'),
    '--fieldtrip', $FieldTripDirectory,
    '--matlab', $MatlabExecutable
)
# Build the reference program from the wavelib sources. Only the tests use it.
$coiExecutable = Join-Path $runPath 'classical-coi-reference.exe'
$clangArgs = @(
    '-O2',
    "-I$(Join-Path $wavelibPath 'src')",
    "-I$(Join-Path $wavelibPath 'header')",
    (Join-Path $references 'make_reference_classical_coi.c')
)
$clangArgs += $wavelibSources
$clangArgs += @('-o', $coiExecutable)
Invoke-Check 'classical-coi-build' 'clang' $clangArgs
$recordingReference = Get-Content -LiteralPath $recordingReferencePath -Raw | ConvertFrom-Json
$samplesPath = Join-Path $recordingDirectory.FullName $recordingReference.samples_file.name
$sampleDigest = (Get-FileHash -LiteralPath $samplesPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($sampleDigest -ne $recordingReference.samples_file.sha256) {
    throw 'Decoded sample digest mismatch'
}
Invoke-Check 'classical-coi-reference' $coiExecutable @($samplesPath, $sampleDigest)
$layoutCommand = @'
import json
import sys
sys.path.insert(0, sys.argv[1])
import reference_arrays
with open(sys.argv[2], encoding='utf-8') as stream:
    reference_arrays.write_new_with_arrays(sys.argv[3], json.load(stream))
'@
Invoke-Check 'classical-coi-layout' $Python @(
    '-c', $layoutCommand,
    (Join-Path $repoRoot 'scripts/references'),
    (Join-Path $runPath 'classical-coi-reference.stdout.log'),
    (Join-Path $timeFrequencyDirectory.FullName 'cone_of_influence.json')
)
$dataPath = Join-Path $runPath 'dataset'
Invoke-Check 'dataset' $Python @(
    '-B', (Join-Path $PSScriptRoot 'references/dataset.py'), $referencePath, $dataPath
)
$env:DSPLIB_TEST_DATA = $dataPath
$cargoOptions = @(
    '--locked',
    '--workspace',
    '--manifest-path', $crateManifest,
    '--target-dir', $TargetDirectory,
    '-j', '2'
) + $features
$testArgs = @('test', '--no-fail-fast') + $cargoOptions + @('--', '--test-threads=1', '--nocapture')
Invoke-Check 'test' 'cargo' $testArgs
$clippyArgs = @('clippy', '--all-targets') + $cargoOptions + @('--', '-D', 'warnings')
Invoke-Check 'clippy' 'cargo' $clippyArgs
Invoke-Check 'format' 'cargo' @('fmt', '--all', '--manifest-path', $crateManifest, '--', '--check')
Write-Output 'The tests, Clippy and the format check passed.'
