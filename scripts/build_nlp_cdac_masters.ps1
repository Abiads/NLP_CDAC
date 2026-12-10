<#
.SYNOPSIS
    Export the indexed course decks and rebuild the combined and section PDFs.
.EXAMPLE
    .\scripts\build_nlp_cdac_masters.ps1 -AdditionalSessions 'C:\Notes\Session 11.pdf'
.NOTES
    Requires PowerPoint and Python packages pypdf and reportlab.
#>
[CmdletBinding()]
param(
    [string]$CourseRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$OutputDirectory = $CourseRoot,
    [string[]]$AdditionalSessions = @(),
    [string]$RenderedDeckDirectory,
    [switch]$CombinedOnly
)

$ErrorActionPreference = 'Stop'
$CourseRoot = (Resolve-Path -LiteralPath $CourseRoot).Path
$days = Get-ChildItem -LiteralPath (Join-Path $CourseRoot 'notes') -Directory -Filter 'day-*' |
    Sort-Object { [int]($_.Name -replace '^day-', '') }

$madam = [Collections.Generic.List[string]]::new()
$lab = [Collections.Generic.List[string]]::new()
$sessions = [Collections.Generic.List[string]]::new()
$sessionNumbers = [Collections.Generic.HashSet[int]]::new()
$powerPoint = $null
$exportDirectory = $null

try {
    if ($RenderedDeckDirectory) {
        $exportDirectory = (Resolve-Path -LiteralPath $RenderedDeckDirectory).Path
    } else {
        $exportDirectory = [IO.Directory]::CreateTempSubdirectory('nlp-cdac-').FullName
        $powerPoint = New-Object -ComObject PowerPoint.Application
    }

    foreach ($day in $days) {
        $slideDirectory = Join-Path $day.FullName 'slides'
        if (Test-Path -LiteralPath $slideDirectory -PathType Container) {
            $decks = Get-ChildItem -LiteralPath $slideDirectory -File -Filter '*.pptx' |
                Sort-Object @{ Expression = {
                    if ($_.BaseName -match '^Session[_ -]?(\d+)') { [int]$Matches[1] } else { 0 }
                } }, Name
            foreach ($source in $decks) {
                $destination = Join-Path $exportDirectory ($source.BaseName + '.pdf')
                if ($powerPoint) {
                    try {
                        $deck = $powerPoint.Presentations.Open($source.FullName, -1, 0, 0)
                    } catch {
                        $deck = $powerPoint.Presentations.Open2007($source.FullName, -1, 0, 0, -1)
                    }
                    try {
                        $deck.SaveAs($destination, 32)
                    } finally {
                        $deck.Close()
                        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($deck)
                    }
                }
                if (!(Test-Path -LiteralPath $destination -PathType Leaf)) {
                    throw "Missing PowerPoint export: $destination"
                }
                if ($source.BaseName -match '^Session[_ -]?(\d+).*' -and $source.BaseName -notmatch 'Recap') {
                    $number = [int]($source.BaseName -replace '^Session[_ -]?(\d+).*', '$1')
                    if (!$sessionNumbers.Add($number)) {
                        throw "More than one main deck was found for Session $number."
                    }
                    $madam.Add($destination)
                } else {
                    $sessions.Add($destination)
                }
            }
        }

        $pdfDirectory = Join-Path $day.FullName 'pdfs'
        if (Test-Path -LiteralPath $pdfDirectory -PathType Container) {
            $handouts = Get-ChildItem -LiteralPath $pdfDirectory -File -Filter '*.pdf' |
                Sort-Object @{ Expression = {
                    if ($_.BaseName -match '^Session') { 0 }
                    elseif ($_.BaseName -match '^(\d+)\.') { [int]$Matches[1] }
                    else { [int]::MaxValue }
                } }, Name
            foreach ($handout in $handouts) {
                if ([int]($day.Name -replace '^day-', '') -le 7) {
                    $lab.Add($handout.FullName)
                } else {
                    $sessions.Add($handout.FullName)
                }
            }
        }
    }

    foreach ($path in $AdditionalSessions) {
        $sessions.Add((Resolve-Path -LiteralPath $path).Path)
    }
    if (!$madam.Count -or !$lab.Count -or !$sessions.Count) {
        throw 'Expected at least one input in each section. Check the notes/day-* folders.'
    }

    $mergeScript = Join-Path $PSScriptRoot 'merge_nlp_cdac.py'
    $combined = Join-Path $OutputDirectory 'NLP CDAC Master.pdf'
    $mergeOptions = @('--output', $combined)
    if (!$CombinedOnly) { $mergeOptions += @('--section-outputs', $OutputDirectory) }
    & python $mergeScript @mergeOptions --madam @madam --lab @lab --sessions @sessions
    if ($LASTEXITCODE -ne 0) { throw "PDF merge failed (exit $LASTEXITCODE)." }
} finally {
    if ($powerPoint) {
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
    }
    if ($exportDirectory -and !$RenderedDeckDirectory) {
        # Delete only the single-use directory returned by CreateTempSubdirectory.
        $tempParent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\', '/')
        $actualParent = [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($exportDirectory))
        if ($actualParent -eq $tempParent -and (Split-Path -Leaf $exportDirectory) -like 'nlp-cdac-*') {
            Remove-Item -LiteralPath $exportDirectory -Recurse -Force
        }
    }
}
