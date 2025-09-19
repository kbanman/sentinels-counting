Param(
  [Parameter(Mandatory = $false)][string]$Endpoint,
  [Parameter(Mandatory = $false)][string]$TrainingKey,
  [Parameter(Mandatory = $false)][string]$ProjectId,
  [Parameter(Mandatory)][string]$Out,
  [string]$IterationId
)

if (-not $Endpoint -or -not $TrainingKey -or -not $ProjectId) {
  throw "Provide Endpoint, TrainingKey, and ProjectId (params or env)."
}

$Endpoint = $Endpoint.TrimEnd('/')
$base = "$Endpoint/customvision/v3.3/training/projects/$ProjectId"
$headers = @{ "Training-Key" = $TrainingKey }

# folders
$root   = (Resolve-Path -LiteralPath $Out -ErrorAction SilentlyContinue)
if (-not $root) { New-Item -ItemType Directory -Force -Path $Out | Out-Null; $root = Resolve-Path $Out }
$dirImages = Join-Path $root "images"
$dirMeta   = Join-Path $root "meta"
New-Item -ItemType Directory -Force -Path $dirImages,$dirMeta | Out-Null

# files
$tagsPath = Join-Path $dirMeta "tags.json"
$jsonl    = Join-Path $dirMeta "images_tagged.jsonl"
$csvPath  = Join-Path $dirMeta "images.csv"
"image_file,image_id,originalImageUri,resizedImageUri,thumbnailUri,width,height" | Set-Content -Encoding UTF8 $csvPath
if (Test-Path $jsonl) { Remove-Item $jsonl -Force }

# 1) TAGS
$tagsUrl = "$base/tags"
if ($IterationId) { $tagsUrl += "?iterationId=$IterationId" }
$tags = Invoke-RestMethod -Method GET -Uri $tagsUrl -Headers $headers -TimeoutSec 120
$tags | ConvertTo-Json -Depth 50 | Set-Content -Encoding UTF8 $tagsPath

# 2) PAGED TAGGED IMAGES (+ download images)
$take = 256; $skip = 0; $total = 0; $downloaded = 0
while ($true) {
  $imgUrl = "$base/images/tagged?take=$take&skip=$skip"
  if ($IterationId) { $imgUrl += "&iterationId=$IterationId" }
  $batch = Invoke-RestMethod -Method GET -Uri $imgUrl -Headers $headers -TimeoutSec 300
  if (-not $batch -or $batch.Count -eq 0) { break }

  foreach ($img in $batch) {
    $total++
    # raw line
    ($img | ConvertTo-Json -Depth 50 -Compress) | Add-Content -Encoding UTF8 $jsonl

    $o = $img.originalImageUri; $r = $img.resizedImageUri; $t = $img.thumbnailUri
    # filename
    $name = $null
    foreach ($u in @($o,$r,$t)) {
      if ($u) {
        try {
          # Parse the URI, use AbsolutePath to avoid querystring/fragments
          $uri = [uri]$u
          $fileNameFromPath = [System.IO.Path]::GetFileName($uri.AbsolutePath)
          if ($fileNameFromPath) {
            # URL-decode any percent-encodings
            $fileNameDecoded = [System.Uri]::UnescapeDataString($fileNameFromPath)
            # Remove any invalid file name chars for the current platform
            $invalid = [System.IO.Path]::GetInvalidFileNameChars()
            foreach ($c in $invalid) { $fileNameDecoded = $fileNameDecoded -replace [regex]::Escape($c), '_' }
            # Trim trailing dots and spaces which are invalid on Windows
            $fileNameDecoded = $fileNameDecoded.TrimEnd('.',' ')
            # Truncate very long names to keep paths within limits
            if ($fileNameDecoded.Length -gt 200) {
              $ext = [System.IO.Path]::GetExtension($fileNameDecoded)
              $baseName = [System.IO.Path]::GetFileNameWithoutExtension($fileNameDecoded)
              $baseName = $baseName.Substring(0, [Math]::Min(180, $baseName.Length))
              $fileNameDecoded = $baseName + $ext
            }
            if ($fileNameDecoded) { $name = $fileNameDecoded; break }
          }
        } catch {}
      }
    }
    if (-not $name) { $name = "$($img.id).jpg" }
    if ($name -notmatch '\.(jpg|jpeg|png|bmp|tif|tiff)$') { $name += ".jpg" }

    # csv
    $line = '"' + $name + '",' + $img.id + ',"' + $o + '","' + $r + '","' + $t + '",' + $img.width + ',' + $img.height
    Add-Content -Encoding UTF8 -Path $csvPath -Value $line

    # download (http/https only; skip relative)
    $src = if ($o) { $o } elseif ($r) { $r } else { $t }
    if ($src -and ($src -match '^https?://')) {
      $dest = Join-Path $dirImages $name
      if (-not (Test-Path $dest)) {
        try {
          Invoke-WebRequest -Uri $src -OutFile $dest -UseBasicParsing -TimeoutSec 300 | Out-Null
          $downloaded++
        } catch {
          Write-Warning "Download failed ($src): $($_.Exception.Message)"
        }
      }
    }
  }
  $skip += $batch.Count
}

Write-Host "Done."
Write-Host "  Images processed: $total; downloaded: $downloaded"
Write-Host "  Output:"
Write-Host "   - $dirImages"
Write-Host "   - $dirMeta\t(tags.json, images.csv, images_tagged.jsonl)"
