$ErrorActionPreference = "Continue"
Set-Location "D:\Project\rag-chatbot-simple"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:TOKENIZERS_PARALLELISM = "false"

$logPath = "scripts\_overnight_run.log"
$stagingDir = "data\_staging\legal_real_staging"
$targetDir = "data\raw\legal_real"
$batchSize = 50
$maxRetriesPerBatch = 8

function Log($msg) {
    "$(Get-Date -Format o)  $msg" | Out-File -FilePath $logPath -Append -Encoding utf8
}

"=== START $(Get-Date -Format o) ===" | Out-File -FilePath $logPath -Encoding utf8
Log "--- Step 1: batch ingest (checkpoint = 1 python process/batch, batchSize=$batchSize) ---"

$allStaged = Get-ChildItem $stagingDir -Filter "*.md" | Select-Object -ExpandProperty Name
$total = $allStaged.Count
Log "Tong so file can ingest (staging): $total"

$failedBatches = @()
$processed = 0
$batchNum = 0

for ($i = 0; $i -lt $allStaged.Count; $i += $batchSize) {
    $batchNum++
    $batchFiles = $allStaged[$i..([Math]::Min($i + $batchSize - 1, $allStaged.Count - 1))]

    foreach ($f in $batchFiles) {
        Move-Item -LiteralPath (Join-Path $stagingDir $f) -Destination (Join-Path $targetDir $f) -Force
    }

    $ok = $false
    for ($attempt = 1; $attempt -le $maxRetriesPerBatch; $attempt++) {
        Log "Batch $batchNum (attempt $attempt/$maxRetriesPerBatch): ingest $($batchFiles.Count) file moi (tong da chuyen vao target: $((Get-ChildItem $targetDir).Count))"
        & ".venv\Scripts\python.exe" "-u" "-m" "app.ingest" "data\raw" 2>&1 | Out-File -FilePath $logPath -Append -Encoding utf8
        $code = $LASTEXITCODE
        Log "Batch $batchNum attempt $attempt exit code: $code"
        if ($code -eq 0) {
            $ok = $true
            break
        }
        Start-Sleep -Seconds 10
    }

    if (-not $ok) {
        Log "Batch $batchNum THAT BAI sau $maxRetriesPerBatch lan thu - ghi lai de xu ly rieng, TIEP TUC batch sau"
        $failedBatches += $batchNum
    }

    $processed += $batchFiles.Count
    Log "Tien do: $processed/$total file da xu ly (thanh cong hoac that bai ghi log)"
}

Log "--- Batch ingest hoan tat. Batch that bai: $($failedBatches -join ', ') ---"
if ($failedBatches.Count -gt 0) {
    Log "CANH BAO: co $($failedBatches.Count) batch that bai lien tuc - can xem lai log + retry rieng."
}

Log "--- Step 2: eval_zalo_recall.py (co checkpoint, tu resume neu crash) ---"
$maxEvalRetries = 20
$evalOk = $false
for ($evalAttempt = 1; $evalAttempt -le $maxEvalRetries; $evalAttempt++) {
    Log "eval attempt $evalAttempt/$maxEvalRetries (tu resume tu checkpoint neu co)"
    & ".venv\Scripts\python.exe" "-u" "scripts\eval_zalo_recall.py" 2>&1 | Out-File -FilePath $logPath -Append -Encoding utf8
    $evalCode = $LASTEXITCODE
    Log "eval attempt $evalAttempt exit code: $evalCode"
    if ($evalCode -eq 0) {
        $evalOk = $true
        break
    }
    Start-Sleep -Seconds 10
}
if (-not $evalOk) {
    Log "CANH BAO: eval van that bai sau $maxEvalRetries lan thu - can nguoi kiem tra log."
}

"=== DONE $(Get-Date -Format o) ===" | Out-File -FilePath $logPath -Append -Encoding utf8
