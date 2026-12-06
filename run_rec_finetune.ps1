# P3 车牌识别微调链 v7（断点续训：从 output/latest 继续）
$env:NO_PROXY = "*"
$env:HTTP_PROXY = ""
$env:HTTPS_PROXY = ""
$py = "D:\cv\steel-defect-detection\.venv\Scripts\python.exe"
$ocr = "D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_manager\repos\PaddleOCR"
$cfg = "D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_apis\PaddleOCR_api\configs\PP-OCRv3_mobile_rec.yaml"
$sp = "D:\cv\steel-defect-detection\.venv\Lib\site-packages"
$bins = (Get-ChildItem "$sp\nvidia" -Directory | ForEach-Object { Join-Path $_.FullName "bin" } | Where-Object { Test-Path $_ }) -join ";"
$env:PATH = "$bins;$env:PATH"
Set-Location "D:\cv\paddleocr-demo"
Write-Output "[1/2] 续训 (从 latest 断点) ..."
& $py tools/patch_rec_yaml.py train resume
Set-Location $ocr
& $py tools/train.py -c $cfg
if ($LASTEXITCODE -ne 0) { Write-Output "TRAIN FAILED"; exit 1 }
Write-Output "[2/2] 官方评估 (eval.py) ..."
& $py tools/eval.py -c $cfg -o Global.checkpoints=D:/datasets/CCPD-rec/output/best_accuracy
Write-Output "REC CHAIN DONE: $LASTEXITCODE"