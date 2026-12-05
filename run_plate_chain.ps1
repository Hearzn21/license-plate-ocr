# P3 车牌链路（CCPD 落地后执行）: 转换 -> 训练 -> 识别基线
$env:NO_PROXY = "*"
$env:HTTP_PROXY = ""
$env:HTTPS_PROXY = ""
$py = "D:\cv\steel-defect-detection\.venv\Scripts\python.exe"
Set-Location "D:\cv\paddleocr-demo"
Write-Output "[1/3] CCPD -> YOLO 转换 ..."
& $py tools/ccpd2yolo.py --src D:/datasets/CCPD2020/CCPD2020/ccpd_green --out D:/datasets/CCPD-yolo
if ($LASTEXITCODE -ne 0) { Write-Output "CONVERT FAILED"; exit 1 }
Write-Output "[2/3] 车牌检测训练 (yolov8n, 60 epochs) ..."
Set-Location "D:\cv\steel-defect-detection"
& $py train.py --data D:\datasets\CCPD-yolo\data.yaml --model yolov8n.pt --epochs 60 --name plate --metrics-label metrics_plate
if ($LASTEXITCODE -ne 0) { Write-Output "PLATE TRAIN FAILED"; exit 1 }
Write-Output "[3/3] 车牌识别基线评估 ..."
Set-Location "D:\cv\paddleocr-demo"
& $py tools/eval_plate_rec.py --det D:\cv\steel-defect-detection\runs\detect\runs\plate\weights\best.pt --gt D:\datasets\CCPD-yolo\val_plates.csv --img-dir D:\datasets\CCPD-yolo\images\val
Write-Output "PLATE CHAIN DONE"