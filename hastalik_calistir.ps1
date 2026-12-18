# Hastalık modelini, tür modelinde seçilen ayarla (guclu_aug+res320) eğitir. Test kapalı (RUN_TEST=0).
$ErrorActionPreference = "Continue"
$wd = $PSScriptRoot   # repo klasörü
$py = "python"   # gerekirse python.exe yolunu yazın
$log = "$wd\ciktilar\deneyler.log"
$csv = "$wd\ciktilar\deney_sonuclari.csv"
Set-Location $wd
$env:PYTHONIOENCODING = "utf-8"
function Write-Log($m) { Add-Content -Path $log -Value ("{0} {1}" -f (Get-Date -Format "dd.MM HH:mm:ss"), $m) -Encoding utf8 }
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'nbconvert' }) { Start-Sleep -Seconds 30 }

$env:NUM_WORKERS = "5"   # 384 px: 8+8 işçi Windows sayfa dosyasını aştı (hata 1455)
$env:RUN_TEST = "0"; $env:MODE = "disease"; $env:MANIFEST = "manifest_hastalik_500.csv"
foreach ($e in @("guclu_aug+res320", "guclu_aug+res320+arka_plan", "guclu_aug+res320+convnext", "guclu_aug+res320+convnext+keskinlestirme")) {
    if (Select-String -Path $csv -Pattern "disease,$e," -SimpleMatch -Quiet) { Write-Log "ATLANDI hastalik $e (sonucu zaten var)"; continue }
    $dir = "$wd\ciktilar\disease_manifest_hastalik_500_$e"
    if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
    Write-Log "BAŞLADI hastalik $e"
    $env:EXP = $e
    & $py -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 --output "egitim_hastalik_$e.ipynb" egitim.ipynb 2>> "$wd\ciktilar\deneyler_hata.log"
    Write-Log "BİTTİ hastalik $e (çıkış kodu $LASTEXITCODE)"
}
Write-Log "HASTALIK EĞİTİMİ BİTTİ"
