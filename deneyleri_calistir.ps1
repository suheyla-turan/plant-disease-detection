# Görüntü işleme deneylerini sırayla çalıştırır (egitim.ipynb, EXP ortam değişkeniyle).
# Kaldığı yerden devam eder: ciktilar/deney_sonuclari.csv'de sonucu olan deney atlanır.
$ErrorActionPreference = "Continue"
$wd = $PSScriptRoot   # repo klasörü
$py = "python"   # gerekirse python.exe yolunu yazın
$log = "$wd\ciktilar\deneyler.log"
$csv = "$wd\ciktilar\deney_sonuclari.csv"
Set-Location $wd
$env:PYTHONIOENCODING = "utf-8"
function Write-Log($m) { Add-Content -Path $log -Value ("{0} {1}" -f (Get-Date -Format "dd.MM HH:mm:ss"), $m) -Encoding utf8 }

# Başka bir deney hâlâ çalışıyorsa onun bitmesini bekle (iki eğitim aynı anda çalışmasın)
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'nbconvert' }) { Start-Sleep -Seconds 30 }

$env:RUN_TEST = "0"
# hist_esitleme ve keskinlestirme çıkarıldı: hata analizinde ışık/kontrast kaynaklı hata görülmedi, clahe bu grubu temsil ediyor
foreach ($e in @("clahe", "guclu_aug", "res320", "guclu_aug+res320", "hist_esitleme", "keskinlestirme")) {
    if (Select-String -Path $csv -Pattern ",$e," -SimpleMatch -Quiet) { Write-Log "ATLANDI $e (sonucu zaten var)"; continue }
    $dir = "$wd\ciktilar\species_manifest_tur_1500_$e"
    if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }   # yarım kalmış denemeyi temizle
    Write-Log "BAŞLADI $e"
    $env:EXP = $e
    & $py -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 --output "egitim_$e.ipynb" egitim.ipynb 2>> "$wd\ciktilar\deneyler_hata.log"
    Write-Log "BİTTİ $e (çıkış kodu $LASTEXITCODE)"
}
Write-Log "TÜM DENEYLER BİTTİ"
