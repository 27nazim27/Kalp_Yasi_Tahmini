@echo off
echo EKG Yas Analizi sunuculari durduruluyor...
taskkill /FI "WINDOWTITLE eq EKG Backend*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq EKG Frontend*" /T /F >nul 2>&1
echo Tamam.
ping -n 3 127.0.0.1 >nul
