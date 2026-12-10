@echo off
chcp 65001 >nul
title EKG Yas Analizi - Baslatici
setlocal
set "ROOT=%~dp0"
set "BACKEND=%ROOT%web\backend"
set "FRONTEND=%ROOT%web\frontend"

echo ==============================================
echo   EKG Yas Analizi - Web uygulamasi baslatiliyor
echo ==============================================
echo.

rem --- 1) Ilk kurulum (yalnizca gerekiyorsa) ---
if not exist "%BACKEND%\.venv\Scripts\python.exe" (
    echo [Kurulum] Backend sanal ortami olusturuluyor...
    python -m venv --system-site-packages "%BACKEND%\.venv" || goto :hata
)

if not exist "%FRONTEND%\node_modules" (
    echo [Kurulum] Frontend paketleri yukleniyor (birkac dakika surebilir^)...
    pushd "%FRONTEND%"
    call npm install || (popd & goto :hata)
    popd
)

if not exist "%FRONTEND%\.next\BUILD_ID" (
    echo [Kurulum] Frontend derleniyor...
    pushd "%FRONTEND%"
    call npm run build || (popd & goto :hata)
    popd
)

rem --- 2) Sunuculari ayri pencerelerde baslat ---
echo Backend baslatiliyor (port 8000)...
start "EKG Backend" /D "%BACKEND%" cmd /k ".venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo Frontend baslatiliyor (port 3000)...
start "EKG Frontend" /D "%FRONTEND%" cmd /k "npm run start"

rem --- 3) Arayuz hazir olunca tarayiciyi ac ---
echo Arayuzun hazir olmasi bekleniyor...
set /a DENEME=0
:bekle
set /a DENEME+=1
curl -s -o nul http://localhost:3000 && goto :ac
if %DENEME% geq 60 (
    echo Arayuz 2 dakikada acilmadi. "EKG Frontend" penceresindeki hataya bakin.
    pause
    exit /b 1
)
ping -n 3 127.0.0.1 >nul
goto :bekle

:ac
start "" http://localhost:3000
echo.
echo Uygulama acildi: http://localhost:3000
echo Kapatmak icin "EKG Backend" ve "EKG Frontend" pencerelerini kapatin ya da Durdur.bat'i calistirin.
ping -n 6 127.0.0.1 >nul
exit /b 0

:hata
echo.
echo HATA: Kurulum basarisiz oldu. Yukaridaki mesaja bakin.
pause
exit /b 1
