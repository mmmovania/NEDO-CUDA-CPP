@echo off
rem Captures a snapshot of every scene into docs\images and writes the timings to snapshots\timings.txt.
rem Usage:  tools\snapshots.bat [path to nedo_app.exe] [path to nedo-examples]
setlocal
cd /d "%~dp0.."

set "APP=%~1"
if not defined APP if exist "build_rtx\Release\nedo_app.exe" set "APP=build_rtx\Release\nedo_app.exe"
if not defined APP if exist "build\Release\nedo_app.exe" set "APP=build\Release\nedo_app.exe"
if not defined APP if exist "build\nedo_app.exe" set "APP=build\nedo_app.exe"
if not defined APP goto noapp
if not exist "%APP%" goto noapp

set "DATA=%~2"
if not defined DATA set "DATA=..\nedo-examples"
if not exist "%DATA%\two-layers\garment.npz" if exist "%DATA%\nedo-examples\two-layers\garment.npz" set "DATA=%DATA%\nedo-examples"
set "HAVEDATA="
if exist "%DATA%\two-layers\garment.npz" set "HAVEDATA=1"

if not exist snapshots mkdir snapshots
if not exist docs\images mkdir docs\images
del /q snapshots\*.png 2>nul
set "LOG=snapshots\timings.txt"
echo App: %APP%> "%LOG%"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> "%LOG%" 2>nul

rem         scene                 frames (60 frames = 1 simulated second)
call :shot  drape                 180
call :shot  three-layers          240
call :shot  jelly-pile            55
call :shot  curtain               150
call :shot  trampoline            90
call :shot  sphere                210
call :shot  beam-mass-ratio       60
call :shot  beam-stiffness-ratio  60
if not defined HAVEDATA goto nodata
call :shot  two-layers            360
call :shot  basketball            205
call :shot  breakdancing          372
call :shot  jump                  384
call :shot  ballet                384
call :shot  twist                 600
call :shot  franka                600
call :shot  rumba                 144
call :shot  kick                  144
call :shot  squishy-ball          40
call :shot  teapot-random         120
call :shot  teapot-flat           120
goto convert

:nodata
echo.
echo NeDO example data not found in "%DATA%", so 12 scenes were skipped.
echo Pass its location as the second argument.

:convert
echo.
echo Converting to JPG...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.Drawing; $out=(Resolve-Path 'docs\images').Path; Get-ChildItem 'snapshots\*.png' | ForEach-Object { $i=[System.Drawing.Image]::FromFile($_.FullName); $i.Save((Join-Path $out ($_.BaseName+'.jpg')),[System.Drawing.Imaging.ImageFormat]::Jpeg); $i.Dispose() }"
if errorlevel 1 echo Conversion failed. The PNG files are still in the snapshots folder.
echo.
echo ==== Timings ====
type "%LOG%"
echo.
echo Snapshots: docs\images     Timings: %LOG%
exit /b 0

:shot
echo.
echo ---- %1: %2 frames
if defined HAVEDATA goto withdata
"%APP%" --scene %1 --frames %2 --screenshot "snapshots\%1.png" > snapshots\last.txt 2>&1
goto check
:withdata
"%APP%" --scene %1 --frames %2 --screenshot "snapshots\%1.png" --data "%DATA%" > snapshots\last.txt 2>&1
:check
if errorlevel 1 goto failed
findstr /c:"ms per step" /c:"unstable" snapshots\last.txt
findstr /c:"ms per step" /c:"unstable" snapshots\last.txt >> "%LOG%"
exit /b 0
:failed
echo FAILED: %1
echo FAILED: %1>> "%LOG%"
type snapshots\last.txt
type snapshots\last.txt>> "%LOG%"
if exist "snapshots\%1.png" del /q "snapshots\%1.png"
exit /b 0

:noapp
echo nedo_app.exe not found. Build the project first, or run:
echo   tools\snapshots.bat path\to\nedo_app.exe
exit /b 1
