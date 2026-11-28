@echo off
rem Spusti oba pristupy jednim dvojklikem: server Clavi (okno 1) a spolecnou aplikaci (okno 2), pak otevre prohlizec.
rem Predpoklada strukturu repozitare:  <repozitar>\clavi\spustit.bat  a  <repozitar>\cdc\config.yaml
cd /d "%~dp0"
for %%I in ("%~dp0..\cdc") do set "A1=%%~fI"
if not exist "%A1%\config.yaml" goto nofolder

rem XML pro prototypy vyznamove vrstvy: clavi\data\synthetic, jinak data pristupu 1
set "TRAIN=data\synthetic"
if not exist "%TRAIN%" set "TRAIN=%A1%\data\raw"
rem ukazkove pripady pro "Ukazkova data" a "Prepocitat": clavi\data\restyled, jinak stejna XML
set "CASES=data\restyled"
if not exist "%CASES%" set "CASES=%TRAIN%"
if not exist "%TRAIN%" goto nodata

start "Clavi server - nezavirat" cmd /k py serve.py --train "%TRAIN%" --sem intfloat/multilingual-e5-large --sem-threshold 0.4 --llm qwen2.5:7b --cases-dir "%CASES%" --approach1 "%A1%"
start "Spolecna aplikace - nezavirat" /d "%A1%" cmd /k py -m streamlit run dashboard/combined.py --server.headless true
echo Spoustim... prohlizec se otevre za 20 sekund. Clavi se nacita asi minutu.
timeout /t 20 /nobreak >nul
start "" http://localhost:8501
exit /b 0

:nofolder
echo Nenalezena slozka pristupu 1:
echo "%A1%"
echo Soubor spustit.bat musi lezet ve slozce clavi vedle slozky cdc.
pause
exit /b 1

:nodata
echo Chybi data pacientu. Vlozte XML soubory do "%A1%\data\raw" (viz README.md).
pause
exit /b 1
