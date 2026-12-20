@echo off
rem Record Dr.PICZA3 <-> LPX-250 with Frida (see frida_serial_tap.py).
rem   tools\tap_drpicza.cmd plane            start Dr.PICZA3 and record
rem   tools\tap_drpicza.cmd plane --attach   Dr.PICZA3 is already open
set LABEL=%1
if "%LABEL%"=="" set LABEL=drpicza
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%~dp0frida_serial_tap.py" --label %LABEL% %2
