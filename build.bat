@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Default paths for this machine; edit the two lines if your tools live elsewhere.
if not defined SFML_ROOT set "SFML_ROOT=C:\SFML-My"
set "CXX=D:\LenovoSoftstore\Install\embarcadero dev c++\Dev-Cpp\TDM-GCC-64\bin\g++.exe"
if not exist "%CXX%" set "CXX=g++"

if not exist "%SFML_ROOT%\include\SFML\Graphics.hpp" (
    echo [build] SFML headers were not found under "%SFML_ROOT%".
    echo [build] Set SFML_ROOT to the SFML folder and run again.
    exit /b 1
)

echo [build] compiler   : %CXX%
echo [build] SFML root  : %SFML_ROOT%
"%CXX%" -std=c++14 -O2 -Wall -Wextra -finput-charset=UTF-8 -I. -Iinclude -I"%SFML_ROOT%\include" 3bd.cpp -o 3body.exe -L"%SFML_ROOT%\lib" -lsfml-graphics -lsfml-window -lsfml-system
if errorlevel 1 (
    echo [build] compiling 3bd.cpp failed.
    exit /b 1
)
echo [build] built 3body.exe

if not exist tests mkdir tests
"%CXX%" -std=c++14 -O2 -I. -Iinclude tests\test_symplectic.cpp -o tests\test_symplectic.exe
if errorlevel 1 (
    echo [build] compiling tests\test_symplectic.cpp failed.
    exit /b 1
)
echo [build] built tests\test_symplectic.exe
"%CXX%" -std=c++14 -O2 -I. -Iinclude tests\test_threebody.cpp -o tests\test_threebody.exe
if errorlevel 1 (
    echo [build] compiling tests\test_threebody.cpp failed.
    exit /b 1
)
echo [build] built tests\test_threebody.exe
"%CXX%" -std=c++14 -O2 -I. -Iinclude tests\test_thermal.cpp -o tests\test_thermal.exe
if errorlevel 1 (
    echo [build] compiling tests\test_thermal.cpp failed.
    exit /b 1
)
echo [build] built tests\test_thermal.exe
echo [build] OK. Run 3body.exe, or run the tests in tests\ for the numerical checks.
exit /b 0
