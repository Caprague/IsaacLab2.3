@echo off
rem Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
rem All rights reserved.
rem
rem SPDX-License-Identifier: BSD-3-Clause

rem =============================================================================
rem generate_zip.bat -- Windows port of generate_zip.sh
rem
rem Creates a portable ZIP of this Isaac Lab project. By default the archive is
rem written next to the project folder and excludes Git metadata, the external
rem Isaac Sim link, regenerable caches and the training data under logs/rsl_rl.
rem The (empty) directory logs/rsl_rl is preserved.
rem
rem Requires: robocopy, 7-Zip (7z.exe), certutil, powershell.
rem
rem Usage:
rem   generate_zip.bat
rem   generate_zip.bat --output D:\path\to\project.zip
rem   generate_zip.bat --dry-run
rem =============================================================================

setlocal EnableExtensions EnableDelayedExpansion

for %%I in ("%~dp0.") do set "PROJECT_ROOT=%%~fI"
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_NAME=%%~nxI"
for %%I in ("%PROJECT_ROOT%\..") do set "PROJECT_PARENT=%%~fI"

set "OUTPUT_PATH="
set "NO_ROOT_FOLDER=0"
set "COMPRESSION_LEVEL=6"
set "FORCE=0"
set "DRY_RUN=0"
set "TEMP_ZIP="
set "STAGING_PARENT="

rem ---------------------------------------------------------------------------
rem Argument parsing
rem ---------------------------------------------------------------------------
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--output" goto arg_output
if /i "%~1"=="--no-root-folder" goto arg_no_root_folder
if /i "%~1"=="--compression-level" goto arg_compression_level
if /i "%~1"=="--force" goto arg_force
if /i "%~1"=="--dry-run" goto arg_dry_run
if /i "%~1"=="-h" goto arg_help
if /i "%~1"=="--help" goto arg_help
echo [ERROR] Unknown argument: %~1 1>&2
call :usage 1>&2
goto fail

:arg_output
if "%~2"=="" (
    echo [ERROR] --output requires a path argument 1>&2
    goto fail
)
set "OUTPUT_PATH=%~2"
shift
shift
goto parse_args

:arg_no_root_folder
set "NO_ROOT_FOLDER=1"
shift
goto parse_args

:arg_compression_level
if "%~2"=="" (
    echo [ERROR] --compression-level requires an argument 1>&2
    goto fail
)
set "COMPRESSION_LEVEL=%~2"
shift
shift
goto parse_args

:arg_force
set "FORCE=1"
shift
goto parse_args

:arg_dry_run
set "DRY_RUN=1"
shift
goto parse_args

:arg_help
call :usage
goto finish_ok

:args_done

rem ---------------------------------------------------------------------------
rem Validation
rem ---------------------------------------------------------------------------
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"`) do set "TIMESTAMP=%%I"
if not defined TIMESTAMP (
    echo [ERROR] Unable to read the current time. 1>&2
    goto fail
)
if not defined OUTPUT_PATH set "OUTPUT_PATH=%PROJECT_PARENT%\%PROJECT_NAME%-%TIMESTAMP%.zip"

call :validate_level "%COMPRESSION_LEVEL%"
if errorlevel 1 (
    echo [ERROR] Compression level must be an integer between 0 and 9: %COMPRESSION_LEVEL% 1>&2
    goto fail
)

rem Resolve 7-Zip: SEVENZIP override, then PATH "7z", then Program Files.
set "SZ="
if defined SEVENZIP (
    if exist "%SEVENZIP%" set "SZ=%SEVENZIP%"
)
if not defined SZ (
    for /f "delims=" %%P in ('where 7z 2^>nul') do if not defined SZ set "SZ=%%P"
)
if not defined SZ if exist "%ProgramFiles%\7-Zip\7z.exe" set "SZ=%ProgramFiles%\7-Zip\7z.exe"
if not defined SZ if exist "%ProgramFiles(x86)%\7-Zip\7z.exe" set "SZ=%ProgramFiles(x86)%\7-Zip\7z.exe"
if not defined SZ (
    echo [ERROR] 7-Zip (7z.exe) not found. Install 7-Zip or set SEVENZIP to its path. 1>&2
    goto fail
)
where robocopy >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Missing command: robocopy 1>&2
    goto fail
)
where powershell >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Missing command: powershell 1>&2
    goto fail
)
where certutil >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Missing command: certutil 1>&2
    goto fail
)

rem Resolve a relative output path against the current directory.
for %%I in ("%OUTPUT_PATH%") do set "OUTPUT_PATH=%%~fI"

call :is_inside_project "%OUTPUT_PATH%"
if defined INSIDE (
    echo [ERROR] The output ZIP must be outside the project folder, otherwise it would be packed into itself. 1>&2
    goto fail
)

if exist "%OUTPUT_PATH%\" (
    echo [ERROR] Output path is a directory: %OUTPUT_PATH% 1>&2
    goto fail
)
if exist "%OUTPUT_PATH%" if "%FORCE%"=="0" (
    echo [ERROR] Output file already exists: %OUTPUT_PATH% 1>&2
    echo         Use --force to overwrite, or --output to pick another path. 1>&2
    goto fail
)

rem ---------------------------------------------------------------------------
rem Build the staging view
rem ---------------------------------------------------------------------------
rem Concurrent shells can produce identical %RANDOM% sequences, so retry until a
rem fresh directory has been created. The marker file makes cleanup safe: only a
rem directory that this run created can ever be removed again.
set "STAGING_ATTEMPT=0"
:make_staging
set /a STAGING_ATTEMPT+=1
set "STAGING_PARENT=%TEMP%\isaaclab-zip-%RANDOM%%RANDOM%%RANDOM%"
if exist "%STAGING_PARENT%\" goto make_staging_retry
mkdir "%STAGING_PARENT%" >nul 2>nul
if errorlevel 1 goto make_staging_retry
> "%STAGING_PARENT%\.isaaclab-zip-staging" echo owned
goto staging_ready

:make_staging_retry
if %STAGING_ATTEMPT% GEQ 8 (
    echo [ERROR] Unable to create temporary directory under %TEMP% 1>&2
    goto fail
)
goto make_staging

:staging_ready
set "STAGED_PROJECT=%STAGING_PARENT%\%PROJECT_NAME%"
mkdir "%STAGED_PROJECT%\logs\rsl_rl" >nul 2>nul

echo ============================================================
echo   Isaac Lab ZIP Generator
echo ============================================================
echo   Project     : %PROJECT_ROOT%
echo   Output      : %OUTPUT_PATH%
echo   Compression : %COMPRESSION_LEVEL%
set "ROOT_FOLDER_TEXT=yes"
if "%NO_ROOT_FOLDER%"=="1" set "ROOT_FOLDER_TEXT=no"
echo   Root folder : %ROOT_FOLDER_TEXT%
echo ============================================================
echo [INFO] Building the filtered staging view ...

robocopy "%PROJECT_ROOT%" "%STAGED_PROJECT%" /E /COPY:DAT /DCOPY:T /SL /R:1 /W:1 /NFL /NDL /NJH /NJS /NP ^
    /XD "%PROJECT_ROOT%\.git" "%PROJECT_ROOT%\_isaac_sim" "%PROJECT_ROOT%\logs\rsl_rl" ^
        ".cache" ".codex" ".idea" ".ipynb_checkpoints" ".mypy_cache" ".nox" ".pytest_cache" ^
        ".qoder" ".ruff_cache" ".thumbs" ".tox" ".venv" "__pycache__" "node_modules" "venv" ^
        "*.egg-info" ".qoder-*" ".codex-*" ^
    /XF ".DS_Store" "Thumbs.db" "*.pyc" "*.pyo" "*.tmp"
if !ERRORLEVEL! GEQ 8 (
    echo [ERROR] robocopy failed with exit code !ERRORLEVEL! 1>&2
    goto fail
)

rem Keep logs/rsl_rl as an empty directory in the archive.
mkdir "%STAGED_PROJECT%\logs\rsl_rl" >nul 2>nul

call :collect_stats
if not "%FILE_COUNT%"=="" echo   Files       : %FILE_COUNT%
if not "%DIRECTORY_COUNT%"=="" echo   Directories : %DIRECTORY_COUNT%
if not "%SOURCE_SIZE%"=="" echo   Source size : %SOURCE_SIZE%
echo   Preserved   : logs/rsl_rl/

if "%DRY_RUN%"=="1" (
    echo [OK] Dry run finished, no ZIP was created.
    goto finish_ok
)

rem ---------------------------------------------------------------------------
rem Create the ZIP via 7-Zip (-tzip -mx=N, level 0-9)
rem ---------------------------------------------------------------------------
for %%I in ("%OUTPUT_PATH%") do set "OUTPUT_DIR=%%~dpI"
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%" >nul 2>nul

set "TEMP_ZIP=%OUTPUT_PATH%.tmp.%RANDOM%.zip"
for /f "usebackq delims=" %%S in (`powershell -NoProfile -Command "[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()"`) do set "START_SECONDS=%%S"

set "SZ_RC=1"
if "%NO_ROOT_FOLDER%"=="1" goto zip_without_root
pushd "%STAGING_PARENT%"
"%SZ%" a -tzip -mx=%COMPRESSION_LEVEL% -y "%TEMP_ZIP%" "%PROJECT_NAME%"
set "SZ_RC=!ERRORLEVEL!"
popd
goto zip_written

:zip_without_root
pushd "%STAGED_PROJECT%"
"%SZ%" a -tzip -mx=%COMPRESSION_LEVEL% -y "%TEMP_ZIP%" .
set "SZ_RC=!ERRORLEVEL!"
popd

:zip_written
if not "!SZ_RC!"=="0" (
    echo [ERROR] Failed to create the ZIP, 7-Zip exit code: !SZ_RC! 1>&2
    goto fail
)

"%SZ%" t -tzip "%TEMP_ZIP%" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] ZIP integrity check failed. 1>&2
    goto fail
)

move /y "%TEMP_ZIP%" "%OUTPUT_PATH%" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Unable to write the output file: %OUTPUT_PATH% 1>&2
    goto fail
)
set "TEMP_ZIP="

for %%I in ("%OUTPUT_PATH%") do set "ARCHIVE_BYTES=%%~zI"
call :human_size "%ARCHIVE_BYTES%" ARCHIVE_SIZE

set "SHA256="
for /f "usebackq skip=1 delims=" %%H in (`certutil -hashfile "%OUTPUT_PATH%" SHA256 2^>nul`) do (
    if not defined SHA256 (
        set "HASH_LINE=%%H"
        set "HASH_LINE=!HASH_LINE: =!"
        if not "!HASH_LINE!"=="" set "SHA256=!HASH_LINE!"
    )
)
if not defined SHA256 set "SHA256=(unavailable)"

set "END_SECONDS=%START_SECONDS%"
for /f "usebackq delims=" %%S in (`powershell -NoProfile -Command "[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()"`) do set "END_SECONDS=%%S"
set /a DURATION=END_SECONDS-START_SECONDS
if %DURATION% LSS 0 set "DURATION=0"

echo ============================================================
echo [OK] ZIP created
echo   Archive     : %OUTPUT_PATH%
echo   Archive size: %ARCHIVE_SIZE%
echo   SHA-256     : %SHA256%
echo   Duration    : %DURATION%s
echo ============================================================
goto finish_ok

rem ---------------------------------------------------------------------------
rem Subroutines
rem ---------------------------------------------------------------------------
:validate_level
rem Succeeds only for a single digit 0-9.
setlocal
set "LVL=%~1"
echo(%LVL%| findstr /r /x "[0-9]" >nul
endlocal & exit /b %ERRORLEVEL%

:is_inside_project
rem Sets INSIDE=1 when %1 lies inside PROJECT_ROOT.
set "INSIDE="
set "CIP=%~dp1"
if "%CIP:~-1%"=="\" set "CIP=%CIP:~0,-1%"
:cip_loop
if /i "%CIP%"=="%PROJECT_ROOT%" goto cip_found
for %%I in ("%CIP%\..") do set "CIP_NEXT=%%~fI"
if /i "%CIP_NEXT%"=="%CIP%" goto :eof
set "CIP=%CIP_NEXT%"
goto cip_loop

:cip_found
set "INSIDE=1"
goto :eof

:collect_stats
rem Counts files and directories and sums up the staged source size.
set "FILE_COUNT=0"
for /f %%C in ('dir /s /b /a-d "%STAGED_PROJECT%" 2^>nul ^| find /c /v ""') do set "FILE_COUNT=%%C"
set "SUBDIR_COUNT=0"
for /f %%C in ('dir /s /b /ad "%STAGED_PROJECT%" 2^>nul ^| find /c /v ""') do set "SUBDIR_COUNT=%%C"
set /a DIRECTORY_COUNT=SUBDIR_COUNT+1
set "SOURCE_BYTES=0"
set "STAGED_Q=%STAGED_PROJECT:'=''%"
for /f "usebackq delims=" %%S in (`powershell -NoProfile -Command "$a=Get-ChildItem -LiteralPath '%STAGED_Q%' -Recurse -Force -File -ErrorAction SilentlyContinue; $t=0; foreach($f in $a){$t+=$f.Length}; $t"`) do set "SOURCE_BYTES=%%S"
call :human_size "%SOURCE_BYTES%" SOURCE_SIZE
goto :eof

:human_size
rem %1 = byte count, %2 = name of the output variable.
setlocal EnableDelayedExpansion
set "HSIZE=0B"
for /f "usebackq delims=" %%H in (`powershell -NoProfile -Command "$b=[double]'%~1'; if($b -ge 1073741824){'{0:0.0}G' -f ($b/1073741824)} elseif($b -ge 1048576){'{0:0.0}M' -f ($b/1048576)} elseif($b -ge 1024){'{0:0.0}K' -f ($b/1024)} else {'{0:0}B' -f $b}"`) do set "HSIZE=%%H"
endlocal & set "%~2=%HSIZE%"
goto :eof

:usage
echo.
echo Usage: %~nx0 [options]
echo.
echo Options:
echo   --output PATH              Write the ZIP to PATH.
echo   --no-root-folder           Do not keep the %PROJECT_NAME% folder inside the ZIP.
echo   --compression-level N      ZIP compression level, 0-9, default 6.
echo   --force                    Overwrite an existing output file.
echo   --dry-run                  Build the staging view and print stats only.
echo   -h, --help                 Show this help.
echo.
goto :eof

:cleanup
if defined TEMP_ZIP if exist "%TEMP_ZIP%" del /f /q "%TEMP_ZIP%" >nul 2>nul
set "TEMP_ZIP="
if not defined STAGING_PARENT goto :eof
if not exist "%STAGING_PARENT%\.isaaclab-zip-staging" goto :eof
rmdir /s /q "%STAGING_PARENT%" >nul 2>nul
set "STAGING_PARENT="
goto :eof

:fail
call :cleanup
endlocal
exit /b 1

:finish_ok
call :cleanup
endlocal
exit /b 0