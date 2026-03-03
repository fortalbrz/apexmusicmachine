@echo off
set PYTHONPATH=src;%PYTHONPATH%
if "%1"=="" (
    python -m apexmusic --verbose test %2 %3 %4 %5 %6 %7 %8 %9
) else (
    python -m apexmusic --verbose %1 %2 %3 %4 %5 %6 %7 %8 %9 
)