@echo off
rem Label review page (tools/review_missing_labels.py). Keep this window open while reviewing.
cd /d "%~dp0"
py -3.12 tools\review_missing_labels.py serve
pause
