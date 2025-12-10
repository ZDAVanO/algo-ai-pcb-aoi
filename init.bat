@echo off
python -m venv .venv
call .venv\Scripts\activate.bat

if exist "requirements.txt" (
    pip install -r requirements.txt
)

pause