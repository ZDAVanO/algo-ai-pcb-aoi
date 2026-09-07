@echo off
echo Starting Streamlit on default port...
uv run python -m streamlit run src/main_st.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] Failed to start on default port (e.g. port reserved by Windows).
    echo Retrying on fallback port 8080...
    echo.
    uv run python -m streamlit run src/main_st.py --server.port 8080
)
pause