@echo off
echo ============================================
echo   BTC Oracle - One-Click Setup (Windows)
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found!
    echo Please install Anaconda from: https://www.anaconda.com/download
    echo Then re-run this script.
    pause
    exit /b 1
)

echo [1/5] Creating virtual environment...
python -m venv btc_env
if %errorlevel% neq 0 goto error

echo [2/5] Activating environment...
call btc_env\Scripts\activate.bat

echo [3/5] Upgrading pip...
python -m pip install --upgrade pip --quiet

echo [4/5] Installing packages...
pip install streamlit yfinance pandas numpy scikit-learn plotly --quiet

echo [5/5] Trying TA-Lib (optional, installs pre-built wheel)...
pip install TA-Lib --quiet 2>nul
if %errorlevel% neq 0 (
    echo     TA-Lib not available - using built-in indicators (still works great!)
)

echo.
echo ============================================
echo   Setup complete! Starting BTC Oracle...
echo ============================================
echo   Open browser at: http://localhost:8501
echo   Press Ctrl+C to stop.
echo ============================================
echo.

streamlit run app.py
pause
goto end

:error
echo [ERROR] Setup failed. Try running as Administrator.
pause

:end
