@echo off
echo Starting BTC Oracle...
call btc_env\Scripts\activate.bat
streamlit run app.py
pause
