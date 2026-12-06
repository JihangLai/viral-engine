@echo off
cd /d %~dp0
call .venv_312\Scripts\activate
streamlit run web_ui.py
pause