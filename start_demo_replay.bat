@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting Agentic Retail Analyst demo (replay backend, no model needed)...
python demo.py
