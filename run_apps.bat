@echo off
rem NCAA Lacrosse: Projections on 8720, Analytics on 8730 (see ~/PORTS.md)
cd /d "%~dp0"
start "NCAA Projections" python -m streamlit run projections_app.py --server.port 8720
start "NCAA Analytics" python -m streamlit run analytics_app.py --server.port 8730
