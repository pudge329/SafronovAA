@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

if not exist "meteo.db" (
    echo [run.bat] База данных не найдена. Запускаю init_db.py...
    python init_db.py
)

echo [run.bat] Запуск сервера метеостанции: http://127.0.0.1:5000
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5000"
python app.py
pause
