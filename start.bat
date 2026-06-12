@echo off
chcp 65001 >nul
echo.
echo  ======================================
echo   YT-Notion Sync Agent  ^|  Starting...
echo  ======================================
echo.

cd /d "%~dp0backend"

if not exist ".env" (
    echo  [!] .env 파일이 없습니다. .env.example 을 복사해서 설정하세요.
    echo.
    copy ".env.example" ".env" >nul 2>&1
    echo  .env 파일을 생성했습니다. API 키를 입력 후 다시 실행하세요.
    echo.
    pause
    exit /b 1
)

echo  [1/2] 패키지 설치 중...
pip install -r requirements.txt --quiet

echo  [2/2] 서버 시작 중...
echo.
echo  열기: http://localhost:8000
echo.
start "" "http://localhost:8000"

python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
