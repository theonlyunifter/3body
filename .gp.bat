chcp 65001 >nul
@echo off
setlocal

if "%~1"=="" (
    set /p msg="请输入提交说明: "
) else (
    set "msg=%~1"
)

if "%msg%"=="" (
    echo [错误] 提交说明不能为空
    exit /b 1
)

git status

git add .
if errorlevel 1 (
    echo [错误] git add 失败
    exit /b 1
)

git diff --cached --quiet
if %errorlevel%==0 (
    echo [提示] 没有需要提交的变更，跳过 commit
) else (
    git commit -m "%msg%"
    if errorlevel 1 (
        echo [错误] git commit 失败
        exit /b 1
    )
)

git push
if errorlevel 1 (
    echo [错误] git push 失败，远程可能有更新，请先手动 git pull
    exit /b 1
)

echo [完成] 已提交并推送
endlocal
echo 执行完成
cmd /k