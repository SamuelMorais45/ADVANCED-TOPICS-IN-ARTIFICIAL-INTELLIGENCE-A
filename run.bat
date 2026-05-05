@echo off
echo ============================================
echo  Instalando dependencias...
echo ============================================
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo ERRO: Falha ao instalar dependencias.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Rodando o pipeline de treinamento...
echo ============================================
python pipelines/run_pipeline.py
if %ERRORLEVEL% neq 0 (
    echo ERRO: Falha ao executar o pipeline.
    pause
    exit /b 1
)

echo.
echo Pipeline finalizado com sucesso!
pause
