@echo off
cd /d "%~dp0.."
if not defined PY set PY=python
set PYTHONIOENCODING=utf-8
set LOG=logs\phase9.log
%PY% -X utf8 scripts\phase9_retrain.py prepare >> %LOG% 2>&1 || exit /b 1
%PY% -X utf8 scripts\phase9_retrain.py run --seeds 1 >> %LOG% 2>&1 || exit /b 1
%PY% -X utf8 scripts\build_scenarios.py --processed-dir data/processed_li_medium --raw-csv "../../LI-Medium_Trans.csv" --scenarios base_strict,mule_chain,cross_bank_fx,cycle,rfd_fan_in,rfd_fan_out,rfd_intermediary --keep-awake >> %LOG% 2>&1 || exit /b 1
%PY% -X utf8 scripts\phase9_retrain.py li --seeds 1,2,3 >> %LOG% 2>&1 || exit /b 1
%PY% -X utf8 scripts\phase9_retrain.py run --seeds 2,3 >> %LOG% 2>&1 || exit /b 1
%PY% -X utf8 scripts\phase9_retrain.py report >> %LOG% 2>&1 || exit /b 1
echo PHASE9_DONE >> %LOG%
