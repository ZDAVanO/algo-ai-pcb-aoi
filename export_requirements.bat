@echo off
echo Exporting requirements.txt from uv.lock...
uv export --no-hashes --format requirements-txt > requirements.txt
echo Done.
pause