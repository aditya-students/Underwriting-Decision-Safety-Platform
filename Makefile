.PHONY: install lint format typecheck test coverage clean

PYTHON ?= .venv/Scripts/python.exe
PYTEST ?= .venv/Scripts/pytest.exe
RUFF ?= .venv/Scripts/ruff.exe
MYPY ?= .venv/Scripts/mypy.exe

install:
	uv pip install --python $(PYTHON) -r requirements.txt
	uv pip install --python $(PYTHON) -e . --no-deps

lint:
	$(RUFF) check src tests

format:
	$(RUFF) format --check src tests

typecheck:
	$(MYPY) src

test:
	$(PYTEST) -v

coverage:
	$(PYTEST) --cov=src/underwriting --cov-report=term-missing

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
