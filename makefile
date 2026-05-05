.PHONY: setup install run test clean all

ifeq ($(OS),Windows_NT)
    PYTHON    := python
    RM_CACHE  := for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
    RM_WANDB  := if exist wandb rd /s /q wandb
    SETUP_MSG := Ambiente criado. Ative com: venv\Scripts\activate
else
    PYTHON    := python3
    RM_CACHE  := find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    RM_WANDB  := rm -rf wandb/
    SETUP_MSG := Ambiente criado. Ative com: source venv/bin/activate
endif


setup:
	$(PYTHON) -m venv venv
	@echo $(SETUP_MSG)

install:
	pip install -r requirements.txt

run:
	$(PYTHON) -m pipelines.run_pipeline

test:
	pytest tests/ -v

clean:
	$(RM_CACHE)
	$(RM_WANDB)
	@echo Limpeza concluida.


all: install run 
