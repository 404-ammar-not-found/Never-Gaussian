# Reproduce everything: make all   (see README.md for requirements and timings)
PY := visualisations/.venv/bin/python

.PHONY: all setup test figures lean report poster clean

all: test figures lean report poster

setup: $(PY)
$(PY): visualisations/requirements.txt
	python3 -m venv visualisations/.venv
	$(PY) -m pip install -q -r visualisations/requirements.txt
	touch $(PY)

test: $(PY)
	cd visualisations && .venv/bin/python test_theory.py

figures: $(PY)
	cd visualisations && .venv/bin/python long_run_laws.py && .venv/bin/python gd_vs_sgd.py

lean:
	cd lean && lake exe cache get && lake build

report:
	cd report && latexmk -pdf -interaction=nonstopmode report.tex

poster:
	cd poster && latexmk -pdf -interaction=nonstopmode poster.tex \
		&& latexmk -pdf -interaction=nonstopmode poster_a1.tex \
		&& latexmk -pdf -interaction=nonstopmode references.tex

clean:
	cd report && latexmk -c
	cd poster && latexmk -c poster.tex poster_a1.tex references.tex
