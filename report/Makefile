# Build the report: `make` (needs tectonic on PATH, or set TECTONIC=/path/to/tectonic).
TECTONIC ?= tectonic

main.pdf: main.tex refs.tex $(wildcard sections/*.tex) $(wildcard figures/*) neurips_2026.sty
	$(TECTONIC) -X compile --keep-logs main.tex

clean:
	rm -f main.pdf main.log main.aux main.out

.PHONY: clean
