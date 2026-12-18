# pdflatex + bibtex build for report.tex
MAIN   := report
LATEX  := pdflatex
BIBTEX := bibtex

# pdflatex flags: halt on error, don't stop on warnings
LATEXFLAGS := -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: all clean cleanall

all: $(MAIN).pdf

# full build: enough passes to resolve refs, citations, and the longest-label
$(MAIN).pdf: $(MAIN).tex spconf.sty bibl_conf.bib IEEEbib.bst dft-performance.pdf
	$(LATEX) $(LATEXFLAGS) $(MAIN)
	$(BIBTEX) $(MAIN)
	$(LATEX) $(LATEXFLAGS) $(MAIN)
	$(LATEX) $(LATEXFLAGS) $(MAIN)

# rebuild when only the bib changes
$(MAIN).bbl: bibl_conf.bib IEEEbib.bst
	$(BIBTEX) $(MAIN)

# clean intermediates
clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz

# clean everything including pdf
cleanall: clean
	rm -f $(MAIN).pdf