# Prescription paper: file layout

Build: upload this whole folder to Overleaf (or run `pdflatex main; bibtex main; pdflatex main; pdflatex main`).

| File | Contents |
|---|---|
| `main.tex` | Text of the paper; includes every figure and table with `\input` |
| `refs.bib` | The 36 cited references (27 from 2020 or later) |
| `figures/fig_pipe.tex` | Fig. 1, reader pipeline (schematic) |
| `figures/fig_curves.tex` | Validation CER during fine-tuning vs from scratch |
| `figures/fig_strata.tex` | Seen vs unseen names, val-A and test-A |
| `figures/fig_trade.tex` | Exact reads vs wrong-real-drug rate per decoder |
| `figures/fig_riskcov.tex` | Risk-coverage and wrong-drug share among accepted words |
| `figures/fig_examples.tex` | Test-A images per outcome class |
| `figures/*.dat`, `figures/examples/` | Data and images the figures read (made by `research/scripts/make_rx_figures.py`) |
| `figures/rendered/` | The same figures as standalone PNG (300 dpi) and PDF (`research/scripts/render_rx_figures.py`) |
| `tables/tab_impl.tex` | Stage-2 settings |
| `tables/tab_transfer.tex` | IAM pre-training vs from scratch |
| `tables/tab_dec.tex` | Decoders on val-A |
| `tables/tab_conf.tex` | Confidence scores and risk at coverage |
| `tables/tab_test.tex` | Single test read |
| `tables/tab_gap.tex` | Seen/unseen reweighting of val-A to the test mix |
| `tables/tab_lit.tex` | What prescription-reading studies measure |
