# Position of evidence in long patient-clinician message histories (ophthalmology)

Code, prompts generator, raw model responses and manuscript source for:

> Bruno Miolo. *Position of Evidence in Long Patient-Clinician Message Histories: Design and Pilot of a Controlled Test in Ophthalmology.* 2026.

The test moves one decisive block of messages to 5, 25, 50, 75 or 95% of an otherwise identical,
year-long message history between a patient, an ophthalmologist and the clinic (32K to 128K
nominal tokens), asks the question after or before the history, computes the answer with a
solver, and grades without a language-model judge.

All data are synthetic. No patient information is involved. Nothing here is clinical guidance.

## Layout

| Path | Content |
|---|---|
| `src/cpbench/medico.py` | Glaucoma scenario: generator, solver, renderer, validator |
| `src/cpbench/catarata.py` | Cataract scenario (diffractive-lens checklist): generator, solver, grader |
| `src/cpbench/grader.py` | Deterministic grader and error types (glaucoma scenario) |
| `src/cpbench/ollama_adapter.py` | Local runtime adapter with the truncation check |
| `scripts/piloto_local.py` | Local runs (Ollama), idempotent queue, raw responses to JSONL |
| `scripts/piloto_api.py` | API runs with a hard spend cap; keys from environment variables only |
| `scripts/repro_truncamento.py` | Reproduces the silent-truncation finding |
| `scripts/teste_opcoes_truncamento.py` | Tests the `truncate` and `shift` request options of the local runtime |
| `scripts/controle_curto.py` | Short-context control (4K-token histories) |
| `scripts/paper_assets.py` | Builds every table and figure and the data-derived numbers of the paper |
| `scripts/check_comments_only.py` | Verifies that an edit touched only comments and docstrings (syntax-tree comparison) |
| `scripts/make_arxiv.sh`, `scripts/make_metadata.py` | Build the arXiv source package and the submission metadata |
| `resultados/*.jsonl` | Raw responses of every call, including runs that were stopped and are not analysed in the paper |
| `PREREG_qwen38.md` | Plan and amendment for the second local model, committed before that run |
| `tests/` | 25 unit tests, including hash tests that pin the prompts of the reported runs |
| `paper/` | LaTeX source, generated fragments, figures, `build.sh` |

## Reproduce the tables and figures

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.13 was used
python3 -m unittest discover -s tests
sh paper/build.sh          # needs pdflatex; rebuilds paper/generated/, paper/figures/ and paper/main.pdf
```

No API key and no model are needed for this step: the analysis reads the JSONL files.

## Re-run the models

```bash
# local (Ollama 0.40.18 was used); the context window is set explicitly and checked on every call
python3 scripts/piloto_local.py --model qwen3.6:35b-a3b-q4_K_M --seeds 1-10 --qmodes fim inicio --tokens 32000 --densidade alta
python3 scripts/repro_truncamento.py --model qwen3.6:35b-a3b-q4_K_M --num-ctx 24576 51200
# replication of the position effect on ten new seeds (kept in its own file)
python3 scripts/piloto_local.py --model qwen3.6:35b-a3b-q4_K_M --seeds 11-20 --qmodes inicio fim --tokens 32000 --densidade explicita --out resultados/replicacao_explicita.jsonl

# commercial APIs (paid); set ANTHROPIC_API_KEY or OPENAI_API_KEY in the environment
.venv/bin/pip install anthropic openai
.venv/bin/python scripts/piloto_api.py --model claude-haiku-5-5 --cap 1 --seeds 1-8
```

Runs are idempotent: a call already present in the JSONL is skipped.

## Glossary of identifiers

Some identifiers are in Portuguese, the author's working language.

| Identifier | Meaning |
|---|---|
| `cenario`: `colirio`, `catarata` | scenario: glaucoma drops, cataract checklist |
| `densidade`: `baixa`, `alta`, `explicita` | G-isolated, G-dispersed, G-explicit (dispersed history with unambiguous wording); cataract rows carry `alta` and are told apart by the case id |
| case id suffix `-d50` | dense cataract variant (50% of exchanges are exam reports) |
| `qmode`: `fim`, `inicio`, `ambos` | question at the end, at the start, both |
| `p` | position of the decisive block as a fraction of the history |
| `tokens_target` | nominal length (Qwen tokenizer, 2.74 characters per token) |
| `n_disp_antes`, `n_disp_total` | dispersed events before the block, and in total |
| `truncation_suspect` | processed tokens differ from expected by more than 10%, or sit at the window limit |
| `piloto`, `resultados`, `truncamento` | pilot, results, truncation |

## Licence

Code: MIT. Raw model responses and generated prompts: CC BY 4.0. Manuscript: copyright of the author, under the licence stated on its arXiv page.
