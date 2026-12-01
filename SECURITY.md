# Security

This repository contains synthetic data only: generated message histories, model responses to them,
analysis code and a manuscript. It holds no patient data, no credentials and no personal data other
than the author's name and ORCID.

- API keys are read from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) at run time and
  are never written to disk by the scripts. `.env` files and key files are ignored by git.
- The scripts that call paid APIs enforce a spending cap per model (`--cap`).
- The local runner talks only to `127.0.0.1:11434` (Ollama).

If you find a credential or personal data in this repository, please open an issue without quoting
the value, or contact the author through the ORCID record given in the paper.
