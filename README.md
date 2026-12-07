# MJC Labs studies

Mr. Jackdaw Company runs short research studies out of curiosity and publishes them on [mrjackdaw.com](https://mrjackdaw.com). Each study asks one question of public data, answers it as far as the data allow, and keeps the code that produced every number here, so anyone can rerun or challenge it.

The authors are software engineers working with an AI model, not professional researchers in the fields the studies touch. Every study names its assumptions, quotes the published results it is checked against, and says where its own analysis is unverified.

## Studies

Each study arrives here when its article is published.

| Study | Question |
|---|---|
| [tres2b-albedo](tres2b-albedo/README.md) | TrES-2b: how dark is the planet? |

## How a study folder is laid out

Each study is a top-level folder that stands on its own: its own README, documents, code, environment lockfile and derived results. Raw downloads (`data/`), run outputs (`out/`) and the Python environment (`.venv/`) stay out of version control; a fetch step in each study's code recreates its raw data from the original archives, and `docs/references.md` cites each paper it relies on.

## Licence

Code is MIT-licensed (`LICENSE`); each study's documents and derived results are CC BY 4.0 (`LICENSE-docs`). Cited papers and downloaded datasets belong to their authors and archives and are covered by neither.
