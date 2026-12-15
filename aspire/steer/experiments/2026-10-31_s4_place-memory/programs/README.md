# Old versions: place-memory bank

`swap_bank.py` (adapter retrieval, v088) → `place_bank.py` → `place_bank2.py` (plate search + lever) → `place_bank7.py` (v3–v7:
true hold, scene gate, stall breaker, known-layout lever, contrastive spot C) → `place_bank8.py` (+ `cf_reach.py`, pmB3, 5 cm
descent). `compose_lan_bank.py` / `compose_lan_bank8.py`: language × layout composition. Flattened into
`library/tools/retrieval/run_place_bank.py`, `library/tools/perception/cf_reach.py` and `library/tools/retrieval/run_compose.py`
(env `MODE` renamed `BANK_MODE` / `COMPOSE_MODE`; the unused `cf:` composite path was dropped). v5, v6, v9, v10 were archived
before; see `library/INDEX.md` and `../JOURNAL.md`. Old paths: read, do not run.
