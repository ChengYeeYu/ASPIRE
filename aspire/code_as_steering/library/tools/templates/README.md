# tools/templates: program templates

Programs that a compiler or `adapt.py` fills in (placeholders in CAPITALS, e.g. `ADAPTER_PATH`, `DEMO_PATH`, `OUT_DIR`) and writes
next to its output. Do not run a template directly.

| template | filled by | what the program does |
|---|---|---|
| `adapter_program.py` | `tools/adapters/compile.py`, `adapt.py` | attach a compiled LoRA adapter |
| `routed_adapter_program.py` | `adapt.py` | attach the adapter only when the VLA's own instruction × scene key matches (`tools/adapters/router.py`) |
| `routed_program.py` | `tools/adapters/adapt_routed.py` | routed LoRA (older routing entry) |
| `routed_path_program.py` | weight-program entries | routed appended-unit circuit (`tools/weight_programs/wcircuit.py`) |
| `circuit_program.py` | `tools/weight_programs/compile_taskpath.py` | apply appended-unit circuits (task path) |
| `edit_program.py` | `tools/weight_programs/compile_assoc.py` | apply an instruction → value association edit |
| `vec_program.py` | `tools/weight_programs/compile_assoc.py` | add a steering vector at an expert layer |
| `replay_program.py` | `adapt.py` | replay a demonstration with real observations (adaptation-only data generator) |
| `track_program.py` | experiments | record tracked object positions along a demo |
| `example_program.py` | — | annotated example of the program interface (`setup`, `program`, `on_step`, `on_end`) |
