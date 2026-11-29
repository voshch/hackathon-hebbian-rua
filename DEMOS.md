# Put-fork-in-pot demos (teach /mark flow)

Use the real teach recording path. Jog skills are **not** part of the transcript;
Gemini `action_sequence` calls are. Label comes from **`/try` → `/good` or `/bad`**.

## One demo — exact sequence

The fork must **already be in the jaws** before teach. Do **not** run
`fork_shiny.trials` for demos — that also inserts/puts down. Use **hold only**:

```bash
# 1) Scene + attach fork in gripper (no place / no drop)
uv run hk scenario place_only
# Prefer weld hold (visible in jaws). If the arm is effort-tripped, use the
# no-move attach instead:
uv run python -m hackathon.agents.fork_shiny.hold --kind fork --held weld
# fallback (no arm motion):  uv run python tooling/attach_fork_now.py

# 2) Teach session (place into pot only — tell Gemini the fork is already held)
hk solve -i teach
```

Inside teach:

```text
/object fork          # hover near the held fork; anchors + starts recording
/slot pot             # hover over the pot/caddy opening
/mark                 # record from here
fork is already held; do not pick it up; move to the pot, lower handle-first, open, retreat
/save place tines,tilt=20
                      # optional held note only — what you observed, not invented
                      # examples: pinched_tip | leading=handle,tilt=45 | free text
/try place            # replay the just-saved (or best) place solution
/good                 # or /bad — sets Solution.label and successes/tries
```

Session artifacts: `data/agents/teach/<stamp>/transcript.jsonl` (+ wrist JPEGs).  
Kept solutions: `kb/objects/fork.json` under `place.pot[]` (or your slot name).

## Reset between runs

1. `/forget` if the last `/save` should be dropped before scoring.
2. Re-attach only: `uv run python -m hackathon.agents.fork_shiny.hold --kind fork`
   (not `trials` — that inserts into the caddy).
3. `hk scenario place_only` / `hk restart` if the pot/fork state is messy.
4. New teach session (`hk solve -i teach`) for a clean `data/agents/teach/<stamp>/`.
5. `/object fork` + `/slot pot` again, then `/mark` before the next teleop.

## Variations to cover

Tick when you have enough **good** (`label=good`) demos. Target = good demos to collect.

| # | Variation | How to note on `/save place` | Target good | Done |
|---|-----------|------------------------------|------------:|:----:|
| 1 | Grasp: pinched tip | `leading=tines` or `pinched_tip` | 5 | ☐ |
| 2 | Grasp: tilted | `tilt=<deg>` (your measured/approx tilt) | 5 | ☐ |
| 3 | Grasp: handle leading | `leading=handle` | 5 | ☐ |
| 4 | Pot position: nominal | `pot=nominal` (caddy at scenario pose) | 5 | ☐ |
| 5 | Pot position: shifted | `pot=shifted` after you move the pot | 5 | ☐ |

A single demo can cover more than one row if the held note includes both grasp and pot tags (e.g. `leading=tines,tilt=20,pot=nominal`).

## Coverage report

```bash
uv run python tooling/list_kb_demos.py
# or: python tooling/list_kb_demos.py
```
