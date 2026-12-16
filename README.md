# SSL_Predictive_CPC

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 |
| Verdict | **pass** - converged, probe above random-init |
| Metric | probe top1 = **0.5738** (reference: chance / trivial baseline = 0.5037) |
| Training loss, first 10 % → last 10 % | 6.50203 → 3.81502 |
| Compute | 0.018 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

steps 6000; chance = probe on the random-init network

## Method and Workshop deviations

See the docstring at the top of `code/reprs.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/reprs.py --model cpc
python - <<'EOF'
import json; print(json.load(open("runs/repr_cpc/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
