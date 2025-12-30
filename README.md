# VE Height-based Forward Plume Predictor (FV + Land + CFL)

This Streamlit app runs a **height-based** vertical-equilibrium (VE) plume model forward:
- Finite-volume (FV) update on plume height **h(x,y,t)**
- Mass-conserving source/sink (injection/withdrawal)
- Land trapping with invasion-memory (**hmax**) and residual gas
- Automatic time-step control (CFL-like stability for variable-coefficient diffusion)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Inputs
### Option A: NPZ (recommended)
NPZ must contain:
- `phi`: 2D array (nx, ny)
- `k`:   2D array (nx, ny) (PERMX recommended)
Optional:
- `mask`: 2D boolean/int mask, 1=active, 0=inactive

### Option B: Eclipse/GRDECL
Upload a `.GRDECL` or `.DATA` + any `.INC` it references.
The loader tries to extract **PORO** and **PERMX** (or PERMY/PERMZ if you choose in UI).

## Schedule
Two ways:
1) Upload CSV with columns:
- `t_days` (days; strictly increasing)
- `q_ton_day` (positive inject, negative withdraw) **or** `q_m3_day`

2) Use the built-in schedule builder (cycles, ton/day, durations).

The solver converts ton/day -> m3/day using a user-defined gas density.
