# LIG Optimizer

[Try the optimizer](https://lig-aryanrajak.vercel.app/#planner) · [Read the lab notes](https://lig-aryanrajak.vercel.app/)

I built this to choose laser power and scan speed while developing a laser-induced graphene sensor. Sheet resistance is the measurement the optimizer uses. Sensitivity, stability and repeatability still require lab tests.

The original Streamlit project used a Supabase deployment for a shared experiment library. That service is offline. The included Streamlit version saves local material files. The web planner handles a single submitted batch. The paired simulations test whether prior readings help on another material.

Choose a batch of laser power and scan speed settings to test on a substrate. The notebook proposes settings and records resistance readings. The two included sessions and the benchmark are **simulated**. Physical trial savings and lab performance have yet to be established.

## Try the model

[Open the batch planner](https://lig-aryanrajak.vercel.app/#planner), load 15 simulated rows and fit the model. Or paste 2–60 non-confidential triples of power, scan speed and resistance. The [Python endpoint](api/plan.py) fits a Gaussian process to the submitted readings and uses expected improvement to propose three simulated points. The browser can download the result. Inputs are processed in memory.

The model operates inside the example search space. It does not know equipment specifications or material hazards. Outputs are simulation candidates only.

## Does transfer help?

Run `python matched.py` to regenerate [the paired experiments](data/paired_simulation.json). The Streamlit home screen lets you change the trial budget and target. The simulations compare two methods on 61% carbon, using identical 15-point initial designs and matched noise for 12 seeds. Transfer uses 60 prior simulations on 69% carbon. Those prior trials are outside the target substrate budget.

| Target trials | Cold median best Ω/sq | Transfer median best Ω/sq | Runs at or below 21.5 Ω/sq, cold / transfer |
|---|---:|---:|---:|
| 15 | 22.650 | 22.650 | 5 / 5 |
| 30 | 18.510 | 18.550 | 12 / 12 |
| 45 | 18.410 | 18.395 | 12 / 12 |
| 60 | 18.285 | 18.350 | 12 / 12 |

**Decision.** Keep cold start as the comparison for a lab pilot. Neither method has a clear advantage at the observed batch boundaries. The surface is synthetic, and the median best observed reading is sensitive to measurement noise. Replicate the best points before drawing physical conclusions.

## How it works

- Latin hypercube sampling covers power and log speed. A Matérn Gaussian process fits log resistance.
- Kriging Believer constructs batches of 15 with expected improvement. The tool applies user-defined exclusion rules to candidate settings.
- Prior measurements receive noise based on carbon similarity. This is a modelling assumption.
- The original [benchmark](benchmark_bo_vs_grid.py) compares different substrates and thresholds. Its individual demonstration minima of 18.56 and 18.64 Ω/sq cannot establish a transfer benefit. Re-running it creates additional simulated sessions.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To re-run the original illustrative benchmark and regenerate the pre-loaded material files:
```bash
python benchmark_bo_vs_grid.py
```

[Using the optimizer and resuming a session](GUIDE.md)


## Release checks

Run `python -m unittest test_plan` to validate input handling and a simulated fit. Include `vercel.json` at the deployment root. The optimizer can reach its model bounds on sparse data. Suggested points are simulated candidates for evaluation, never machine instructions.
