# GridAgent-Wind

**Hourly wind farm power forecast for the next 24–48 hours, with an LLM agent that runs the forecast and explains it.**

[Русская версия](README.ru.md) · Team project for the HackAlem AI hackathon, energy track (Samruk-Kazyna case), September 2026

A wind farm submits its hourly output schedule a day ahead and pays for the imbalance when actual output differs. GridAgent-Wind helps a dispatcher prepare that schedule for two turbines in the Almaty region:

- **Forecast:** archived ECMWF weather goes through a local LightGBM model and becomes hourly output as a share of rated power
- **Checks:** physical limits and rules flag suspicious hours before anyone relies on them
- **Agent:** a chat runs the forecast on request and explains the result. The language model never calculates a number itself

## Results

January 2026, two turbines, hourly. The model did not see this month in training. Errors are in shares of rated power, lower is better.

| Forecast | MAE | RMSE |
|---|---|---|
| **LightGBM on ECMWF weather** | **0.247** | **0.300** |
| Historical median | 0.270 | 0.345 |
| Historical mean | 0.302 | 0.341 |
| Same hour two days earlier | 0.352 | 0.464 |

The model's MAE is 9% lower than the best simple baseline and 30% lower than repeating the output from two days earlier. The LightGBM figures are from the hackathon version, before [the clock fix](#a-bug-worth-describing). Retraining on the current code will give different numbers.

## How it works

```mermaid
flowchart TD
    A[Turbine data<br>10 min] --> C[Python pipeline<br>features, LightGBM, limits, checks]
    B[Open-Meteo<br>ECMWF IFS forecast] --> C
    C -->|numbers, steps, warnings| D[LLM agent<br>gpt-4o-mini, 3 tools, up to 4 rounds]
    C --> E[FastAPI and web console<br>chart, metrics, step log]
    D --> E
```

A forecast issued on day D at 12:00 UTC covers the hours from D+1 00:00 UTC. One cycle has five steps:

1. **Context.** Load the model and its metrics.
2. **Weather.** Take only ECMWF runs published before the issue time, with a 7-hour publication delay. If the network is down, use the local cache. If any hour is missing, stop with an error.
3. **Features.** Build 16 features: wind at three heights, direction, shear, u/v components, wind speed cubed, temperature, time of day, day of year and turbine.
4. **Model.** Predict, limit power to 0–1 and set it to zero when wind exceeds 25 m/s.
5. **Validation.** Flag high power at low wind, flat forecasts, icing temperatures and a large change from the previous day's forecast.

The agent can run this cycle, check whether the weather forecast has changed, or answer a question about the weather. The forecast also works without the LLM.

## Design decisions

- **No data from the future.** The forecast and the backtest use archived forecasts, not ERA5 reanalysis, which is built from later observations.
- **Trained on forecasts, not on the anemometer.** The model learns the link between forecast weather and actual power, so it can also learn the weather model's local bias.
- **One small model.** A single LightGBM model covers both turbines. It has a fixed seed and is simple to retrain.
- **Errors stop the cycle.** Missing weather or a missing model gives an error, never an invented value.

## A bug worth describing

Turbine timestamps have no time zone, and the hackathon version read them as UTC. The recorded temperature gave it away: it was lowest around 06:00 and highest around 15:00, which is local time. Weather and power were six hours out of step.

Comparing turbine and ECMWF temperature in July 2023 and July 2025 gave the best match at UTC+6 for both turbines, with correlation from 0.91 to 0.93. The clocks had not followed Kazakhstan's move to UTC+5 in 2024. The code now converts the timestamps with a fixed offset, two tests cover it, and `python -m training.check_clock` repeats the check on wind speed for every year.

## Run it

Python 3.11+, Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train.train_model   # trains the model, creates models/wind_power_lgb.pkl
python -m src.app                 # opens the console at http://127.0.0.1:7860
```

The trained model is not stored in the repository, so run training first. It downloads weather from Open-Meteo, and later runs can use `--offline`.

For the chat, copy `.env.example` to `.env`, set `OPENAI_API_KEY` and `MOCK_MODE=false`. Without a key the chat returns a placeholder, and the forecast button still works.

```powershell
python backtest_runner.py         # day-by-day forecasts for February 2026
python -m training.evaluate       # baselines on January 2026
python -m training.check_clock    # clock check, run after training
pytest                            # 43 tests, no network or API key needed
```

The console, agent replies and code messages are in Russian.

## Known limitations

- Training uses the Open-Meteo Historical Forecast API and live forecasts use the Previous Runs API. The two sources are close but not identical, so real error may differ from the holdout.
- There is no February 2026 score: the turbine data in the repository ends on 31 January.
- The wake effect between the turbines, about 340 m apart, is not modelled.
- Savings on imbalance payments have not been estimated.

## Project structure

| Path | What is inside |
|---|---|
| `src/agents/` | Forecast cycle, agent tools, LLM loop |
| `src/tools/` | Weather client, features, inference |
| `src/train/` | Data preparation and model training |
| `src/app.py`, `src/web/` | API and web console |
| `training/` | Baselines, clock check |
| `tests/` | Tests |

## Team

- **Tarlan Baimyrza**: project structure, connecting the tools and the model to the agent, part of the model training
- **Alisher**: agent orchestration and tools
