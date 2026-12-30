# analysis

Offline analysis of recorded flights, and the only place where the model is refined: the experiments of `calibrate` check it and never change it. Raw logs are read only by this code; the reports it prints are short enough for an LLM.

Only **accepted** flights may go into a fit: nothing but the model's sticks moved the drone (`ROADMAP.md`, «Отметки полётов»). The tools do not know the marks yet (S4b), so list the accepted sessions by hand. On their own they skip only failed, aborted and unfinished flights, and a `completed` flight can still be unfit.

## Setup

```powershell
.\scripts\setup.ps1
```

Creates `.venv` and installs `requirements.txt`.

## model_check: fit and check the model

One vertical model for many flights:

\[
h' = v,\qquad v' = k_u\,(u(t - \tau) - u_{eq}) - k_v\,v
\]

```powershell
.\.venv\Scripts\python.exe model_check.py ..\sessions\<id> ..\sessions\<id>
```

- **Data:** whole flights, the parts above 3 px (out of the ground cushion).
- **Fit:** every 0.5 s the state comes from the last second of measured height, and the fit minimizes the height error over the next 3 s on the logged throttle.
- **Check:** each flight is forecast by the model fitted on all the others, 0.5-3 s ahead, against two baselines: the speed goes on (keep-v), the height stays (keep-h). The regimes (climb, descent, hold) only show where the one model misses.
- `--drift` lets \(u_{eq}\) creep over the flight; `--fit windows` is the classic output-error fit over 3 s windows; `--history` sets the history length.

It prints a report and writes nothing. A better model goes into `plant/models/active.json` by hand, and the next experiment checks it. Nine flights take about a minute.

## horizontal_check: fit and check one horizontal axis

From the roll stick to the way sideways, or from the pitch stick to the way ahead:

\[
T\dot\varphi = k_\varphi(|s(t-\tau)| - s_0)\,\mathrm{sign}(s) - \varphi,\qquad \dot v = k_a(\varphi + \varphi_0) - k_x v,\qquad \dot x = v
\]

```powershell
.\.venv\Scripts\python.exe horizontal_check.py sideways ..\sessions\<id> ..\sessions\<id>
```

- **Data:** the motion channels of the journal from the anchor of the scene to the landing. Flights before 1685809649688 recorded them with a wrong camera or without the forward channel: leave them out.
- **Fit:** the tilt from the sticks, then the drag over windows of 10 s, one for all the flights. The push per degree and the trim are each flight's own: the px differ between flights, and the plant learns the push in the air.
- **Check:** each flight is forecast 2, 4 and 8 s ahead with the coefficients fitted on the others, next to those of `active.json`.

Six flights take about 40 s.

## film_check: where the drone really was

The flight's estimate cannot check itself: in 1683811178302 it showed the drone standing still while it drifted 6 px ahead. `film_check` looks for patches of the picture at the start position directly in later pictures of a film, solves the camera pose from them and prints it next to the flight's own.

Film the flight in another terminal, from before the takeoff to the landing:

```powershell
.\vision\out\release\vision-film.exe film.bin 170
```

Then, in `analysis`:

```powershell
.\.venv\Scripts\python.exe film_check.py ..\sessions\<id> ..\film.bin
```

It shares the camera's focal length and angle and the px of height with the plant, not its points.

## observer_check: check the speed observer

Runs the plant's `VerticalObserver` over recorded flights for several error poles and compares its speed with the slope of the measured height, next to the estimator's own speed. The model is `active.json` unless `--model` says otherwise.

```powershell
.\.venv\Scripts\python.exe observer_check.py ..\sessions\<id> ..\sessions\<id>
```

## describe: the digest of a flight

Legend, the model at the start, phases with their intent, a table of 0.2 s windows (at most 60 rows), events and the outcome; about 1 thousand tokens. It does not show the drone's tilt or the simulator's mode.

```powershell
.\.venv\Scripts\python.exe describe.py ..\sessions\<id>
```

`--window 7.0 8.0` prints every estimator report between two flight times, `--flight N` picks one flight of a session.

## analyze

The older fit over 5 s windows, one flight at a time; superseded by `model_check` and removed in S11.

## Layout

- `flightlog/`: journal reader, session to records, airborne segments;
- `vertical/`: the model, fits, forecasts, the observer;
- `horizontal/`: one horizontal axis: its track in a flight, the model, the fit;
- `film/`: the film of a flight, the search for patches, the camera pose from them;
- `digest/`: the parts of `describe`;
- `report/`: text summary, plots, CSV.
