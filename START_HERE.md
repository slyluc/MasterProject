# Open the project on another PC

Extract the entire ZIP into a short path such as `C:\Research`. Keep the folders together. Open the extracted `MasterProject` folder. Allow about 9 GB for the extracted project, plus space for Python and its packages.

## Read the results immediately

Open [Meeting_review.html](analysis/Meeting_review.html) in a browser. All figures are embedded. The [detailed report](data/meeting_20261220_222251/meeting/index.html) in the ZIP links to the tables.

1. [Meta-analysis](analysis/meta_analysis.ipynb) connects the historical experiments, December grid and replay.
2. [Mathematical manual](analysis/sim_manual_analysis.ipynb) fits the model and checks the six sweep terms in section 7.
3. [Research questions](RESEARCH_QUESTIONS.md) lists the evidence and remaining limits.

## Run the notebooks on Windows

Use Python 3.12. Open PowerShell in the extracted project folder. The first installation needs an internet connection.

```powershell
py -3.12 -m venv MSvenv
.\MSvenv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
.\MSvenv\Scripts\python.exe -m jupyterlab
```

Open either notebook in `analysis` and choose **Run All Cells**. In VS Code select `MSvenv\Scripts\python.exe` as the kernel. The analysis used Python 3.12.10, NumPy 2.5.2, Numba 0.67.0 and Matplotlib 3.11.1. The original virtual environment is machine-specific, so create a new one on this PC.

Both notebooks locate the bundled data automatically. If this PC has old `MEETING_DIR`, `MEASURE_DIR` or `REPLAY_DIR` settings, clear those overrides before starting the kernel. No server login is needed.

## Rebuild the tables from the downloaded files

The tables are already included. To rerun the audits, replay aggregation and report generation from the project root, use

```powershell
.\MSvenv\Scripts\python.exe tools\meeting_results.py --offline .\data\meeting_20261220_222251
```

This can take several minutes. It should report 441 usable histories, 11,660 replay tasks, 6,316,474 completed episodes and 965 capped trials. The 800 archived windows and 40 original parents remain distinct from the additional quasistatic draws.

## Where the files are

| Folder | Contents |
|---|---|
| `checkpoints/` | Earlier simulations, November campaign, detailed switch capture and original replay starting states |
| `data/dec17/` | Earlier measurement export for testing the frozen December 17 fit |
| `data/meeting_20261220_222251/` | Five December plans, records, boundary counts, saved networks and the meeting report |
| `data/meeting_20261220_222251/campaign/` | Plan, 1,600 original results, 10,060 additional results and combined tables |
| `data/low_gamma_pairs/` | 1,200 low-γ runs with paired arrivals, their summary and the updated grid figure |
| `analysis/` | Executed notebooks, analysis modules and both coefficient tables |
| `tools/` | Import, simulation and replay scripts, including the timed extension |

The December 20 export retains the latest lattices, recent whole-million reference lattices and the interaction matrices from other saved checkpoints. It contains the data used in the analysis. Keep the server originals for restarting from intermediate lattices. The original `replay_server.zip` contains the staged inputs. See [REPLAY.md](REPLAY.md) for running additional tasks with the current extension script.

The ZIP contains a source snapshot and the research data. The Git repository holds the code, executed notebooks, documentation and compact model tables. To use Git on the new PC, clone the repository and copy `data`, `checkpoints`, `animations` and `replay_server.zip` into that checkout before creating the environment.
