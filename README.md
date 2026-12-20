# Malaysian ERMS and HYSPLIT analysis

Source scripts for the atmospheric transport, dispersion and monitoring-network analyses. Folders group the existing scripts by task. This is a source collection, not a self-contained installation or a rerun of the thesis.

| Folder | Starting point | Purpose |
| --- | --- | --- |
| `07_GRIB_to_ARL` | `downloadERA5ARL.m` | Retrieve ERA5 pressure-level, surface and invariant fields and invoke the external HYSPLIT GRIB-to-ARL converter. Inspect the pressure levels, paths and options for the intended case. |
| `01_HYSPLIT_Setup_Trajectory_Dispersion_Dose` | `TrajectoryRunMet.m`, `run_hysplit_case.m`, `project_settings.m` | Configure trajectory and dispersion runs and process dose outputs. The dashboard and its transport, plotting and spatial-analysis modules are also here. |
| `02_Clustering` | `analyzeTrajectoryClusteringChapter443.py`, `trajectoryCluster.py` | Group trajectory paths and analyse annual cluster occurrence and persistence. |
| `03_Load_Dispersion` | `runChapter47ERA5Risk.py`, `load_event_district_archive.m` | Import archived dispersion outputs or read the processed event–district archive. The Python entry point also calls the dashboard’s initial ERMS optimisation; it does not launch new atmospheric simulations. |
| `04_Trajectory_Analysis` | `analyseTrajectoryRelevancyMalaysia.py`, `runChapter44Robustness.py` | Evaluate proximity to Malaysia and trajectory robustness across meteorological inputs. |
| `05_ERMS_Optimization` | `analyseChapter47RevisedJ2.py` | Revised conditional event-detection objective, greedy expansion, simulated annealing, de novo benchmark, bootstrap and configuration sensitivity. This is distinct from the initial dashboard layout. |
| `06_Documentation` | Markdown section and interpretation files | Existing trajectory clustering and robustness documentation. |

## Before running

- The original Python modules shared one project directory. For an original-layout run, place the Python files from folders 01–05 together in a separate working copy with `dashboard_app.html` alongside `weatherDashboardApp.py`. Keep the original data and results directory layout expected by the scripts. Adding folders to the Python import path alone does not resolve data paths derived from `__file__`.
- For MATLAB, add folders 01, 03, 05 and 07 to the MATLAB path. Inspect `project_settings.m`: its original project-root calculation assumes the thesis appendix directory structure. Supply paths for your working copy before executing a case.
- Install the required external software and packages separately. Windows HYSPLIT executables, meteorological files, boundary datasets, source terms, dose coefficients and event archives are not bundled. Configure CDS credentials outside the repository. Optional dashboard features outside the listed analyses are not packaged.
- Use a separate output directory to avoid overwriting archived results. The scripts retain the original implementation, including QC and dose-conversion assumptions; inclusion here does not independently validate those assumptions.
