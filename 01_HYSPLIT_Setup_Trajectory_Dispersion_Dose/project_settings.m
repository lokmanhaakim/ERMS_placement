function cfg = project_settings()
%PROJECT_SETTINGS Paths and fixed settings used by the appendix workflow.

here = fileparts(mfilename('fullpath'));
packageRoot = fileparts(here);
finalRoot = fileparts(packageRoot);
projectRoot = fileparts(finalRoot);

cfg.projectRoot = projectRoot;
cfg.packageRoot = packageRoot;
cfg.outputDir = fullfile(packageRoot, '03_Verification');

cfg.hysplitRoot = fullfile(projectRoot, 'hysplit4');
cfg.hysplitWorking = fullfile(cfg.hysplitRoot, 'working');
cfg.hysplitExec = fullfile(cfg.hysplitRoot, 'exec');

cfg.met.ERA5 = "C:\Users\Admin\Desktop\MetData\ERA5";
cfg.met.GDAS = "D:\Desktop_D\MetData\gdas1";
cfg.met.NCEP = "D:\Desktop_D\MetData\NCEP";

cfg.sourceWorkbook = fullfile(cfg.hysplitWorking, 'TeradaSourceTerm.xlsx');
cfg.ermsWorkbook = fullfile(cfg.hysplitWorking, 'ERMS_STATION.xlsx');
cfg.eventArchive = fullfile(projectRoot, 'Chapter_4_7_ERA5_Risk_Results', ...
    'event_district_robustness_index.json.gz');

revised = fullfile(finalRoot, '01_Data_Final', '07_Chapter_4_7_ERMS', ...
    'Revised_J2');
cfg.districtTable = fullfile(revised, ...
    'Table_4_7_1_District_risk_revised_J2_analysis.csv');
cfg.consensusScores = fullfile(revised, ...
    'Table_4_7_3f2_Combined_consensus_scores.csv');
cfg.pythonFinalLayout = fullfile(revised, ...
    'Table_4_7_3i_Final_consensus_ERMS_revised_J2.csv');
cfg.pythonMethodComparison = fullfile(revised, ...
    'Table_4_7_3h_Baseline_method_comparison_revised_J2.csv');

cfg.coverageRadiusKm = 100;
cfg.minimumSpacingKm = 100;
cfg.numberOfNewStations = 8;
% Six NPPs x 1,096 scheduled daily releases (2022--2024).
cfg.plannedEventSlots = 6576;
cfg.thresholdName = "T";

% District risk: frequency, maximum dose and population.
cfg.riskWeights = [0.4 0.1 0.4];
% Network objective: J1 coverage, J2 event detection and J3 redundancy.
cfg.objectiveWeights = [0.5 0.4 0.1];
cfg.randomSeed = 20260920;

cfg.sources = table( ...
    [19.4608;21.6708;25.4458;22.6048;8.1691;12.5570], ...
    [108.9000;108.5583;119.4472;114.5517;77.7126;80.1750], ...
    ["Changjiang";"Fangchenggang";"Fuqing";"Ling Ao";"Kudankulam";"Madras"], ...
    'VariableNames', {'Latitude','Longitude','Name'});

% A small traceable case is used only when runSimulation=true.
cfg.exampleSource = "Fuqing";
cfg.exampleStart = datetime(2022,12,20,0,0,0,'TimeZone','UTC');
cfg.exampleDataset = "ERA5";
cfg.runHours = 120;
cfg.releaseHeightM = 20;
cfg.outputIntervalHours = 3;
cfg.gridResolutionDeg = 0.05;
cfg.gridSpanDeg = 90;
cfg.numpar = 2500;
cfg.maxpar = 500000;
end

