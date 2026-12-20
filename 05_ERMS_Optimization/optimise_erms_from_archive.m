function result = optimise_erms_from_archive(cfg, archive)
%OPTIMISE_ERMS_FROM_ARCHIVE Reproduce the final district and ERMS analysis.

rng(cfg.randomSeed, 'twister');
D = archive.districts;
lat = double(D.lat);
lon = double(D.lon);
population = double(D.population);
n = height(D);

frequency = sum(archive.hits, 1)' ./ cfg.plannedEventSlots;
maximumDose = max(archive.dose, [], 1)';
eligible = frequency > 0;

fn = scale_positive(frequency, eligible);
dn = scale_positive(maximumDose, eligible);
pn = scale_positive(population, eligible);
w = cfg.riskWeights;
risk = zeros(n,1);
risk(eligible) = w(1).*fn(eligible) + w(2).*dn(eligible) + w(3).*pn(eligible);

riskTable = table(double(D.district_index), string(D.district), string(D.state), ...
    lat, lon, frequency, maximumDose, population, fn, dn, pn, risk, eligible, ...
    'VariableNames', {'district_index','district','state','lat','lon', ...
    'frequency','maximum_dose_msv','population','frequency_normalised', ...
    'dose_normalised','population_normalised','risk_index','eligible'});
writetable(riskTable, fullfile(cfg.outputDir, ...
    'MATLAB_Table_4_7_District_risk.csv'));

candidateDistance = haversine_matrix([lat lon], [lat lon]);
candidateCover = candidateDistance <= cfg.coverageRadiusKm;
[existingNames, existingPoints] = read_existing_erms(cfg.ermsWorkbook);
existingCandidateDistance = haversine_matrix(existingPoints, [lat lon]);
existingDistance = haversine_matrix(existingPoints, existingPoints);

model = struct('risk',risk,'hits',archive.hits,'eligible',eligible, ...
    'candidateCover',candidateCover,'candidateDistance',candidateDistance, ...
    'existingCandidateDistance',existingCandidateDistance, ...
    'existingDistance',existingDistance,'existingNames',existingNames, ...
    'radius',cfg.coverageRadiusKm,'minimumSpacing',cfg.minimumSpacingKm, ...
    'weights',cfg.objectiveWeights);

baseline = evaluate_layout(model, []);
[greedySelection, greedyMetric, greedyTrace] = greedy_select(model, ...
    cfg.numberOfNewStations);
[annealedSelection, annealedMetric] = annealing_check(model, greedySelection, 5000);

consensusSelection = select_consensus(cfg, D, candidateDistance);
consensusMetric = evaluate_layout(model, consensusSelection);

layout = D(consensusSelection,:);
layout.order = (1:height(layout))';
layout = movevars(layout, 'order', 'Before', 1);
writetable(layout, fullfile(cfg.outputDir, ...
    'MATLAB_Table_4_7_Final_consensus_ERMS.csv'));

traceTable = struct2table(greedyTrace);
writetable(traceTable, fullfile(cfg.outputDir, ...
    'MATLAB_Table_4_7_Objective_gain.csv'));

summary = table( ...
    ["Existing ERMS only";"Objective greedy";"Simulated annealing check";"Consensus robust layout"], ...
    [baseline.J;greedyMetric.J;annealedMetric.J;consensusMetric.J], ...
    [baseline.J1;greedyMetric.J1;annealedMetric.J1;consensusMetric.J1], ...
    [baseline.J2;greedyMetric.J2;annealedMetric.J2;consensusMetric.J2], ...
    [baseline.J3;greedyMetric.J3;annealedMetric.J3;consensusMetric.J3], ...
    ["";join(string(D.district(greedySelection)),"; "); ...
     join(string(D.district(annealedSelection)),"; "); ...
     join(string(D.district(consensusSelection)),"; ")], ...
    'VariableNames', {'method','J','J1','J2','J3','selected'});
writetable(summary, fullfile(cfg.outputDir, ...
    'MATLAB_Table_4_7_Optimisation_summary.csv'));

result.districtRisk = riskTable;
result.baseline = baseline;
result.greedySelection = greedySelection;
result.greedyMetric = greedyMetric;
result.annealedSelection = annealedSelection;
result.annealedMetric = annealedMetric;
result.consensusSelection = consensusSelection;
result.consensusMetric = consensusMetric;
result.summary = summary;
end

function y = scale_positive(x, eligible)
y = zeros(size(x));
part = x(eligible & isfinite(x));
if isempty(part), return; end
lo = min(part); hi = max(part);
if hi > lo
    y(eligible) = (x(eligible) - lo) ./ (hi - lo);
elseif hi > 0
    y(eligible) = 1;
end
end

function [names, points] = read_existing_erms(path)
T = readtable(path, 'VariableNamingRule', 'preserve');
names = string(T{:,3});
points = [double(T{:,4}) double(T{:,5})];
valid = all(isfinite(points),2) & strlength(names) > 0;
names = names(valid); points = points(valid,:);
end

function selected = select_consensus(cfg, districts, distance)
scores = readtable(cfg.consensusScores, 'VariableNamingRule', 'preserve');
scores = sortrows(scores, ...
    {'combined_consensus_score','selection_probability','median_rank'}, ...
    {'descend','descend','ascend'});
selected = [];
for row = 1:height(scores)
    zeroBased = double(scores.district_index(row));
    idx = find(double(districts.district_index) == zeroBased, 1);
    if isempty(idx), continue; end
    if ~isempty(selected) && min(distance(idx,selected)) < cfg.minimumSpacingKm
        continue
    end
    selected(end+1) = idx; %#ok<AGROW>
    if numel(selected) == cfg.numberOfNewStations, break; end
end
selected = selected(:);
end

function [selected, metric, trace] = greedy_select(model, numberToAdd)
selected = [];
start = evaluate_layout(model, selected);
trace = struct('n_new',0,'J',start.J,'J1',start.J1,'J2',start.J2,'J3',start.J3);
for step = 1:numberToAdd
    best = 0; bestScore = -Inf; bestMetric = [];
    for candidate = find(model.eligible)'
        if ismember(candidate, selected), continue; end
        if ~isempty(selected) && ...
                min(model.candidateDistance(candidate,selected)) < model.minimumSpacing
            continue
        end
        trialMetric = evaluate_layout(model, [selected candidate]);
        if trialMetric.J > bestScore + 1e-14
            best = candidate; bestScore = trialMetric.J; bestMetric = trialMetric;
        end
    end
    if best == 0, break; end
    selected(end+1) = best; %#ok<AGROW>
    trace(end+1) = struct('n_new',step,'J',bestMetric.J,'J1',bestMetric.J1, ...
        'J2',bestMetric.J2,'J3',bestMetric.J3); %#ok<AGROW>
end
metric = evaluate_layout(model, selected);
selected = selected(:);
end

function [best, bestMetric] = annealing_check(model, initial, iterations)
current = initial(:)';
currentMetric = evaluate_layout(model, current);
best = current; bestMetric = currentMetric;
candidates = find(model.eligible);
for it = 1:iterations
    temperature = 0.05 * (1e-3/0.05)^((it-1)/max(iterations-1,1));
    proposal = current;
    position = randi(numel(proposal));
    replacement = candidates(randi(numel(candidates)));
    other = proposal; other(position) = [];
    if ismember(replacement, other), continue; end
    if ~isempty(other) && min(model.candidateDistance(replacement,other)) < model.minimumSpacing
        continue
    end
    proposal(position) = replacement;
    trial = evaluate_layout(model, proposal);
    delta = trial.J - currentMetric.J;
    if delta >= 0 || rand < exp(delta/max(temperature,1e-12))
        current = proposal; currentMetric = trial;
        if trial.J > bestMetric.J
            best = proposal; bestMetric = trial;
        end
    end
end
best = best(:);
end

function metric = evaluate_layout(model, selected)
covered = any(model.existingCandidateDistance <= model.radius, 1)';
if ~isempty(selected)
    covered = covered | any(model.candidateCover(selected,:),1)';
end

if sum(model.risk) > 0
    J1 = sum(model.risk(covered)) / sum(model.risk);
else
    J1 = 0;
end

reaching = any(model.hits,2);
if any(covered)
    detected = any(model.hits(:,covered),2);
else
    detected = false(size(reaching));
end
if any(reaching)
    J2 = mean(detected(reaching));
else
    J2 = NaN;
end

J3 = redundancy_penalty(model, selected);
a = model.weights(1); b = model.weights(2); g = model.weights(3);
metric = struct('J',a*J1 + b*J2 - g*J3, 'J1',J1, 'J2',J2, 'J3',J3, ...
    'covered',covered,'detected',detected,'reaching',reaching);
end

function J3 = redundancy_penalty(model, selected)
pointsDistance = model.existingDistance;
penalties = zeros(0,1);
nExisting = numel(model.existingNames);
for a = 1:nExisting
    for b = a+1:nExisting
        if excluded_pair(model.existingNames(a), model.existingNames(b)), continue; end
        penalties(end+1,1) = max(0,(model.minimumSpacing-pointsDistance(a,b)) ...
            /model.minimumSpacing); %#ok<AGROW>
    end
end
for candidate = selected(:)'
    p = max(0,(model.minimumSpacing - ...
        model.existingCandidateDistance(:,candidate))./model.minimumSpacing);
    penalties = [penalties; p(:)]; %#ok<AGROW>
end
for a = 1:numel(selected)
    for b = a+1:numel(selected)
        penalties(end+1,1) = max(0,(model.minimumSpacing - ...
            model.candidateDistance(selected(a),selected(b)))/model.minimumSpacing); %#ok<AGROW>
    end
end
if isempty(penalties)
    J3 = 0;
else
    penalties = min(max(penalties,0),1);
    J3 = 1 - prod(1-penalties);
end
end

function yes = excluded_pair(a,b)
a = lower(strjoin(split(strtrim(string(a)))));
b = lower(strjoin(split(strtrim(string(b)))));
yes = (a == "pengkalan chepa" && b == "pulau perhentian") || ...
      (b == "pengkalan chepa" && a == "pulau perhentian");
end

function d = haversine_matrix(A,B)
R = 6371.0088;
lat1 = deg2rad(A(:,1)); lon1 = deg2rad(A(:,2));
lat2 = deg2rad(B(:,1))'; lon2 = deg2rad(B(:,2))';
dlat = lat2-lat1; dlon = lon2-lon1;
h = sin(dlat/2).^2 + cos(lat1).*cos(lat2).*sin(dlon/2).^2;
d = 2*R*asin(min(1,sqrt(h)));
end

