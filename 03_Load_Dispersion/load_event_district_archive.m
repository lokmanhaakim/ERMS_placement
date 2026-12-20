function archive = load_event_district_archive(cfg)
%LOAD_EVENT_DISTRICT_ARCHIVE Read the accepted event-to-district archive.
%
% The gzip JSON is the compact record produced after quality control of the
% six ERA5 dispersion archives. District identifiers are zero-based in the
% archive and are converted to MATLAB's one-based indices here.

if ~isfile(cfg.eventArchive)
    error('Event archive not found: %s', cfg.eventArchive);
end

districts = readtable(cfg.districtTable, 'VariableNamingRule', 'preserve');
districts = sortrows(districts, 'district_index');
nDistricts = height(districts);

temporaryDir = tempname;
mkdir(temporaryDir);
cleaner = onCleanup(@() remove_temp(temporaryDir));
files = gunzip(cfg.eventArchive, temporaryDir);
records = jsondecode(fileread(files{1}));
nEvents = numel(records);

hits = false(nEvents, nDistricts);
dose = zeros(nEvents, nDistricts);
npp = strings(nEvents,1);
startUTC = NaT(nEvents,1,'TimeZone','UTC');

for e = 1:nEvents
    npp(e) = string(records(e).npp);
    startUTC(e) = datetime(records(e).start_utc, ...
        'InputFormat','yyyy-MM-dd HH:mm','TimeZone','UTC');

    metric = records(e).threshold_metrics;
    if isfield(metric, char(cfg.thresholdName))
        ids = metric.(char(cfg.thresholdName)).districts;
        ids = double(ids(:)) + 1;
        ids = ids(ids >= 1 & ids <= nDistricts);
        hits(e, ids) = true;
    end

    values = records(e).district_dose_msv;
    if isstruct(values)
        names = fieldnames(values);
        for k = 1:numel(names)
            id = field_to_index(names{k});
            if ~isnan(id) && id >= 0 && id < nDistricts
                dose(e, id + 1) = max(0, double(values.(names{k})));
            end
        end
    end
end

archive.records = records;
archive.districts = districts;
archive.hits = hits;
archive.dose = dose;
archive.npp = npp;
archive.startUTC = startUTC;
archive.nEvents = nEvents;
archive.nDistricts = nDistricts;
clear cleaner
end

function id = field_to_index(name)
% jsondecode changes a numeric JSON key such as "13" to a valid field name.
token = regexp(name, '\d+', 'match', 'once');
if isempty(token)
    id = NaN;
else
    id = str2double(token);
end
end

function remove_temp(folder)
if exist(folder, 'dir')
    rmdir(folder, 's');
end
end

