function Data = TrajectoryRunMet(Location,Lt,Ln,Time,Period,Map,currentfile,metData,savedfiles,Forward)

arguments
    Location (1,:) string
    Lt (1,:) double
    Ln (1,:) double
    Time (1,:) datetime
    Period (1,1) double
    Map table
    currentfile (1,1) string
    metData (1,1) string = "era5"
    savedfiles string = ""
    Forward string = ""
end

% ============================================================
% TrajectoryRun
% Run HYSPLIT trajectory simulation using selected meteorological data.
%
% metData options:
%   "era5"  -> C:\Users\Admin\Desktop\MetData\ERA5\
%   "gdas"  -> D:\Desktop_D\MetData\gdas1\
%   "ncep"  -> D:\Desktop_D\MetData\NCEP\
% ============================================================

metData = lower(strtrim(metData));

if ~ismember(metData, ["era5","gdas","ncep"])
    error('metData must be "era5", "gdas", or "ncep".');
end

if Period < 0
    Forward = "Backward";
end

disp("Analysis Start");
disp("Selected meteorological data: " + upper(metData));

% Clean field names
Location = erase(Location," ");
Location = string(matlab.lang.makeValidName(cellstr(Location)));

% Directory setup
workdir = fullfile("C:","HYSPLIT","working");
execdir = fullfile("C:","HYSPLIT","exec");

CompletedSimulation = 0;

% Optional save directory
if ~strcmp(savedfiles,"")
    savedir = fullfile("C:","Users","Admin","Desktop","nuclear-wind",savedfiles);

    if ~exist(savedir, 'dir')
        mkdir(savedir);
    end
end

Data = struct();

for l = 1:numel(Location)

    disp("Running location: " + Location(l));
    Data.(Location(l)) = struct();

    for st = 1:numel(Time)

        InnerTic = tic;

        % ------------------------------------------------------------
        % Source altitude
        % ------------------------------------------------------------
        Altitude = 20;

        % ------------------------------------------------------------
        % Define trajectory period and meteorological time interval
        % ------------------------------------------------------------
        start_time = Time(st);
        if strcmpi(Forward,"Backward")
            period_accident = -abs(Period);
            end_time = start_time + hours(period_accident);

            % Buffer 10 days before/after for safety
            Period_interval = end_time - days(10) : days(1) : start_time + days(10);
        else
            period_accident = abs(Period);
            end_time = start_time + hours(period_accident);

            % Buffer 10 days before/after for safety
            Period_interval = start_time - days(10) : days(1) : end_time + days(10);
        end

        % ------------------------------------------------------------
        % Get selected meteorological files
        % ------------------------------------------------------------
        [MetDir, MetFiles] = getTrajectoryMetFiles(metData, Period_interval);

        disp("Meteorological directory:");
        disp(MetDir);

        disp("Meteorological files used:");
        disp(MetFiles);

        % Optional check for missing files
        metFullPath = fullfile(MetDir, MetFiles);
        missingFiles = ~isfile(metFullPath);

        if any(missingFiles)
            warning("Missing %s meteorological files:\n%s", ...
                upper(metData), strjoin(MetFiles(missingFiles), newline));
        end

        % ------------------------------------------------------------
        % Move to HYSPLIT working directory
        % ------------------------------------------------------------
        cd(workdir);

        % Clear previous trajectory output to avoid reading old result
        if isfile(fullfile(workdir,"tdump"))
            delete(fullfile(workdir,"tdump"));
        end

        oldGIS = dir(fullfile(workdir,"GIS_traj_ps_*.txt"));
        for ii = 1:numel(oldGIS)
            delete(fullfile(oldGIS(ii).folder, oldGIS(ii).name));
        end

        % ------------------------------------------------------------
        % CONTROL file setup
        % ------------------------------------------------------------
        ctFile = fullfile(workdir,"CONTROL");
        output_dir = "./";
        output_name = "tdump";

        fid = fopen(ctFile, 'w');

        if fid == -1
            error("Failed to open CONTROL file.");
        end

        Yr = sprintf("%02d", mod(year(start_time),100));
        Mnth = sprintf("%02d", month(start_time));
        Dy = sprintf("%02d", day(start_time));
        Hr = sprintf("%02d", hour(start_time));

        num_loc = 1;
        vertical_motion = 0;
        top_model = "10000.0";

        % ------------------------------------------------------------
        % Write CONTROL file for HYSPLIT trajectory
        % ------------------------------------------------------------
        fprintf(fid, '%s %s %s %s\n', Yr, Mnth, Dy, Hr);
        fprintf(fid, '%d\n', num_loc);
        fprintf(fid, '%0.4f %0.4f %0.1f\n', Lt(l), Ln(l), Altitude);
        fprintf(fid, '%d\n', period_accident);
        fprintf(fid, '%d\n', vertical_motion);
        fprintf(fid, '%s\n', top_model);

        % Meteorological files
        fprintf(fid, '%d\n', numel(MetFiles));

        for m = 1:numel(MetFiles)
            fprintf(fid, '%s\n', MetDir);
            fprintf(fid, '%s\n', MetFiles(m));
        end

        % Output
        fprintf(fid, '%s\n', output_dir);
        fprintf(fid, '%s\n', output_name);

        fclose(fid);

        % ------------------------------------------------------------
        % Run HYSPLIT trajectory model
        % ------------------------------------------------------------
        command_hyts = sprintf('"%s"', fullfile(execdir,"hyts_std.exe"));
        status_hyts = system(command_hyts);

        if status_hyts ~= 0
            warning("HYSPLIT hyts_std.exe failed for %s at %s.", ...
                Location(l), string(start_time));
            continue;
        end

        % ------------------------------------------------------------
        % Convert trajectory output to GIS text
        % ------------------------------------------------------------
        command_trajplot = sprintf('"%s" -a1 -i"%s"', ...
            fullfile(execdir,"trajplot.exe"), ...
            fullfile(workdir,"tdump"));

        status_trajplot = system(command_trajplot);

        if status_trajplot ~= 0
            warning("trajplot.exe failed for %s at %s.", ...
                Location(l), string(start_time));
            continue;
        end

        trajFile = fullfile(workdir,"GIS_traj_ps_01.txt");

        if ~isfile(trajFile)
            warning("Trajectory GIS output not found for %s at %s.", ...
                Location(l), string(start_time));
            continue;
        end

        % ------------------------------------------------------------
        % Read trajectory output
        % ------------------------------------------------------------
        Traj = readtable(trajFile);

        Traj.Properties.VariableNames = ["Pressure","Longitude","Latitude","Height"];

        % Remove final empty/duplicated row if produced by trajplot
        if height(Traj) > 1
            Traj(end,:) = [];
        end

        % Remove invalid points if any
        idxInvalid = Traj.Latitude == 0 & Traj.Longitude == 0;
        Traj(idxInvalid,:) = [];

        % Add distance and bearing from source
        Traj.Distance = deg2km(distance('gc', Lt(l), Ln(l), Traj.Latitude, Traj.Longitude));
        Traj.Bearing = azimuth(Lt(l), Ln(l), Traj.Latitude, Traj.Longitude);

        % Add metadata
        Traj.StartUTC = repmat(start_time, height(Traj), 1);
        Traj.Location = repmat(Location(l), height(Traj), 1);
        Traj.MetData = repmat(metData, height(Traj), 1);

        % Assign Malaysian district / region if trajectory crosses polygon
        Traj.Region = zeros(height(Traj),1);

        for sh = 1:height(Map)
            polygonLon = Map.Lon{sh};
            polygonLat = Map.Lat{sh};

            inRegion = inpolygon(Traj.Longitude, Traj.Latitude, polygonLon, polygonLat);
            Traj.Region(inRegion) = sh;
        end

        % ------------------------------------------------------------
        % Store data
        % ------------------------------------------------------------
        fieldName = sprintf("T%02d%02d%02d%02d", ...
            year(start_time), month(start_time), day(start_time), hour(start_time));

        Data.(Location(l)).(fieldName).Trajectory = Traj;
        % Data.(Location(l)).(fieldName).Info = table( ...
        %     start_time, Lt(l), Ln(l), Altitude, period_accident, metData, ...
        %     'VariableNames', ["StartUTC","Lat","Lon","Altitude","PeriodHour","MetData"]);

        disp("Completed: " + Location(l) + " | " + string(start_time));
        disp("Time taken: " + toc(InnerTic) + " s");

    end

    % ------------------------------------------------------------
    % Save per location if requested
    % ------------------------------------------------------------
    if ~strcmp(savedfiles,"")

        fileName = sprintf("%s.mat", Location(l));
        SavefilePath = fullfile(savedir, fileName);

        save(SavefilePath, "-struct", "Data", Location(l), "-v7.3");

    end

    CompletedSimulation = CompletedSimulation + 1;

    disp("Percentage completed: " + ...
        (CompletedSimulation*100)./(numel(Location)) + "%");

end

cd(currentfile);

disp("Trajectory analysis complete.");

end


% ========================================================================
% Helper function: meteorological file selector
% ========================================================================
function [MetDir, MetFiles] = getTrajectoryMetFiles(metData, Period_interval)

metData = lower(strtrim(metData));

% Sort dates to avoid reverse-order issue in backward trajectory runs
Period_interval = sort(Period_interval(:));

switch metData

    case "gdas"

        MetDir = "D:\Desktop_D\MetData\gdas1\";
        MetFiles = strings(numel(Period_interval), 1);

        for s = 1:numel(Period_interval)

            yy = sprintf("%02d", mod(year(Period_interval(s)), 100));
            mon = lower(string(month(Period_interval(s), "shortname")));
            wk = string(ceil(day(Period_interval(s)) ./ 7));

            MetFiles(s) = "gdas1." + mon + yy + ".w" + wk;

        end

    case "ncep"

        MetDir = "D:\Desktop_D\MetData\NCEP\";
        MetFiles = strings(numel(Period_interval), 1);

        for s = 1:numel(Period_interval)

            yyyy = string(year(Period_interval(s)));
            mm = sprintf("%02d", month(Period_interval(s)));

            MetFiles(s) = "RP" + yyyy + mm + ".gbl";

        end

    case "era5"

        MetDir = "C:\Users\Admin\Desktop\MetData\ERA5\";
        MetFiles = strings(numel(Period_interval), 1);

        for s = 1:numel(Period_interval)

            yy = mod(year(Period_interval(s)), 100);
            mm = month(Period_interval(s));

            MetFiles(s) = sprintf("ERA%02d%02d", yy, mm);

        end

    otherwise

        error('Unknown metData option: %s', metData);

end

MetFiles = unique(MetFiles, 'stable');

end
