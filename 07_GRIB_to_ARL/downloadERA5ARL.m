function arlFiles = downloadERA5ARL(startTime,endTime,opts)
%DOWNLOADERA5ARL Download ERA5 GRIB files from CDS and convert them to ARL.
%
% This helper downloads ERA5 pressure-level fields (3D), single-level fields
% (2D), and invariant fields, then converts them with HYSPLIT grib2arl.exe.
%
% Requirements:
%   1. Python with cdsapi installed.
%   2. A valid CDS API key configured in %USERPROFILE%\.cdsapirc.
%   3. C:\HYSPLIT\exec\grib2arl.exe.
%
% Example:
%   arlFiles = downloadERA5ARL(datetime(2023,12,15,0,0,0), ...
%       datetime(2023,12,22,0,0,0), ...
%       Area=[10 95 -5 120], Center=[103.8 2.4]);

arguments
    startTime (1,1) datetime
    endTime (1,1) datetime
    opts.OutputDir (1,1) string = fullfile("C:","Users","Admin","Desktop","MetData","ERA5")
    opts.Grib2ArlExe (1,1) string = fullfile("C:","HYSPLIT","exec","grib2arl.exe")
    opts.PythonCommand (1,1) string = "python"
    opts.Area double = []
    opts.Center double = []
    opts.GridSpacingKm (1,1) double = 50
    opts.GridPoints (1,1) double = 100
    opts.OutputProjection (1,1) double = 4
    opts.ForceDownload (1,1) logical = false
    opts.ForceConvert (1,1) logical = false
    opts.PressureLevels (1,:) string = ["1000","975","950","925","900","875","850","825","800","775","750","700","650","600","550","500","450","400","350","300","250","225","200","175","150","125","100","70","50"]
    opts.PressureVariables (1,:) string = ["geopotential","relative_humidity","temperature","u_component_of_wind","v_component_of_wind","vertical_velocity"]
    opts.SurfaceVariables (1,:) string = ["10m_u_component_of_wind","10m_v_component_of_wind","2m_temperature","surface_pressure","mean_sea_level_pressure","total_precipitation","boundary_layer_height"]
    opts.InvariantVariables (1,:) string = ["geopotential","land_sea_mask"]
end

if endTime < startTime
    error("downloadERA5ARL:InvalidTimeRange","endTime must be later than or equal to startTime.");
end

if ~isfile(opts.Grib2ArlExe)
    error("downloadERA5ARL:MissingGrib2Arl","Cannot find grib2arl.exe at %s.",opts.Grib2ArlExe);
end

if ~isempty(opts.Area) && numel(opts.Area) ~= 4
    error("downloadERA5ARL:InvalidArea","Area must be [north west south east].");
end

if isempty(opts.Center)
    if isempty(opts.Area)
        opts.Center = [0 0];
    else
        opts.Center = [(opts.Area(2)+opts.Area(4))/2, (opts.Area(1)+opts.Area(3))/2];
    end
elseif numel(opts.Center) ~= 2
    error("downloadERA5ARL:InvalidCenter","Center must be [longitude latitude].");
end

if ~isfolder(opts.OutputDir)
    mkdir(opts.OutputDir);
end

allHours = dateshift(startTime,"start","hour"):hours(1):dateshift(endTime,"start","hour");
monthKeys = unique(year(allHours)*100 + month(allHours),"stable");
arlFiles = strings(numel(monthKeys),1);

for k = 1:numel(monthKeys)
    monthHours = allHours(year(allHours)*100 + month(allHours) == monthKeys(k));
    periodStart = monthHours(1);
    periodEnd = monthHours(end);
    tag = sprintf("ERA5_%04d%02d%02d%02d_%04d%02d%02d%02d", ...
        year(periodStart),month(periodStart),day(periodStart),hour(periodStart), ...
        year(periodEnd),month(periodEnd),day(periodEnd),hour(periodEnd));
    tag = tag + "_" + areaTag(opts.Area);

    pressureFile = fullfile(opts.OutputDir,tag + "_3d.grib");
    surfaceFile = fullfile(opts.OutputDir,tag + "_2d.grib");
    invariantFile = fullfile(opts.OutputDir,tag + "_invariant.grib");
    arlFile = fullfile(opts.OutputDir,tag + ".arl");
    scriptFile = fullfile(opts.OutputDir,tag + "_cds_request.py");

    requestPressure = makeCdsRequest("reanalysis-era5-pressure-levels",periodStart,periodEnd, ...
        opts.PressureVariables,opts.Area,opts.PressureLevels);
    requestSurface = makeCdsRequest("reanalysis-era5-single-levels",periodStart,periodEnd, ...
        opts.SurfaceVariables,opts.Area,[]);
    requestInvariant = makeCdsRequest("reanalysis-era5-single-levels",periodStart,periodStart, ...
        opts.InvariantVariables,opts.Area,[]);

    writeCdsScript(scriptFile,requestPressure,pressureFile,requestSurface,surfaceFile,requestInvariant,invariantFile,opts.ForceDownload);
    if opts.ForceDownload || ~isfile(pressureFile) || ~isfile(surfaceFile) || ~isfile(invariantFile)
        runCommand(sprintf('"%s" "%s"',opts.PythonCommand,scriptFile),opts.OutputDir,"ERA5 CDS download failed.");
    else
        disp("ERA5 GRIB files already exist for " + tag + ".");
    end

    if opts.ForceConvert || ~isfile(arlFile)
        dataArl = fullfile(opts.OutputDir,"DATA.ARL");
        if isfile(dataArl)
            delete(dataArl);
        end

        nTimes = numel(unique(day(monthHours),"stable")) * numel(unique(hour(monthHours),"stable"));
        nLevels = numel(opts.PressureLevels) + 1;
        convertCommand = sprintf('"%s" -i"%s" -s"%s" -c"%s" -g%d -x%.4f -y%.4f -d%.1f -n%d -k%d -t%d -z1', ...
            opts.Grib2ArlExe,pressureFile,surfaceFile,invariantFile,opts.OutputProjection, ...
            opts.Center(1),opts.Center(2),opts.GridSpacingKm,opts.GridPoints,nLevels,nTimes);
        runCommand(convertCommand,opts.OutputDir,"grib2arl ERA5 conversion failed.");

        if isfile(dataArl)
            movefile(dataArl,arlFile,"f");
        else
            error("downloadERA5ARL:MissingOutput","grib2arl finished but %s was not created.",dataArl);
        end
    else
        disp("ERA5 ARL file already exists for " + tag + ".");
    end

    arlFiles(k) = arlFile;
end
end

function request = makeCdsRequest(dataset,startTime,endTime,variables,area,pressureLevels)
selectedHours = dateshift(startTime,"start","hour"):hours(1):dateshift(endTime,"start","hour");

request = struct();
request.product_type = "reanalysis";
request.variable = cellstr(variables);
request.year = sprintf("%04d",year(startTime));
request.month = sprintf("%02d",month(startTime));
request.day = cellstr(string(compose("%02d",unique(day(selectedHours),"stable"))));
request.time = cellstr(string(compose("%02d:00",unique(hour(selectedHours),"stable"))));
request.data_format = "grib";
request.download_format = "unarchived";

if ~isempty(pressureLevels)
    request.pressure_level = cellstr(pressureLevels);
end

if ~isempty(area)
    request.area = num2cell(area);
end

request.dataset = dataset;
end

function tag = areaTag(area)
if isempty(area)
    tag = "global";
else
    tag = "N" + numberTag(area(1)) + "_W" + numberTag(area(2)) + "_S" + numberTag(area(3)) + "_E" + numberTag(area(4));
end
end

function tag = numberTag(value)
tag = string(sprintf("%.2f",value));
tag = replace(tag,"-","m");
tag = replace(tag,".","p");
end

function writeCdsScript(scriptFile,pressureRequest,pressureFile,surfaceRequest,surfaceFile,invariantRequest,invariantFile,forceDownload)
fid = fopen(scriptFile,"w");
if fid < 0
    error("downloadERA5ARL:CannotWriteScript","Cannot write %s.",scriptFile);
end
cleanup = onCleanup(@() fclose(fid));

fprintf(fid,"import json\n");
fprintf(fid,"from pathlib import Path\n");
fprintf(fid,"import cdsapi\n\n");
fprintf(fid,"client = cdsapi.Client()\n\n");
writeRetrieveBlock(fid,"pressure_request",pressureRequest,pressureFile,forceDownload);
writeRetrieveBlock(fid,"surface_request",surfaceRequest,surfaceFile,forceDownload);
writeRetrieveBlock(fid,"invariant_request",invariantRequest,invariantFile,forceDownload);
end

function writeRetrieveBlock(fid,requestName,request,targetFile,forceDownload)
dataset = request.dataset;
request = rmfield(request,"dataset");
fprintf(fid,"%s = json.loads(r'''%s''')\n",requestName,jsonencode(request));
fprintf(fid,"target = Path(r'''%s''')\n",targetFile);
if forceDownload
    fprintf(fid,"client.retrieve('%s', %s, str(target))\n\n",dataset,requestName);
else
    fprintf(fid,"if not target.exists():\n");
    fprintf(fid,"    client.retrieve('%s', %s, str(target))\n",dataset,requestName);
    fprintf(fid,"else:\n");
    fprintf(fid,"    print(f'Skipping existing {target}')\n\n");
end
end

function runCommand(command,workingDir,errorMessage)
previousDir = pwd;
cleanup = onCleanup(@() cd(previousDir));
cd(workingDir);
[status,cmdout] = system(command);
if status ~= 0
    error("downloadERA5ARL:CommandFailed","%s\nCommand: %s\nOutput:\n%s",errorMessage,command,cmdout);
end
end
