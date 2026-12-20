function manifest = run_hysplit_case(cfg, source, startUTC, dataset, executeModel)
%RUN_HYSPLIT_CASE Run one traceable 120-h dispersion and dose case.
%
% MATLAB prepares the HYSPLIT files and calls the same Windows executables
% used by the final controlled experiment. Each case has its own directory,
% so products from another run cannot be mistaken for current output.

if nargin < 5
    executeModel = true;
end
dataset = upper(string(dataset));
sourceName = replace(string(source.Name(1)), " ", "_");
job = fullfile(cfg.outputDir, 'HYSPLIT_Demonstration', sourceName, dataset, ...
    string(startUTC,'yyyyMMdd_HH'));
if ~exist(job,'dir'), mkdir(job); end

finishUTC = startUTC + hours(cfg.runHours);
metFiles = select_met_files(cfg, dataset, startUTC, finishUTC);
tag = string(startUTC,'MMddHH');
tg = "TG_" + tag; cg = "CG_" + tag;
dg = "DG_" + tag; sg = "SG_" + tag;

copy_required(fullfile(cfg.hysplitWorking,'ASCDATA.CFG'), job);
copy_required(fullfile(cfg.hysplitWorking,'activity_unit.txt'), job);
write_control(cfg, source, startUTC, metFiles, tg, fullfile(job,'CONTROL'));
write_setup(cfg, fullfile(job,'SETUP.CFG'));
write_emission(cfg, startUTC, fullfile(job,'TeradaEmission.txt'));

if ~executeModel
    manifest = struct('source',string(source.Name(1)),'dataset',dataset, ...
        'start_utc',string(startUTC,'yyyy-MM-dd HH:mm'), ...
        'run_hours',cfg.runHours,'meteorological_files',{cellstr(metFiles)}, ...
        'CONTROL',fullfile(job,'CONTROL'),'SETUP',fullfile(job,'SETUP.CFG'), ...
        'emission_schedule',fullfile(job,'TeradaEmission.txt'), ...
        'status',"inputs prepared; HYSPLIT not executed");
    writelines(jsonencode(manifest,'PrettyPrint',true), ...
        fullfile(job,'input_manifest.json'));
    return
end

commands = {
    fullfile(cfg.hysplitExec,'hycs_std.exe'), ...
    sprintf('"%s" -1:1:11025.8:C137 -2:1:8.0233:I131 +eTeradaEmission +oCG_ +t%s', ...
        fullfile(cfg.hysplitExec,'condecay.exe'),tag), ...
    sprintf('"%s" -b0.925 -i%s -o%s -s1 -t1 -d0 -aactivity_unit.txt -q1 -e1', ...
        fullfile(cfg.hysplitExec,'con2rem.exe'),cg,dg), ...
    sprintf('"%s" -i%s -o%s -l -pDOSE', ...
        fullfile(cfg.hysplitExec,'concsum.exe'),dg,sg), ...
    sprintf('"%s" -d1 -i%s -o%s -s1', ...
        fullfile(cfg.hysplitExec,'con2asc.exe'),cg,cg), ...
    sprintf('"%s" -d1 -i%s -o%s -s1', ...
        fullfile(cfg.hysplitExec,'con2asc.exe'),dg,dg)};

status = zeros(numel(commands),1);
logs = strings(numel(commands),1);
for k = 1:numel(commands)
    [status(k), logs(k)] = run_in_folder(job, commands{k});
    writelines(logs(k), fullfile(job,sprintf('%02d_command.log',k)));
    if status(k) ~= 0
        error('HYSPLIT processing stopped at command %d. See %s.', k, job);
    end
end

sgInput = sg;
if isfile(fullfile(job,sg + ".bin")), sgInput = sg + ".bin"; end
command = sprintf('"%s" -d1 -i%s -o%s -s1', ...
    fullfile(cfg.hysplitExec,'con2asc.exe'),sgInput,sg);
[lastStatus,lastLog] = run_in_folder(job,command);
writelines(lastLog,fullfile(job,'07_con2asc_SG.log'));
status(end+1) = lastStatus;

manifest = struct('source',string(source.Name(1)),'dataset',dataset, ...
    'start_utc',string(startUTC,'yyyy-MM-dd HH:mm'), ...
    'run_hours',cfg.runHours,'meteorological_files',{cellstr(metFiles)}, ...
    'CONTROL',fullfile(job,'CONTROL'),'TG',fullfile(job,tg), ...
    'CG',fullfile(job,cg),'DG',fullfile(job,dg),'SG',fullfile(job,sg), ...
    'return_codes',status,'complete',all(status==0));
writelines(jsonencode(manifest,'PrettyPrint',true), ...
    fullfile(job,'run_manifest.json'));
end

function files = select_met_files(cfg,dataset,startUTC,endUTC)
switch dataset
    case "ERA5"
        root = cfg.met.ERA5;
        months = dateshift(startUTC,'start','month'):calmonths(1):dateshift(endUTC,'start','month');
        names = "ERA" + string(months,'yyMM');
    case "NCEP"
        root = cfg.met.NCEP;
        months = dateshift(startUTC,'start','month'):calmonths(1):dateshift(endUTC,'start','month');
        names = "RP" + string(months,'yyyyMM') + ".gbl";
    case "GDAS"
        root = cfg.met.GDAS;
        calendarDays = dateshift(startUTC,'start','day'):caldays(1):dateshift(endUTC,'start','day');
        shortMonth = lower(string(calendarDays,'MMM'));
        weekNumber = min(5,floor((day(calendarDays)-1)./7)+1);
        names = "gdas1." + shortMonth + string(calendarDays,'yy') + ".w" + string(weekNumber);
    otherwise
        error('Unknown meteorological dataset: %s',dataset);
end
names = unique(names,'stable');
files = strings(numel(names),1);
for k = 1:numel(names)
    files(k) = fullfile(root,names(k));
    if ~isfile(files(k)), error('Meteorological file not found: %s',files(k)); end
end
end

function write_control(cfg,source,startUTC,metFiles,output,path)
lines = [string(startUTC,'yyyy MM dd HH'); "1"; ...
    sprintf('%.4f %.4f %.2f',source.Latitude(1),source.Longitude(1),cfg.releaseHeightM); ...
    string(cfg.runHours); "0"; "10000.0"; string(numel(metFiles))];
for k = 1:numel(metFiles)
    [folder,name,ext] = fileparts(metFiles(k));
    lines(end+1:end+2) = [string(folder) + filesep; string(name) + string(ext)];
end
lines = [lines; "2"; "C137"; "1.0"; string(cfg.runHours); ...
    string(startUTC,'yyyy MM dd HH') + " 00"; ...
    "I131"; "1.0"; string(cfg.runHours); string(startUTC,'yyyy MM dd HH') + " 00"; ...
    "1"; "0.00 0.00"; sprintf('%.2f %.2f',cfg.gridResolutionDeg,cfg.gridResolutionDeg); ...
    sprintf('%.1f %.1f',cfg.gridSpanDeg,cfg.gridSpanDeg); "./"; output; ...
    "4"; "0 10 20 30"; "00 00 00 00 00"; "00 00 00 00 00"; ...
    sprintf('00 %02d 00',cfg.outputIntervalHours); "2"; ...
    "1.0 1.0 1.0"; "0.01 0.0 0.0 0.0 0.0"; "0.0 8.0E-05 8.0E-05"; ...
    "10960.0"; "0.0"; "0.0 0.0 0.0"; "0.01 0.0 0.0 0.0 0.0"; ...
    "1.0E-3 4.0E-05 4.0E-05"; "8.0"; "0.0"];
writelines(lines,path);
end

function write_setup(cfg,path)
lines = ["&SETUP"; sprintf(' numpar = %d,',cfg.numpar); ...
    sprintf(' maxpar = %d,',cfg.maxpar); " ninit = 1,"; " ndump = 24,"; ...
    " ncycl = 3,"; " pinpf = 'PARINIT',"; " poutf = 'PARDUMP',"; "/"];
writelines(lines,path);
end

function write_emission(cfg,accidentStart,path)
T = readtable(cfg.sourceWorkbook,'Sheet','Sheet1','VariableNamingRule','preserve');
required = ["Starttime(JST)" "Duration(h)" "C137" "I131"];
if ~all(ismember(required,string(T.Properties.VariableNames)))
    error('Terada Sheet1 does not contain the required columns.');
end
startJST = datetime(T.("Starttime(JST)"));
duration = double(T.("Duration(h)"));
c137 = repair_scientific(double(T.C137));
i131 = repair_scientific(double(T.I131));
valid = ~isnat(startJST) & isfinite(duration) & isfinite(c137) & isfinite(i131);
startJST=startJST(valid); duration=duration(valid); c137=c137(valid); i131=i131(valid);
startUTC = startJST-hours(9);
relativeHours = hours(startUTC-min(startUTC));

changesTime = accidentStart + hours(relativeHours);
changesC = c137; changesI = i131;
for k = 1:numel(changesTime)-1
    stopTime = changesTime(k)+hours(duration(k));
    if stopTime < changesTime(k+1)
        changesTime(end+1)=stopTime; changesC(end+1)=0; changesI(end+1)=0; %#ok<AGROW>
    end
end
changesTime(end+1)=accidentStart+hours(cfg.runHours);
changesC(end+1)=0; changesI(end+1)=0;
[changesTime,order]=sort(changesTime); changesC=changesC(order); changesI=changesI(order);
keep = changesTime <= accidentStart+hours(cfg.runHours);
changesTime=changesTime(keep); changesC=changesC(keep); changesI=changesI(keep);

lines = "YYYY MM DD HH Cs-137 I-131p";
for k = 1:numel(changesTime)
    lines(end+1) = string(changesTime(k),'yyyy MM dd HH') + " " + ...
        sprintf('%.8E %.8E',changesC(k),changesI(k)); %#ok<AGROW>
end
writelines(lines,path);
end

function values = repair_scientific(values)
for k = 1:numel(values)
    if ~isfinite(values(k)) || values(k)<=0, continue; end
    digits = regexprep(sprintf('%.0f',values(k)),'0+$','');
    token = regexp(digits,'^(\d{2,4})10(1[1-5])$','tokens','once');
    if isempty(token), continue; end
    mantissa = str2double(string(token{1}(1)) + "." + string(token{1}(2:end)));
    values(k) = mantissa * 10^str2double(token{2});
end
end

function copy_required(source,destination)
if ~isfile(source), error('Required file not found: %s',source); end
copyfile(source,destination,'f');
end

function [status,output] = run_in_folder(folder,command)
old = pwd;
cleanup = onCleanup(@() cd(old));
cd(folder);
if ~startsWith(string(command),'"')
    command = '"' + string(command) + '"';
end
[status,output] = system(char(command));
clear cleanup
end

