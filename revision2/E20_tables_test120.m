%% E20_tables_test120.m  -  collect every finished run on the 120 test pairs for the v15 tables
% =========================================================================
% Runs nothing new (about 1 min). It looks in the result folders of all earlier
% experiments, finds every run that covers the 120 test pairs, and prints for each:
% SR3, SR5, NCM, CMR, RMSE of successful pairs, time, McNemar p against the final
% method (GT_Evaluation_E10\test120_Proposed), and SR3/SR5 per dataset.
% Output: printout + GT_Evaluation_E20\Tables_test120.xlsx. Send me the printout.
% =========================================================================
clear; clc; warning('off', 'all');
base  = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
roots = {'GT_Evaluation', 'GT_Evaluation_E9', 'GT_Evaluation_E10'};
outD  = fullfile(base, 'GT_Evaluation_E20'); if ~exist(outD, 'dir'), mkdir(outD); end
ref   = loadRuns(fullfile(base, 'GT_Evaluation_E10', 'test120_Proposed'));
if isempty(ref), error('test120_Proposed not found'); end
ds = unique(ref.dataset);
rows = {};
for r = 1:numel(roots)
    D = dir(fullfile(base, roots{r})); D = D([D.isdir] & ~startsWith({D.name}, '.'));
    for k = 1:numel(D)
        T = loadRuns(fullfile(D(k).folder, D(k).name));
        if isempty(T), continue; end
        [~, ia, ib] = intersect(strcat(ref.dataset,'/',ref.name), strcat(T.dataset,'/',T.name));
        if numel(ia) < 100, continue; end                     % not a run on the 120 test pairs
        T = T(ib,:); R = ref(ia,:);
        s3 = T.success > 0; s5 = T.success5 > 0; e = T.RMSE;
        per = '';
        for j = 1:numel(ds)
            w = strcmp(T.dataset, ds{j});
            per = [per sprintf('%s %.0f/%.0f  ', regexprep(ds{j}, '^[0-9]+\.', ''), 100*mean(s3(w)), 100*mean(s5(w)))]; %#ok<AGROW>
        end
        rows(end+1,:) = {[roots{r} '\' D(k).name], numel(ia), 100*mean(s3), 100*mean(s5), mean(T.NCM,'omitnan'), ...
            mean(T.precision,'omitnan'), mean(e(s3),'omitnan'), mean(T.time,'omitnan'), ...
            mcnemarExact(s3, R.success > 0), mcnemarExact(s5, R.success5 > 0), per}; %#ok<AGROW>
    end
end
S = cell2table(rows, 'VariableNames', {'Run','N','SR3','SR5','NCM','Precision','RMSE_success','Time','p3','p5','PerDataset_SR3_SR5'});
fprintf('%-52s %4s %6s %6s %7s %6s %6s %7s %8s %8s  %s\n', 'Run', 'N', 'SR3', 'SR5', 'NCM', 'Prec', 'RMSE', 'Time', 'p3', 'p5', 'per dataset SR3/SR5');
for i = 1:height(S)
    fprintf('%-52s %4d %6.1f %6.1f %7.1f %6.1f %6.2f %7.2f %8.4f %8.4f  %s\n', S.Run{i}, S.N(i), S.SR3(i), S.SR5(i), ...
        S.NCM(i), S.Precision(i), S.RMSE_success(i), S.Time(i), S.p3(i), S.p5(i), S.PerDataset_SR3_SR5{i});
end
writetable(S, fullfile(outD, 'Tables_test120.xlsx'));
fprintf('\nSaved %s\nSend me everything printed above.\n', fullfile(outD, 'Tables_test120.xlsx'));

function T = loadRuns(folder)
    T = table(); F = dir(fullfile(folder, '*.mat'));
    if numel(F) < 100, return; end
    f = {'dataset','name','success','success5','NCM','CMR','RMSE','time','precision'};
    C = cell(numel(F), numel(f));
    for i = 1:numel(F)
        try, m = load(fullfile(F(i).folder, F(i).name)); catch, continue; end
        if ~isfield(m, 'success') || ~isfield(m, 'name'), return; end
        for j = 1:numel(f)
            if isfield(m, f{j}) && ~isempty(m.(f{j})), v = m.(f{j}); else, v = NaN; end
            if j > 2, if numel(v) ~= 1, v = NaN; end, v = double(v); end   % E19 multi-variant files skipped
            C{i,j} = v;
        end
    end
    ok = ~cellfun(@isempty, C(:,1)); C = C(ok,:);
    T = cell2table(C, 'VariableNames', f);
    for j = 3:numel(f), if iscell(T.(f{j})), T.(f{j}) = cell2mat(T.(f{j})); end, end
    if ~iscell(T.dataset), T.dataset = cellstr(T.dataset); end
    if ~iscell(T.name), T.name = cellstr(T.name); end
end

function p = mcnemarExact(a, b)
    n01 = nnz(a & ~b); n10 = nnz(~a & b); n = n01 + n10;
    if n == 0, p = 1; return; end
    p = min(1, 2 * binocdf(min(n01, n10), n, 0.5));
end
