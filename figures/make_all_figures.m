%% make_all_figures.m  -  every result figure of the revised manuscript, from YOUR data
%  Fig. 2  heatmap of success rate per dataset and method   (from Summary.xlsx)
%  Fig. 3  qualitative matches on real test pairs            (re-runs the methods)
%          FULL_GRID = false : RIFT vs Proposed (2 x 5)
%          FULL_GRID = true  : all 10 methods (10 x 5), as in the original Fig. 2
%  Fig. 4  ablation                                          (from Summary.xlsx)
%  Fig. 5  parameter sensitivity on validation pairs         (from Summary.xlsx)
%  Run:  >> make_all_figures
%  The PNGs are saved at 300 dpi and at true print size. In Word, insert them WITHOUT resizing
%  (Picture Format > Size > Reset / scale 100 %), so that all text is exactly Times New Roman 9 pt.
%  Output: Fig2_heatmap.png, Fig3_qualitative.png, Fig4_ablation.png, Fig5_sensitivity.png (300 dpi)
clear; close all; restoredefaultpath; rng('default');
cd(fileparts(fileparts(mfilename('fullpath')))); addpath('functions', 'baselines');
FULL_GRID  = true;                                     % true: all 10 methods x 5 datasets (as in the original submission)
SHOW_PTS   = true;                                     % yellow dots at the matched keypoints (as in the original submission)
% All text in Times New Roman 9 pt. Figures are created at their PRINT width (cm);
% insert them in Word at 100 % scale so that 9 pt stays 9 pt.
FN = 'Times New Roman'; FS = 9;
set(groot, 'defaultAxesFontName', FN, 'defaultTextFontName', FN, 'defaultAxesFontSize', FS, 'defaultTextFontSize', FS, ...
    'defaultLegendFontName', FN, 'defaultLegendFontSize', FS, 'defaultAxesLabelFontSizeMultiplier', 1, ...
    'defaultAxesTitleFontSizeMultiplier', 1, 'defaultAxesTitleFontWeight', 'normal');
GT   = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets\GT_Evaluation';
XLS  = fullfile(GT, 'Summary.xlsx');                   % option A summary
O = readtable(XLS, 'Sheet', 'overall', 'TextType', 'string');
D = readtable(XLS, 'Sheet', 'per_dataset', 'TextType', 'string');
val = @(T, run, col) T.(col)(T.Run == run);

%% ---------------- Fig. 2: heatmap (SR within 5 px) ----------------
runs  = ["main_OS-SIFT","main_MS-HLMO","main_RIFT2","main_HOPC","main_RIFT", ...
         "main_LoFTR","main_ReDFeat","main_XoFTR","main_MINIMA-RoMa","ablH_FULL"];
mlab  = ["OS-SIFT","MS-HLMO","RIFT2","HOPC","RIFT","LoFTR*","ReDFeat*","XoFTR*","MINIMA-RoMa*","Proposed"];
dsets = ["3.sar2opt","4.SEN1-2","5.WHU-SEN-City","7.GF3","8.Radarsat"];
dlab  = ["sar2opt","SEN1-2","WHU-SEN-City","GF3","Radarsat"];
M = zeros(numel(runs), numel(dsets));
for i = 1:numel(runs), for j = 1:numel(dsets)
    M(i,j) = D.SR5(D.Run == runs(i) & D.Dataset == dsets(j));
end, end
f2 = figure('Color','w','Units','centimeters','Position',[2 2 16 11.5]);
imagesc(M, [0 100]); colormap(f2, flipud(bone(256)) .* [0.75 0.88 1]);
cb = colorbar; cb.FontName = FN; cb.FontSize = FS; cb.Label.String = 'Success rate within 5 px (%)'; cb.Label.FontSize = FS; cb.Label.FontName = FN;
dl2 = dlab; dl2(dl2 == "WHU-SEN-City") = "WHU-SEN-\newlineCity";     % two lines, so labels stay horizontal
set(gca, 'XTick', 1:numel(dlab), 'XTickLabel', dl2, 'TickLabelInterpreter','tex', 'XTickLabelRotation', 0, ...
    'YTick', 1:numel(mlab), 'YTickLabel', mlab, 'FontName', FN, 'FontSize', FS, 'TickLength', [0 0]);
for i = 1:size(M,1), for j = 1:size(M,2)
    c = 'k'; if M(i,j) > 55, c = 'w'; end
    w = 'normal'; if mlab(i) == "Proposed", w = 'bold'; end
    text(j, i, sprintf('%.1f', M(i,j)), 'HorizontalAlignment','center', 'FontName',FN, 'FontSize',FS, 'Color',c, 'FontWeight',w);
end, end
yline(5.5, 'k', 'LineWidth', 1.5); yline(9.5, 'k', 'LineWidth', 1.5);
exportgraphics(f2, 'Fig2_heatmap.png', 'Resolution', 300);

%% ---------------- Fig. 4: ablation ----------------
ab   = ["ablH_FULL","ablH_D1","ablH_D2","ablH_D3","ablH_D4","ablH_D5","ablH_D6","ablH_D7"];
abl  = ["FULL","D1","D2","D3","D4","D5","D6","D7"];
sr  = arrayfun(@(r) val(O, r, 'SR'), ab);  sr5 = arrayfun(@(r) val(O, r, 'SR5'), ab);
ncm = arrayfun(@(r) val(O, r, 'NCM_mean'), ab);
f4 = figure('Color','w','Units','centimeters','Position',[2 2 17 9]);
tl4 = tiledlayout(f4, 2, 1, 'TileSpacing','compact', 'Padding','compact');
x = 1:numel(abl);
ax1 = nexttile(tl4);                                   % (a) success rate
b = bar(ax1, x, [sr(:) sr5(:)], 'grouped', 'BarWidth', 0.8);
b(1).FaceColor = [0.17 0.42 0.64]; b(2).FaceColor = [0.61 0.76 0.89];
yline(ax1, sr(1), '--', 'Color', [0.17 0.42 0.64], 'HandleVisibility','off');
set(ax1, 'XTick', x, 'XTickLabel', abl, 'XTickLabelRotation', 0, 'YLim', [0 45], 'FontName', FN, 'FontSize', FS); box(ax1, 'off');
ylabel(ax1, 'Success rate (%)'); title(ax1, '(a) Success rate');
lg = legend(ax1, {'< 3 px','< 5 px'}, 'Orientation','horizontal', 'Location','north', 'Box','off', 'FontName',FN, 'FontSize',FS);
lg.ItemTokenSize = [12 7];
text(ax1, find(abl == "D4"), 1.5, '0', 'HorizontalAlignment','center', 'FontName',FN, 'FontSize',FS);
ax2 = nexttile(tl4);                                   % (b) correct matches
b2 = bar(ax2, x, ncm, 0.55, 'FaceColor', 'flat'); b2.CData = repmat([0.90 0.65 0.64], numel(ncm), 1); b2.CData(1,:) = [0.75 0.31 0.30];
set(ax2, 'XTick', x, 'XTickLabel', abl, 'XTickLabelRotation', 0, 'YLim', [0 75], 'FontName', FN, 'FontSize', FS); box(ax2, 'off');
ylabel(ax2, {'Correct matches','per pair'}); title(ax2, '(b) Correct matches');
text(ax2, find(abl == "D4"), 3, '0', 'HorizontalAlignment','center', 'FontName',FN, 'FontSize',FS);
exportgraphics(f4, 'Fig4_ablation.png', 'Resolution', 300);

%% ---------------- Fig. 5: sensitivity (validation pairs) ----------------
sw = { 'sens_tauW_',           [0.15 0.3 0.5 1],                      '\tau_w (Eq. 2)';
       'sens_alpha_',          0:0.1:1,                               '\alpha (Eq. 5)';
       'sens_numEigs_',        [4 6 8 10 12],                         'K (Eq. 4)';
       'sens_specSpatialSigma_',[15 30 45 60],                        '\sigma_s (Eq. 3)';
       'sens_specMaxNeighbors_',[5 10 15 20 25],                      'max. neighbours';
       'sens_inlierThresh_',   [1.5 2 2.5 3 4],                       '\epsilon (px)';
       'sens3_expandRadius_',  [2 3 4],                               'expansion radius (px)'};
f5 = figure('Color','w','Units','centimeters','Position',[2 2 17 10]);
for k = 1:size(sw,1)
    v = sw{k,2}; a = nan(size(v)); c = nan(size(v));
    for i = 1:numel(v)
        tag = string([sw{k,1} num2str(v(i))]);
        if any(O.Run == tag), a(i) = val(O, tag, 'SR'); c(i) = val(O, tag, 'SR5'); end
    end
    subplot(2,4,k); plot(v, a, 'o-', 'Color',[0.17 0.42 0.64], 'MarkerFaceColor',[0.17 0.42 0.64]); hold on;
    plot(v, c, 's--', 'Color',[0.48 0.65 0.81]); ylim([0 35]); xlabel(sw{k,3}); box off;
    if k == 1 || k == 5, ylabel('Success rate (%)'); end
    if k == 1, legend({'< 3 px','< 5 px'}, 'Box','off', 'Location','southeast'); end
end
g = ["6-4-3","8-5-3","5-3-2"]; a = arrayfun(@(s) val(O, "sens4_reanchorThresh_" + s, 'SR'), g); c = arrayfun(@(s) val(O, "sens4_reanchorThresh_" + s, 'SR5'), g);
subplot(2,4,8); plot(1:3, a, 'o-', 'Color',[0.17 0.42 0.64], 'MarkerFaceColor',[0.17 0.42 0.64]); hold on; plot(1:3, c, 's--', 'Color',[0.48 0.65 0.81]);
set(gca, 'XTick', 1:3, 'XTickLabel', g); ylim([0 35]); xlabel('gates (px, Eq. 9)'); box off;
exportgraphics(f5, 'Fig5_sensitivity.png', 'Resolution', 300);
disp('Saved Fig2_heatmap.png, Fig4_ablation.png, Fig5_sensitivity.png');

%% ---------------- Fig. 3: qualitative matches on real test pairs ----------------
S0 = load(fullfile(GT, 'PairList.mat')); P = S0.P; S = P(strcmp({P.split}, 'test'));   % same list as the evaluation
names = {'3_2160_1920', 'd30890', 'd10312', 'sar_11836', 'sar_5463'};
prmP  = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55,'coherenceMode','eq32','tauW',0.30, ...
               'lambdaPC',0.5,'inlierThresh',3.0,'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true);
base = 'G:\Comparisons_Pilot_Test\Datasets\All codes\';
meth = { 'RIFT',        @runRIFTWrapper,    'G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main';
         'OS-SIFT',     @runOSSIFTWrapper,  [base '2.OS-SIFT\OS-SIFT-main'];
         'MS-HLMO',     @runMSHLMOWrapper,  [base '4.MS-HLMO\MS-HLMO_registration-v1.0-main\MS-HLMO_registration-v1.0'];
         'RIFT2',       @runRIFT2Wrapper,   [base '8. RIFT2\RIFT2-multimodal-matching-rotation-master'];
         'HOPC',        @runHOPCWrapper,    [base '10. HOPC\HOPC-main'];
         'ReDFeat',     'csv', ''; 'LoFTR', 'csv', ''; 'XoFTR', 'csv', ''; 'MINIMA-RoMa', 'csv', '';
         'Proposed',    @phaseCoherenceRegistration, '' };
if ~FULL_GRID, meth = meth([1 end], :); end
nM = size(meth,1); nD = numel(names);
rowName = meth(:,1); isDL = cellfun(@ischar, meth(:,2)); rowName(isDL) = strcat(rowName(isDL), '*');   % * = deep learning
rowName(strcmp(rowName, 'MINIMA-RoMa*')) = {{'MINIMA-', 'RoMa*'}};      % long name on two lines
% Layout: rows = methods, columns = datasets (horizontal arrangement, no gaps).
nR = nM; nC = nD;
W = 17;                          % print width (cm) - insert in Word at 17 cm
L = 1.7; Tm = 0.45; lab = 0.42;   % left margin (horizontal row labels), top margin (column headers), label below each panel
gx = 0.12; gy = 0.12;            % gaps between panels (cm)
tw = (W - L - (nC-1)*gx) / nC;   % panel width
k1 = find(strcmp({S.name}, names{1}), 1); I1 = imread(S(k1).sar); th = tw * size(I1,1) / (2*size(I1,2));  % panel height (image pair)
H = Tm + nR*(th + lab) + (nR-1)*gy + 0.3;
% ---- phase 1: run all methods and store the matches (some baseline codes close figures) ----
R = cell(nM, nD);
for mi = 1:nM
    for i = 1:nD
        k = find(strcmp({S.name}, names{i}), 1);               % index within the TEST list = evaluation seed
        Is = imread(S(k).sar); Io = imread(S(k).opt);
        [h, w, ~] = size(Is); C = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * S(k).A / C;
        Isw = imwarp(Is, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0); Hgt = inv(Ac);
        restoredefaultpath; addpath('functions', 'baselines');
        if ~isempty(meth{mi,3}), addpath(genpath(meth{mi,3})); end
        rng(2026 + k, 'twister');                              % identical to Evaluate_GT (cfg.seed + k)
        if ischar(meth{mi,2})                                  % deep-learning matches exported by run_dl_matchers.py
            f = fullfile(GT, 'dl_matches', meth{mi,1}, sprintf('%s__%s.csv', S(k).dataset, S(k).name));
            Mx = readmatrix(f); r = struct('kp1',[],'kp2',[]);
            if size(Mx,1) >= 4, r = commonRansac(Mx(:,1:2), Mx(:,3:4), r); else, r.matchedPts1 = []; r.matchedPts2 = []; end
        elseif strcmp(meth{mi,1}, 'Proposed')
            r = phaseCoherenceRegistration(Isw, Io, prmP);
        else
            r = meth{mi,2}(Isw, Io, struct());
        end
        R{mi,i} = struct('A', gray01(Isw), 'B', gray01(Io), 'm1', r.matchedPts1, 'm2', r.matchedPts2, 'Hgt', Hgt, 'w', w);
        fprintf('  %-12s %-14s done\n', meth{mi,1}, dlab(i));
    end
end
restoredefaultpath; addpath('functions', 'baselines'); close all;

% ---- phase 2: draw ----
f3 = figure('Color','w','Units','centimeters','Position',[1 1 W H]);
for mi = 1:nM
    for i = 1:nD
        q = R{mi,i}; row = mi; col = i; w = q.w;
        x = L + (col-1)*(tw + gx); y = H - Tm - row*th - (row-1)*(lab + gy);
        ax = axes('Parent', f3, 'Units','centimeters','Position',[x y tw th]);
        imshow([q.A, q.B], 'Parent', ax); hold(ax, 'on');
        m1 = q.m1; m2 = q.m2; nOk = 0; nAll = 0;
        if ~isempty(m1)
            ok = vecnorm(m1 * q.Hgt(1:2,1:2)' + q.Hgt(1:2,3)' - m2, 2, 2) < 3; nOk = nnz(ok); nAll = numel(ok);
            bad = find(~ok); bad = bad(1:min(end,150)); good = find(ok); good = good(1:min(end,150));
            if ~isempty(bad),  plot(ax, [m1(bad,1) m2(bad,1)+w]',  [m1(bad,2) m2(bad,2)]',  '-', 'Color',[0.90 0.10 0.10], 'LineWidth',0.5); end
            if ~isempty(good), plot(ax, [m1(good,1) m2(good,1)+w]', [m1(good,2) m2(good,2)]', '-', 'Color',[0.10 0.75 0.10], 'LineWidth',0.6); end
            if SHOW_PTS
                sel = [bad; good];
                plot(ax, m1(sel,1), m1(sel,2), '.', 'Color',[1 0.85 0], 'MarkerSize',4);
                plot(ax, m2(sel,1)+w, m2(sel,2), '.', 'Color',[1 0.85 0], 'MarkerSize',4);
            end
        end
        text(ax, 0.5, -0.03, sprintf('%d / %d', nOk, nAll), 'Units','normalized', 'HorizontalAlignment','center', 'VerticalAlignment','top', 'FontName',FN, 'FontSize',FS);
        if row == 1
            text(ax, 0.5, 1.02, char(dlab(col)), 'Units','normalized', 'HorizontalAlignment','center', 'VerticalAlignment','bottom', 'FontName',FN, 'FontSize',FS);
        end
        if col == 1
            text(ax, -0.04, 0.5, rowName{row}, 'Units','normalized', 'HorizontalAlignment','right', 'VerticalAlignment','middle', 'FontName',FN, 'FontSize',FS);
        end
    end
end
restoredefaultpath; addpath('functions', 'baselines');
exportgraphics(f3, 'Fig3_qualitative.png', 'Resolution', 300);
disp('Saved Fig3_qualitative.png  (number below each panel: correct / returned matches)');

function g = gray01(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    g = im2double(I);
end
