%% fix_fig_E23_profiles.m  -  redraws the E23 peak profiles (Fig. 6) with Times New Roman
%  and the legend below the axes, so that it covers no curve. Runs nothing new.
%  Input : GT_Evaluation_E23\E23_profiles.mat (written by E23_cmpc_vs_mi.m)
%  Output: GT_Evaluation_E23\Fig6_peak_profiles_TNR.png
clear; close all;
base = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
d    = fullfile(base, 'GT_Evaluation_E23');
S    = load(fullfile(d, 'E23_profiles.mat'));          % fields CMPC, MI, x_NCC_, NCC, D

% 1) Times New Roman for every axis and text object created from now on
set(groot, 'defaultAxesFontName', 'Times New Roman', 'defaultTextFontName', 'Times New Roman', ...
           'defaultLegendFontName', 'Times New Roman', 'defaultAxesFontSize', 10);

key  = {'CMPC', 'MI', 'x_NCC_', 'NCC'};
name = {'Cross-modal phase coherence', 'Mutual information', '|NCC| of intensities', 'NCC of intensities'};
sty  = {'-o', '--s', '-.^', ':d'};
col  = [0.04 0.24 0.57; 0.85 0.37 0.01; 0.48 0.48 0.48; 0.72 0.53 0.04];
xs   = -5:5;
fig  = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 18.3 8.2]);
t    = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for a = 1:2
    ax = nexttile(t); hold(ax, 'on'); box(ax, 'off');
    if a == 1, sel = S.D(:,2) == 0; o = 1; lab = 'x'; else, sel = S.D(:,1) == 0; o = 2; lab = 'y'; end
    for j = 1:numel(key)
        pr = S.(key{j}); pr = pr(:); v = pr(sel); dd = S.D(sel, o);
        [dd, ix] = sort(dd); v = v(ix); v = (v - min(v)) / (max(v) - min(v) + eps);
        plot(ax, dd, v, sty{j}, 'Color', col(j,:), 'LineWidth', 1.3, 'MarkerSize', 5, ...
             'MarkerFaceColor', col(j,:), 'DisplayName', name{j});
    end
    % 2) the zero line is drawn but kept out of the legend (otherwise it appears as "data1")
    xline(ax, 0, ':', 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');
    xlim(ax, [-5.3 5.3]); ylim(ax, [-0.04 1.04]); xticks(ax, xs);
    xlabel(ax, sprintf('Shift in %s (px)', lab));
    if a == 1, ylabel(ax, 'Mean score, scaled to [0, 1]'); end
    title(ax, sprintf('(%s)', char('a' + a - 1)), 'FontWeight', 'normal');
end
% 3) one legend for both panels, placed below the axes in a single row
lg = legend(ax, 'Orientation', 'horizontal', 'Box', 'off');
lg.Layout.Tile = 'south';
exportgraphics(fig, fullfile(d, 'Fig6_peak_profiles_TNR.png'), 'Resolution', 400);
fprintf('Saved %s\n', fullfile(d, 'Fig6_peak_profiles_TNR.png'));
