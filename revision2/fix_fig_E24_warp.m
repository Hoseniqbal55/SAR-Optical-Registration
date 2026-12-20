%% fix_fig_E24_warp.m  -  redraws the E24 figure (Fig. 7) with Times New Roman and the
%  legend below the axes, so that it covers no curve. Runs nothing new.
%  Input : GT_Evaluation_E24\Summary_E24.xlsx, sheet 'tertiles' (written by E24_warp_magnitude.m)
%  Output: GT_Evaluation_E24\Fig7_warp_magnitude_TNR.png
clear; close all;
base = 'G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets';
d    = fullfile(base, 'GT_Evaluation_E24');
T    = readtable(fullfile(d, 'Summary_E24.xlsx'), 'Sheet', 'tertiles');

% 1) Times New Roman for every axis and text object created from now on
set(groot, 'defaultAxesFontName', 'Times New Roman', 'defaultTextFontName', 'Times New Roman', ...
           'defaultLegendFontName', 'Times New Roman', 'defaultAxesFontSize', 10);

show = {'Proposed', 'MINIMA-RoMa', 'XoFTR', 'ReDFeat', 'RIFT'};
sty  = {'-o', '--s', '-.^', ':d', ':v'};
col  = [0.04 0.24 0.57; 0.85 0.37 0.01; 0.48 0.48 0.48; 0.72 0.53 0.04; 0.42 0.24 0.60];
withCI = [true true false false false];                  % 95% Wilson intervals for the first two
off  = [-0.06 0.06 0 0 0];
vars = {'|rotation|', 'Tertile of |rotation|', {'0-3.1°', '3.1-6.5°', '6.5-10.5°'};
        '|log2 scale|', 'Tertile of scale change', {'< 2.9%', '2.9-5.8%', '5.8-11.2%'}};
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 18.3 8.2]);
t   = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for a = 1:2
    ax = nexttile(t); hold(ax, 'on'); box(ax, 'off');
    for j = 1:numel(show)
        w = strcmp(T.Variable, vars{a,1}) & strcmp(T.Method, show{j});
        R = sortrows(T(w,:), 'Tertile'); x = R.Tertile' + off(j);
        if withCI(j)
            errorbar(ax, x, R.SR3', R.SR3' - R.SR3_lo', R.SR3_hi' - R.SR3', sty{j}, 'Color', col(j,:), ...
                'LineWidth', 1.3, 'MarkerSize', 5, 'MarkerFaceColor', col(j,:), 'CapSize', 4, 'DisplayName', show{j});
        else
            plot(ax, x, R.SR3', sty{j}, 'Color', col(j,:), 'LineWidth', 1.1, 'MarkerSize', 5, ...
                'MarkerFaceColor', col(j,:), 'DisplayName', show{j});
        end
    end
    xlim(ax, [0.7 3.3]); ylim(ax, [-2 68]); xticks(ax, 1:3); xticklabels(ax, vars{a,3});
    xlabel(ax, vars{a,2}); if a == 1, ylabel(ax, 'SR3 (%)'); end
    title(ax, sprintf('(%s)', char('a' + a - 1)), 'FontWeight', 'normal');
end
% 2) one legend for both panels, placed below the axes in a single row
lg = legend(ax, 'Orientation', 'horizontal', 'Box', 'off');
lg.Layout.Tile = 'south';
exportgraphics(fig, fullfile(d, 'Fig7_warp_magnitude_TNR.png'), 'Resolution', 400);
fprintf('Saved %s\n', fullfile(d, 'Fig7_warp_magnitude_TNR.png'));
