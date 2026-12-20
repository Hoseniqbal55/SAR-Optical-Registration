%% E15_ossift_cause.m  -  which warp breaks OS-SIFT, and is the black border the cause?
% =========================================================================
% E14: OS-SIFT works on unwarped OSdataset pairs but fails on warped ones.
% This runs OS-SIFT on 5 pairs under one change at a time (about 15 min):
%   none      : unwarped pair
%   shift     : translation only (20, -15) px
%   rot       : rotation only, 8 deg about the centre
%   scale     : scale only, 1.08
%   E10       : the E10 warp of the pair, black corners (as in E10)
%   E10-grey  : the same warp, corners filled with the image median
% Correct = within 5 px of the true position (OSdataset pairs are only aligned
% to ~2-3 px, so 3 px would be too strict for the unwarped case).
% Nothing is saved; only the printout is needed.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
addpath(genpath('G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main'));
S = load('G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets\GT_Evaluation_E10\PairListOS.mat'); P = S.P;

ks = [1 2 3 8 10];                       % pairs where unwarped OS-SIFT worked in E14
th = 8 * pi / 180;
W = {'none',     eye(3),                                   0;
     'shift',    [1 0 20; 0 1 -15; 0 0 1],                 0;
     'rot',      [cos(th) -sin(th) 0; sin(th) cos(th) 0; 0 0 1], 0;
     'scale',    diag([1.08 1.08 1]),                      0;
     'E10',      [],                                       0;
     'E10-grey', [],                                       1};
N = zeros(numel(ks), size(W,1)); M = N;
for i = 1:numel(ks)
    k = ks(i);
    Is0 = imread(P(k).sar); Io = imread(P(k).opt); [h, w, ~] = size(Is0);
    C = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1];
    for j = 1:size(W,1)
        A = W{j,2}; if isempty(A), A = P(k).A; end
        Ac = C * A / C;
        fill = 0; if W{j,3}, fill = median(double(Is0(:))); end
        if isequal(A, eye(3))
            Is = Is0;
        else
            Is = imwarp(Is0, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', fill);
        end
        r = runOSSIFTWrapper(Is, Io, struct());
        a = r.putativePts1; b = r.putativePts2;
        M(i,j) = size(a,1);
        if ~isempty(a)
            Z = Ac \ [a'; ones(1, size(a,1))];
            N(i,j) = nnz(sqrt(sum(((Z(1:2,:) ./ Z(3,:))' - b).^2, 2)) < 5);
        end
        clc; fprintf('pair %d of %d, case %d of %d done\n', i, numel(ks), j, size(W,1));
    end
end
clc;
fprintf('correct / all matches (correct = within 5 px)\n%-7s', 'pair');
fprintf('%11s', W{:,1}); fprintf('\n');
for i = 1:numel(ks)
    fprintf('%-7s', P(ks(i)).name);
    for j = 1:size(W,1), fprintf('%11s', sprintf('%d/%d', N(i,j), M(i,j))); end
    fprintf('\n');
end
fprintf('\nSend me this table (and CSC2.m from the OS-SIFT folder if you can).\n');
