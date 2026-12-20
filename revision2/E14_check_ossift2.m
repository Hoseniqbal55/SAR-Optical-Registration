%% E14_check_ossift2.m  -  why does OS-SIFT give 0 correct matches?
% =========================================================================
% E13 showed that swapping x/y does not help. This script tests the other
% possible causes on the same 10 OSdataset pairs (about 10 min):
%   unwarped : OS-SIFT on the original (unwarped) pair. OSdataset pairs are
%              roughly aligned, so correct matches lie within ~5 px of each
%              other. If this is also ~0, OS-SIFT itself fails on these images.
%   asis / swapXY / swapIm / both : correct matches (< 3 px) on the warped
%              pair for the matches as returned, with x/y swapped, with the
%              SAR/optical lists swapped, and with both swapped.
%   model    : the affine model OS-SIFT + RANSAC found, next to the true one
%              (rotation in degrees, scale, tx, ty).
% Nothing is saved; only the printout is needed.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
addpath(genpath('G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main'));
S = load('G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets\GT_Evaluation_E10\PairListOS.mat'); P = S.P;

R = cell(10, 1);
for k = 1:10
    Is0 = imread(P(k).sar); Io = imread(P(k).opt); [h, w, ~] = size(Is0);
    % 1) unwarped pair
    r0 = runOSSIFTWrapper(Is0, Io, struct());
    a0 = r0.putativePts1; b0 = r0.putativePts2;
    nU = 0; if ~isempty(a0), nU = nnz(sqrt(sum((a0 - b0).^2, 2)) < 5); end
    % 2) warped pair, as in E10
    C = [1 0 (w+1)/2; 0 1 (h+1)/2; 0 0 1]; Ac = C * P(k).A / C;
    Is = imwarp(Is0, affinetform2d(Ac), 'OutputView', imref2d([h w]), 'FillValues', 0);
    Hgt = inv(Ac);
    r = runOSSIFTWrapper(Is, Io, struct());
    a = r.putativePts1; b = r.putativePts2;
    n = zeros(1, 4); T = nan(3);
    if size(a, 1) >= 3
        n = [ncm(Hgt, a, b), ncm(Hgt, a(:,[2 1]), b(:,[2 1])), ...
             ncm(Hgt, b, a), ncm(Hgt, b(:,[2 1]), a(:,[2 1]))];
    end
    if ~isempty(r.tform)
        if isprop(r.tform, 'A'), T = r.tform.A; else, T = r.tform.T'; end
    end
    R{k} = sprintf('%-7s %4d %4d %5d | %5d %6d %6d %5d | %s | %s', P(k).name, ...
        size(a0,1), nU, size(a,1), n, desc(T), desc(Hgt));
    clc; fprintf('pair %d of 10 done\n', k);
end
clc;
fprintf('%-7s %4s %4s %5s | %5s %6s %6s %5s | %-30s | %s\n', 'pair', 'CSC0', 'unwp', 'CSC', ...
    'asis', 'swapXY', 'swapIm', 'both', 'model found (rot scale tx ty)', 'true model');
fprintf('%s\n', R{:});
fprintf('\nCSC0/unwp = matches / correct matches on the unwarped pair. Send me this table.\n');

function c = ncm(H, a, b)
    Z = H * [a'; ones(1, size(a,1))];
    c = nnz(sqrt(sum(((Z(1:2,:) ./ Z(3,:))' - b).^2, 2)) < 3);
end
function s = desc(A)
    if any(isnan(A(:))), s = sprintf('%-30s', 'none'); return; end
    s = sprintf('%6.1f %5.2f %7.1f %7.1f   ', atan2d(A(2,1), A(1,1)), ...
        sqrt(abs(det(A(1:2,1:2)))), A(1,3), A(2,3));
end
