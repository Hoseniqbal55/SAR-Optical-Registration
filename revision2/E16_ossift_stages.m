%% E16_ossift_stages.m  -  at which stage does OS-SIFT lose the correct matches?
% =========================================================================
% CSC2.m has NO position prior: it matches descriptors (ratio 0.95), fits an
% affine model with FSC (10 px), then re-matches every keypoint near its
% predicted position (3 nearest, best descriptor) and runs FSC again (3 px).
% Yet a pure 20-px shift breaks it. This script repeats the wrapper's steps on
% 5 pairs, unwarped and shifted, and counts correct matches after each stage:
%   kpS       : SAR keypoints
%   rep       : SAR keypoints that reappear within 2 px after the shift
%   ratio     : matches after the descriptor ratio test / correct ones
%   FSC10     : matches kept by the first FSC / correct ones
%   CSC       : final CSC2 matches / correct ones
% Correct = within 5 px of the true position. About 5 min. Only the printout is needed.
% =========================================================================
clear; clc; restoredefaultpath; rehash toolboxcache; warning('off', 'all');
cd('G:\Revision_Experiments');
addpath(fullfile(pwd, 'functions_E'), fullfile(pwd, 'baselines'));
addpath(genpath('G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main'));
S = load('G:\Comparisons_Pilot_Test\Two deep learning methods\Datasets\GT_Evaluation_E10\PairListOS.mat'); P = S.P;

ks = [1 2 3 8 10];
T = [1 0 20; 0 1 -15; 0 0 1];                     % shift used in E15
L = {}; kp0 = {};
for i = 1:numel(ks)
    k = ks(i);
    Is0 = imread(P(k).sar); Io = imread(P(k).opt); [h, w, ~] = size(Is0);
    for c = 1:2
        if c == 1, A = eye(3); Is = Is0; tag = 'none';
        else, A = T; tag = 'shift';
            Is = imwarp(Is0, affinetform2d(A), 'OutputView', imref2d([h w]), 'FillValues', 0);
        end
        [dS, kpS, dO, kpO] = ossiftFeatures(Is, Io);
        H = inv(A);                                % warped SAR -> optical
        % repeatability of SAR keypoints under the shift
        if c == 1, kp0{i} = kpS; rep = NaN;
        else
            back = (H * [kpS'; ones(1, size(kpS,1))])'; back = back(:,1:2);
            rep = nnz(min(pdist2(back, kp0{i}), [], 2) < 2);
        end
        % stage 1: ratio test exactly as in CSC2
        M = zeros(1, size(dS,1)); dOt = dO';
        for q = 1:size(dS,1)
            [v, ix] = sort(acos(dS(q,:) * dOt));
            if v(1) < 0.95 * v(2), M(q) = ix(1); end
        end
        [~, p1, p2] = find(M);
        a = kpS(p1,:); b = kpO(p2,:);
        % stage 2: FSC 10 px
        nF = 0; cF = 0;
        try
            [~, ~, c1, c2] = FSC([a p2'], [b p2'], 'affine', 10);
            nF = size(c1,1); cF = ncorr(H, c1(:,1:2), c2(:,1:2));
        catch
        end
        % stage 3: full CSC2
        nC = 0; cC = 0;
        try
            imS = im2uint8(toGray01(Is)); imO = im2uint8(toGray01(Io));
            [~, ~, f1, f2] = CSC2(imS, imO, dS, kpS, dO, kpO); close all force;
            nC = size(f1,1); cC = ncorr(H, f1(:,1:2), f2(:,1:2));
        catch
            close all force;
        end
        nrm = max(abs(vecnorm(dS, 2, 2) - 1));
        L{end+1} = sprintf('%-7s %-6s %6d %6s %6d/%-5d %5d/%-4d %5d/%-4d %8.3f', P(k).name, tag, ...
            size(kpS,1), num2str(rep), size(a,1), ncorr(H, a, b), nF, cF, nC, cC, nrm); %#ok<SAGROW>
        clc; fprintf('pair %d of %d done\n', i, numel(ks));
    end
end
clc;
fprintf('%-7s %-6s %6s %6s %12s %10s %10s %8s\n', 'pair', 'case', 'kpS', 'rep', 'ratio', 'FSC10', 'CSC', '|d|-1');
fprintf('%s\n', L{:});
fprintf('\nSend me this table.\n');

function c = ncorr(H, a, b)
    if isempty(a), c = 0; return; end
    Z = H * [a'; ones(1, size(a,1))];
    c = nnz(sqrt(sum(((Z(1:2,:) ./ Z(3,:))' - b).^2, 2)) < 5);
end

function [dS, kpS, dO, kpO] = ossiftFeatures(Is, Io)
% identical to runOSSIFTWrapper up to the descriptors
ims = toGray01(Is); imo = toGray01(Io); [h, w] = size(ims);
p.sigma = 2; p.ratio = 2^(1/3); p.d = 0.04; p.d_SH = 1e-6;
if max(h,w) <= 256, p.Mmax = 6; p.maxk = 5000; else, p.Mmax = 8; p.maxk = 6000; end
ims = log(ims + 0.001); ims = (ims - min(ims(:))) / (max(ims(:)) - min(ims(:)) + eps);
ims = imgaussfilt(ims, 0.5); ims = adapthisteq(ims, 'ClipLimit', 0.02, 'Distribution', 'rayleigh') + 0.001;
imo = imadjust(imo, stretchlim(imo, [0.01 0.99])) + 0.001;
[ho, go, ao] = build_scale_opt(imo, p.sigma, p.Mmax, p.ratio, p.d);
[hs, gs, as] = build_scale_sar(ims, p.sigma, p.Mmax, p.ratio, p.d);
ko = find_scale_extreme(ho, p.d_SH, p.sigma, p.ratio, go, ao);
ks = find_scale_extreme(hs, p.d_SH, p.sigma, p.ratio, gs, as);
ko = topk(ko, p.maxk); ks = topk(ks, p.maxk);
[dO, lO] = calc_descriptors_parallel(go, ao, ko);
[dS, lS] = calc_descriptors_parallel(gs, as, ks);
kpO = lO(:,1:2); kpS = lS(:,1:2);
end
function k = topk(k, n)
if size(k,1) > n, [~, i] = sort(k(:,6), 'descend'); k = k(i(1:n),:); end
end
