function r = runOSSIFTWrapper(Is, Io, ~)
% OS-SIFT (Xiang et al., TGRS 2018), official code.
% Requires: addpath(genpath('G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main'))
% Feature extraction and matching (CSC2) as in the official code / your batch script.
% CMR clamping is REMOVED; the final model comes from commonRansac like all methods.
ims = toGray01(Is); imo = toGray01(Io);
[h, w] = size(ims);
P.sigma = 2; P.ratio = 2^(1/3); P.d = 0.04; P.d_SH = 1e-6; P.ratio_test = 0.95;
if max(h,w) <= 256, P.Mmax = 6; P.maxk = 5000; else, P.Mmax = 8; P.maxk = 6000; end
ims = prepSar(ims); imo = prepOpt(imo);
[ho, go, ao] = build_scale_opt(imo, P.sigma, P.Mmax, P.ratio, P.d);
[hs, gs, as] = build_scale_sar(ims, P.sigma, P.Mmax, P.ratio, P.d);
ko = find_scale_extreme(ho, P.d_SH, P.sigma, P.ratio, go, ao);
ks = find_scale_extreme(hs, P.d_SH, P.sigma, P.ratio, gs, as);
ko = topk(ko, P.maxk); ks = topk(ks, P.maxk);
r = struct('kp1', [], 'kp2', []);
if isempty(ko) || isempty(ks), r = commonRansac([], [], r); return; end
[dO, lO] = calc_descriptors_parallel(go, ao, ko);
[dS, lS] = calc_descriptors_parallel(gs, as, ks);
kpO = lO(:,1:2); kpS = lS(:,1:2);
r.kp1 = kpS; r.kp2 = kpO;
% OS-SIFT's own matching stage (CSC2, as in the official code and your batch
% script). Plain nearest-neighbour matching of OS-SIFT descriptors is NOT how the
% method matches and gives almost only wrong matches (tested: 2 of 285 correct).
imS = im2uint8(toGray01(Is)); imO = im2uint8(toGray01(Io));
m1 = []; m2 = [];
try
    [~, ~, mO, mS] = CSC2(imS, imO, dS, kpS, dO, kpO);
    close all force;
    if ~isempty(mS), m1 = mS(:,1:2); m2 = mO(:,1:2); end
catch
    close all force;
end
r = commonRansac(m1, m2, r);
end
function k = topk(k, n)
if size(k,1) > n, [~, i] = sort(k(:,6), 'descend'); k = k(i(1:n),:); end
end
function img = prepSar(img)
img = log(img + 0.001); img = (img - min(img(:))) / (max(img(:)) - min(img(:)) + eps);
img = imgaussfilt(img, 0.5); img = adapthisteq(img, 'ClipLimit', 0.02, 'Distribution', 'rayleigh') + 0.001;
end
function img = prepOpt(img)
img = imadjust(img, stretchlim(img, [0.01 0.99])) + 0.001;
end
