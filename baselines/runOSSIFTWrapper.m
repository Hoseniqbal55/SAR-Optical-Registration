function r = runOSSIFTWrapper(Is, Io, ~)
% OS-SIFT (Xiang et al., TGRS 2018), official code.   CORRECTED VERSION (E26, 28 Dec 2026)
% Requires: addpath(genpath('G:\Comparisons_Pilot_Test\Datasets\All codes\2.OS-SIFT\OS-SIFT-main'))
%
% CORRECTION. CSC2(im1,im2,des1,loc1,des2,loc2) returns [model, rmse, cf1, cf2], where cf1 are
% points of im1 and cf2 are points of im2. The call below passes SAR as im1 and optical as im2,
% so the 3rd output holds the SAR points and the 4th the optical points. The earlier wrapper
% (and the original batch script) read them the other way round, so the estimated transformation
% mapped optical -> SAR while the ground truth maps SAR -> optical.
%
% Also returned: ratioPts1/ratioPts2 = matches after the 0.95 ratio test of CSC2, before its
% own outlier removal (used in E26 to compare the estimators on equal terms).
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
r = struct('kp1', [], 'kp2', [], 'ratioPts1', [], 'ratioPts2', []);
if isempty(ko) || isempty(ks), r = commonRansac([], [], r); return; end
[dO, lO] = calc_descriptors_parallel(go, ao, ko);
[dS, lS] = calc_descriptors_parallel(gs, as, ks);
kpO = lO(:,1:2); kpS = lS(:,1:2);
r.kp1 = kpS; r.kp2 = kpO;
[i1, i2] = ratioMatches(dS, dO, P.ratio_test);
r.ratioPts1 = kpS(i1,:); r.ratioPts2 = kpO(i2,:);
imS = im2uint8(toGray01(Is)); imO = im2uint8(toGray01(Io));
m1 = []; m2 = [];
try
    [~, ~, mS, mO] = CSC2(imS, imO, dS, kpS, dO, kpO);     % <-- corrected order: SAR first, optical second
    close all force;
    if ~isempty(mS), m1 = mS(:,1:2); m2 = mO(:,1:2); end
catch
    close all force;
end
r = commonRansac(m1, m2, r);
end
function [i1, i2] = ratioMatches(d1, d2, ratio)
% same criterion as in CSC2: angle to the nearest descriptor < ratio * angle to the second
i1 = zeros(0,1); i2 = zeros(0,1); d2t = d2';
for a = 1:500:size(d1,1)
    q = a:min(a+499, size(d1,1));
    ang = real(acos(min(1, max(-1, d1(q,:) * d2t))));
    [v, ix] = sort(ang, 2);
    ok = v(:,1) < ratio * v(:,2);
    q = q(:); i1 = [i1; q(ok)]; i2 = [i2; ix(ok,1)]; %#ok<AGROW>
end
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
