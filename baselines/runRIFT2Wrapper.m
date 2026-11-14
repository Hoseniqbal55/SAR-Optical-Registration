function r = runRIFT2Wrapper(Is, Io, p)
% RIFT2 (Li et al., TGRS 2023), official code, rotation invariance ON.
% Requires: addpath(genpath('G:\Comparisons_Pilot_Test\2.RIFT2\RIFT2-multimodal-matching-rotation-master'))
% The multi-stage FSC, RMSE trimming and CMR clamping of the old script are REMOVED.
patch = getf(p, 'patch_size', 96);  npt = getf(p, 'npt', 5000);
im1 = repmat(im2uint8(toGray01(Is)), [1 1 3]);
im2 = repmat(im2uint8(toGray01(Io)), [1 1 3]);
[key1, m1, eo1] = FeatureDetection(im1, 4, 6, npt);
[key2, m2, eo2] = FeatureDetection(im2, 4, 6, npt);
k1 = kptsOrientation(key1, m1, 1, patch);
k2 = kptsOrientation(key2, m2, 1, patch);
des1 = FeatureDescribe(im1, eo1, k1, patch, 6, 6);
des2 = FeatureDescribe(im2, eo2, k2, patch, 6, 6);
kp1 = k1(1:2,:)'; kp2 = k2(1:2,:)';
idx = matchFeatures(des1', des2', 'MaxRatio', 1, 'MatchThreshold', 100, 'Unique', true);
r = struct('kp1', kp1, 'kp2', kp2);
r = commonRansac(kp1(idx(:,1),:), kp2(idx(:,2),:), r);
end
function v = getf(p, f, d), if isfield(p,f), v = p.(f); else, v = d; end, end
