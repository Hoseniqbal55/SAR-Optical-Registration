function r = runRIFTWrapper(Is, Io, p)
% RIFT (Li et al., TIP 2019), official code, default parameters.
% Requires: addpath(genpath('G:\Comparisons_Pilot_Test\1.RIFT\RIFT-multimodal-image-matching-main'))
% Putative matches = single nearest-neighbour matching (as in the official demo);
% the multi-stage matching, CMR clamping and FSC of the old batch script are REMOVED.
patch = getf(p, 'patch_size', 96);
im1 = repmat(im2uint8(toGray01(Is)), [1 1 3]);
im2 = repmat(im2uint8(toGray01(Io)), [1 1 3]);
[d1, d2] = RIFT_no_rotation_invariance(im1, im2, 4, 6, patch);
idx = matchFeatures(d1.des, d2.des, 'MaxRatio', 1, 'MatchThreshold', 100, 'Unique', true);
r = struct('kp1', d1.kps(:,1:2), 'kp2', d2.kps(:,1:2));
r = commonRansac(d1.kps(idx(:,1),1:2), d2.kps(idx(:,2),1:2), r);
end
function v = getf(p, f, d), if isfield(p,f), v = p.(f); else, v = d; end, end
