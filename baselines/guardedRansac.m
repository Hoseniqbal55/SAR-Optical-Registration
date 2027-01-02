function r = guardedRansac(m1, m2, r)
% GUARDEDRANSAC  The guarded one-to-one rough consensus of the proposed method (Stage 2:
% similarity, 8 px, 20000 trials, scale 0.5-2) followed by the common affine RANSAC (3 px,
% 2000 trials) on its inliers. It lets every baseline use the SAME strong estimator as the
% proposed method, so that the comparison is not decided by the estimator.
% Input/output as commonRansac: m1 (SAR), m2 (optical), N x 2 [x y], 1-based pixels.
if nargin < 3, r = struct(); end
r.putativePts1 = m1; r.putativePts2 = m2;
r.matchedPts1 = []; r.matchedPts2 = []; r.tform = []; r.success = false;
if size(m1,1) < 6, return; end
m1 = double(m1); m2 = double(m2);
[tf, inl] = guardedSimilarity(m1, m2, 8, 20000, [0.5 2]);
if isempty(tf), return; end
p = m1(inl,:); q = m2(inl,:);
try
    [tA, in2] = estimateGeometricTransform2D(p, q, 'affine', 'MaxDistance', 3, 'MaxNumTrials', 2000, 'Confidence', 99.9);
    if nnz(in2) >= 4
        r.matchedPts1 = p(in2,:); r.matchedPts2 = q(in2,:); r.tform = tA; r.success = true;
    end
catch
end
end

function [tf, inl] = guardedSimilarity(p, q, thr, trials, sRange)
% identical to guardedSimilarityRansac in phaseCoherenceRegistrationE11.m
n = size(p,1); tf = []; inl = false(n,1);
if n < 3, return; end
kS = round(p(:,1)*10) * 1e6 + round(p(:,2)*10);
kO = round(q(:,1)*10) * 1e6 + round(q(:,2)*10);
P = p'; Q = q'; best = 0; bestM = [];
for t = 1:trials
    ij = randperm(n, 2); i = ij(1); j = ij(2);
    dp = p(j,:) - p(i,:); dq = q(j,:) - q(i,:);
    np_ = hypot(dp(1), dp(2)); nq_ = hypot(dq(1), dq(2));
    if np_ < 5 || nq_ < 5, continue; end
    sc = nq_ / np_; if sc < sRange(1) || sc > sRange(2), continue; end
    a = atan2(dq(2), dq(1)) - atan2(dp(2), dp(1));
    R = sc * [cos(a) -sin(a); sin(a) cos(a)];
    tt = q(i,:)' - R * p(i,:)';
    m = sum((R*P + tt - Q).^2, 1)' < thr^2;
    c = nnz(m);
    if c <= best, continue; end
    c = min(numel(unique(kS(m))), numel(unique(kO(m))));
    if c > best, best = c; bestM = m; end
end
if best < 6, return; end
for it = 1:2
    idx = find(bestM);
    if numel(idx) < 3, tf = []; return; end
    if it == 1
        e0 = zeros(numel(idx),1);
    else
        e0 = sqrt(sum((transformPointsForward(tf, p(idx,:)) - q(idx,:)).^2, 2));
    end
    [~, o] = sort(e0); idx = idx(o);
    [~, f1] = unique(kS(idx), 'stable'); idx = idx(f1);
    [~, f2] = unique(kO(idx), 'stable'); idx = idx(f2);
    if numel(idx) < 3, tf = []; return; end
    try
        tf = fitgeotform2d(p(idx,:), q(idx,:), 'similarity');
    catch
        tf = []; return;
    end
    sc = hypot(tf.A(1,1), tf.A(2,1));
    if sc < sRange(1) || sc > sRange(2), tf = []; return; end
    e = sqrt(sum((transformPointsForward(tf, p) - q).^2, 2));
    bestM = e < thr;
end
idx = find(bestM); [~, o] = sort(e(idx)); idx = idx(o);
[~, f1] = unique(kS(idx), 'stable'); idx = idx(f1);
[~, f2] = unique(kO(idx), 'stable'); idx = idx(f2);
inl(idx) = true;
if nnz(inl) < 6, tf = []; inl = false(n,1); end
end
