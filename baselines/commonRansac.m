function r = commonRansac(m1, m2, r)
% COMMONRANSAC  The SAME robust estimator for every method in the comparison
% (affine, 3 px, 2000 trials). Input: putative matches m1 (SAR) and m2 (optical),
% N x 2, [x y], 1-based pixels. Do NOT apply any other filtering before this.
if nargin < 3, r = struct(); end
r.putativePts1 = m1; r.putativePts2 = m2;
r.matchedPts1 = []; r.matchedPts2 = []; r.tform = []; r.success = false;
if size(m1,1) < 4, return; end
try
    [tf, inl] = estimateGeometricTransform2D(m1, m2, 'affine', ...
        'MaxDistance', 3, 'MaxNumTrials', 2000, 'Confidence', 99.9);
    r.matchedPts1 = m1(inl,:); r.matchedPts2 = m2(inl,:);
    r.tform = tf; r.success = nnz(inl) >= 4;
catch
end
end
