function score = crossModalCoherence(EOs, EOo, p1, p2, L, h)
% CROSSMODALCOHERENCE  Two-signal phase coherence between a SAR and an optical
% image for a set of correspondences (Lancaster et al.: coherence = magnitude of
% the averaged unit phasor of the phase difference over a set of sampling points).
%
%   For correspondence i (p1(i,:) in SAR, p2(i,:) in optical) and log-Gabor band k:
%       C_ik = | mean_u exp( 1i*( phi^SAR_k(p1_i + u) - phi^OPT_k(p2_i + L*u) ) ) |
%   over the (2h+1)^2 window offsets u (the sampling points). L is the linear part
%   of the current (rough) model, so the optical window follows the local geometry.
%   score(i) = mean_k C_ik  (bands that leave the image are ignored).
%   A constant phase offset between the modalities (including the pi shift of an
%   intensity reversal) leaves C unchanged; a correct match gives a constant phase
%   difference over the window (C -> 1), a wrong one a random difference (C -> 0).
%
%   EOs, EOo : cell arrays of complex log-Gabor responses (same filter bank)
%   p1, p2   : n x 2 [x y] positions,  L : 2 x 2,  h : window half size
if isempty(p1), score = zeros(0,1); return; end
[gx, gy] = meshgrid(-h:h, -h:h); U = [gx(:) gy(:)]';
V = L * U; N = size(U, 2); n = size(p1, 1);
XS = p1(:,1) + U(1,:); YS = p1(:,2) + U(2,:);
XO = p2(:,1) + V(1,:); YO = p2(:,2) + V(2,:);
K = numel(EOs); C = nan(n, K);
for k = 1:K
    zs = interp2(real(EOs{k}), XS, YS, 'linear', NaN) + 1i*interp2(imag(EOs{k}), XS, YS, 'linear', NaN);
    zo = interp2(real(EOo{k}), XO, YO, 'linear', NaN) + 1i*interp2(imag(EOo{k}), XO, YO, 'linear', NaN);
    d  = (zs ./ (abs(zs) + eps)) .* conj(zo ./ (abs(zo) + eps));
    valid = ~isnan(d); d(~valid) = 0; nv = sum(valid, 2);
    C(:,k) = abs(sum(d, 2)) ./ max(nv, 1);
    C(nv < N/2, k) = NaN;
end
score = mean(C, 2, 'omitnan');
score(isnan(score)) = 0;
end
