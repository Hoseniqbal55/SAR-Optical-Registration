function [S, D] = fineSimilarity(mode, p, q0, L, h, R, Is, Io, PCs, PCo, EOs, EOo)
% FINESIMILARITY  Similarity between a SAR window at p and the optical window at
% q0 + d, for every integer shift d in [-R, R]^2 (E9 / E11).
%   The optical window is warped by the 2 x 2 linear map L. Windows: (2h+1)^2 points.
%   S : n x (2R+1)^2 scores,   D : (2R+1)^2 x 2 shifts [dx dy] (column-major grid).
%   mode
%     'cmpc'   : cross-modal phase coherence, mean over the given log-Gabor bands of
%                | 1/N sum_u exp(i(phi_s(p+u) - phi_o(q+Lu))) |
%     'swcmpc' : stability-weighted cross-modal phase coherence: each sample is weighted
%                by w_s(p+u) * w_o(q+Lu), with w = exp(-|grad phi| / 0.30) (Eq. 2 of the
%                paper), i.e. | sum w_s w_o e^{i dphi} | / sum w_s w_o, mean over bands
%     'ncc'    : normalised cross-correlation of the intensities
%     'pc'     : normalised cross-correlation of the phase-congruency maps
n = size(p,1);
[gx, gy] = meshgrid(-h:h, -h:h); U = [gx(:) gy(:)]'; V = L * U;
XS = p(:,1) + U(1,:); YS = p(:,2) + U(2,:);
XO = q0(:,1) + V(1,:); YO = q0(:,2) + V(2,:);
[dxg, dyg] = meshgrid(-R:R, -R:R); D = [dxg(:) dyg(:)];
S = -inf(n, size(D,1));
switch mode
    case {'cmpc', 'swcmpc'}
        sw = strcmp(mode, 'swcmpc');
        K = numel(EOs); A = cell(K,1); WS = cell(K,1); WO = cell(K,1);
        for k = 1:K
            z = interp2(real(EOs{k}), XS, YS, 'linear', 0) + 1i*interp2(imag(EOs{k}), XS, YS, 'linear', 0);
            A{k} = z ./ (abs(z) + eps);
            if sw
                WS{k} = interp2(stabilityWeight(EOs{k}), XS, YS, 'linear', 0);
                A{k} = A{k} .* WS{k};
                WO{k} = stabilityWeight(EOo{k});
            end
        end
        for j = 1:size(D,1)
            c = zeros(n,1);
            for k = 1:K
                xo = XO + D(j,1); yo = YO + D(j,2);
                z = interp2(real(EOo{k}), xo, yo, 'linear', 0) + 1i*interp2(imag(EOo{k}), xo, yo, 'linear', 0);
                u = conj(z ./ (abs(z) + eps));
                if sw
                    wo = interp2(WO{k}, xo, yo, 'linear', 0);
                    c = c + abs(sum(A{k} .* u .* wo, 2)) ./ (sum(WS{k} .* wo, 2) + eps);
                else
                    c = c + abs(mean(A{k} .* u, 2));
                end
            end
            S(:,j) = c / K;
        end
    case {'ncc', 'pc'}
        if strcmp(mode, 'ncc'), Ms = Is; Mo = Io; else, Ms = PCs; Mo = PCo; end
        a = interp2(Ms, XS, YS, 'linear', 0); a = a - mean(a,2); a = a ./ (sqrt(sum(a.^2,2)) + eps);
        for j = 1:size(D,1)
            b = interp2(Mo, XO + D(j,1), YO + D(j,2), 'linear', 0);
            b = b - mean(b,2); b = b ./ (sqrt(sum(b.^2,2)) + eps);
            S(:,j) = sum(a .* b, 2);
        end
    otherwise
        error('unknown similarity %s', mode);
end
end

function W = stabilityWeight(E)
    % Eq. 2: w = exp(-|grad phi| / tauW), wrap-safe via the unit phasor (as in
    % computeStabilityPhaseCoherence)
    P = E ./ (abs(E) + eps);
    sx = [-1 0 1; -2 0 2; -1 0 1] / 8; sy = sx';
    gx = conv2(real(P), sx, 'same') + 1i*conv2(imag(P), sx, 'same');
    gy = conv2(real(P), sy, 'same') + 1i*conv2(imag(P), sy, 'same');
    W = exp(-sqrt(abs(gx).^2 + abs(gy).^2) / 0.30);
end
