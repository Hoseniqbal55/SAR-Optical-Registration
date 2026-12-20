function [S, D] = fineSimilarity2(mode, p, q0, L, h, R, Is, Io, PCs, PCo, EOs, EOo)
% FINESIMILARITY2  = fineSimilarity (E9/E11) + two criteria for the E22 comparison:
%   'absncc' : |NCC| of the intensities (the sign, i.e. the polarity, is ignored)
%   'mi'     : mutual information of the intensities, 16 x 16 joint histogram of the
%              (2h+1)^2 window samples (intensities after CLAHE, in [0, 1])
% All other modes are passed to fineSimilarity unchanged.
switch mode
    case {'absncc', 'mi'}
    otherwise
        [S, D] = fineSimilarity(mode, p, q0, L, h, R, Is, Io, PCs, PCo, EOs, EOo); return;
end
n = size(p,1);
[gx, gy] = meshgrid(-h:h, -h:h); U = [gx(:) gy(:)]'; V = L * U; N = size(U,2);
XS = p(:,1) + U(1,:); YS = p(:,2) + U(2,:);
XO = q0(:,1) + V(1,:); YO = q0(:,2) + V(2,:);
[dxg, dyg] = meshgrid(-R:R, -R:R); D = [dxg(:) dyg(:)];
S = -inf(n, size(D,1));
a = interp2(Is, XS, YS, 'linear', 0);
switch mode
    case 'absncc'
        a = a - mean(a,2); a = a ./ (sqrt(sum(a.^2,2)) + eps);
        for j = 1:size(D,1)
            b = interp2(Io, XO + D(j,1), YO + D(j,2), 'linear', 0);
            b = b - mean(b,2); b = b ./ (sqrt(sum(b.^2,2)) + eps);
            S(:,j) = abs(sum(a .* b, 2));
        end
    case 'mi'
        nb = 16;
        qa = min(floor(max(a,0) * nb), nb-1);                 % bin of each SAR sample, 0..15
        rowId = repmat((1:n)', 1, N);
        for j = 1:size(D,1)
            b = interp2(Io, XO + D(j,1), YO + D(j,2), 'linear', 0);
            qb = min(floor(max(b,0) * nb), nb-1);
            H = accumarray([rowId(:), qa(:)*nb + qb(:) + 1], 1, [n, nb*nb]) / N;   % joint pmf per window
            P = reshape(H, n, nb, nb);                          % P(i, a+1, b+1)
            Pa = sum(P, 3); Pb = sum(P, 2);
            T = P .* log((P + eps) ./ (Pa .* Pb + eps));
            S(:,j) = sum(sum(T, 3), 2);
        end
end
end
