function r = runHOPCWrapper(Is, Io, p)
% HOPC (Ye et al., TGRS 2017), official code and default parameters.
% Requires: addpath(genpath('G:\Comparisons_Pilot_Test\Datasets\All codes\10. HOPC\HOPC-main'))
% HOPC is a template-matching method: it searches +-searchRad px around the SAME
% coordinates, i.e. it assumes approximately pre-aligned (geo-referenced) images.
% Under the synthetic transforms it is therefore expected to fail on many pairs;
% report this as a property of the method (see the paper text), do not tune it.
% The fixed N_s scaling, target checks and ErrorDect threshold tuning are REMOVED.
templateSize = 80; searchRad = getf(p, 'searchRad', 10);
cellsize = 3; orbin = 8; nCells = 3; interval = round(cellsize*nCells*0.5);
A = 255*toGray01(Is); B = 255*toGray01(Io);
[H1, W1] = size(A); [H2, W2] = size(B);
tr = round(templateSize/2); marg = tr + searchRad + 2;
V = harrisValue(A(marg:H1-marg, marg:W1-marg));
[r1, c1] = nonmaxsupptsgrid(V, 3, 0.3, 5, 8);
pts = [r1, c1] + marg - 1;
r = struct('kp1', pts(:,[2 1]), 'kp2', []);
bA = denseBlockHOPC(single(A), cellsize, orbin, nCells);
bB = denseBlockHOPC(single(B), cellsize, orbin, nCells);
m1 = zeros(0,2); m2 = zeros(0,2);
for n = 1:size(pts,1)
    X = pts(n,2); Y = pts(n,1);
    if X < marg+1 || X > W2-marg || Y < marg+1 || Y > H2-marg, continue; end
    dA = single(getDesc(bA, Y, X, tr, interval));
    C = -inf(2*searchRad+1);
    for i = -searchRad:searchRad
        for j = -searchRad:searchRad
            dB = single(getDesc(bB, Y+i, X+j, tr, interval));
            t = corrcoef(dA(:), dB(:)); C(i+searchRad+1, j+searchRad+1) = t(1,2);
        end
    end
    [mx, k] = max(C(:));
    if ~isfinite(mx) || nnz(C == mx) > 1, continue; end
    [ii, jj] = ind2sub(size(C), k);
    m1(end+1,:) = [X, Y];                                   %#ok<AGROW>
    m2(end+1,:) = [X - searchRad + jj - 1, Y - searchRad + ii - 1]; %#ok<AGROW>
end
r = commonRansac(m1, m2, r);
end
function v = getf(p, f, d), if isfield(p,f), v = p.(f); else, v = d; end, end
