function [gamma, orient, M, m, EO] = computeStabilityPhaseCoherence(img, nscale, norient, minWaveLength, mult, sigmaOnf, tauW)
% COMPUTESTABILITYPHASECOHERENCE  Thesis Eq. (3.2) + (3.3).
%
%   gamma(x) = | sum_{(a,b)} w_a w_b e^{i(phi_a - phi_b)} |
%              -----------------------------------------------
%                      sum_{(a,b)} w_a w_b
%
%   over unordered pairs (a,b) of log-Gabor bands, with stability weights
%   (Eq. 3.3):  w_k(x) = exp(-g_k(x)/tauW),  g_k = |grad phi_k| (Sobel).
%
%   Drop-in compatible with computePhaseCongruency:
%       [gamma, orient, M, m, EO] = computeStabilityPhaseCoherence(img, ...)

%% Defaults (same filter bank operating point as the thesis)
if nargin < 2 || isempty(nscale),        nscale = 4;        end
if nargin < 3 || isempty(norient),       norient = 6;       end
if nargin < 4 || isempty(minWaveLength), minWaveLength = 3; end
if nargin < 5 || isempty(mult),          mult = 2.1;        end
if nargin < 6 || isempty(sigmaOnf),      sigmaOnf = 0.55;   end
if nargin < 7 || isempty(tauW),          tauW = 0.30;       end
epsilon = 1e-8;

img = double(img);
[rows, cols] = size(img);

%% Frequency-domain grid (identical to computePhaseCongruency)
[u1, u2] = meshgrid(((1:cols)-(fix(cols/2)+1))/(cols-mod(cols,2)), ...
                    ((1:rows)-(fix(rows/2)+1))/(rows-mod(rows,2)));
radius = sqrt(u1.^2 + u2.^2);  radius(1,1) = 1;
theta  = atan2(-u2, u1);

imagefft = fft2(img);
n_lp = 15; cutOff = 0.5;
lp = 1.0 ./ (1.0 + (radius ./ cutOff).^(2*n_lp));

%% Log-Gabor bank -> EO, per-band phase phi_k and stability weight w_k
EO  = cell(nscale, norient);
PHI = cell(nscale, norient);
W   = cell(nscale, norient);

sx = [-1 0 1; -2 0 2; -1 0 1] / 8;   % Sobel (Eq. 3.3 cites [66])
sy = sx';

for o = 1:norient
    angl = (o-1) * pi / norient;
    ds = sin(theta)*cos(angl) - cos(theta)*sin(angl);
    dc = cos(theta)*cos(angl) + sin(theta)*sin(angl);
    dtheta = abs(atan2(ds, dc));
    thetaSigma = pi / norient / 1.5;
    spread = exp((-dtheta.^2) / (2*thetaSigma^2));

    for s = 1:nscale
        wavelength = minWaveLength * mult^(s-1);
        fo = 1.0 / wavelength;
        logGabor = exp((-(log(radius/fo)).^2) / (2*log(sigmaOnf)^2));
        logGabor(1,1) = 0;
        filt = fftshift(logGabor .* spread .* lp);

        EO{s,o}  = ifft2(imagefft .* filt);
        PHI{s,o} = angle(EO{s,o});

        % Eq. 3.3 - stability weight from phase-gradient magnitude.
        % Gradient of the unit phasor e^{i*phi} is wrap-safe:
        % for |P| = 1, |grad P| equals |grad phi| pointwise.
        P  = exp(1i * PHI{s,o});
        gx = conv2(real(P), sx, 'same') + 1i*conv2(imag(P), sx, 'same');
        gy = conv2(real(P), sy, 'same') + 1i*conv2(imag(P), sy, 'same');
        g  = sqrt(abs(gx).^2 + abs(gy).^2);
        W{s,o} = exp(-g / tauW);
    end
end

%% Eq. 3.2 - numerator/denominator over ALL unordered band pairs
K = nscale * norient;
Z  = cell(K,1); Wf = cell(K,1);
k = 0;
for o = 1:norient
    for s = 1:nscale
        k = k + 1;
        Z{k}  = exp(1i * PHI{s,o});   % unit phasor of band phase
        Wf{k} = W{s,o};
    end
end

Num = complex(zeros(rows, cols));
Den = zeros(rows, cols);
for a = 1:K-1
    Za = Z{a}; Wa = Wf{a};
    for b = a+1:K
        wab = Wa .* Wf{b};
        Num = Num + wab .* (Za .* conj(Z{b}));   % w_a w_b e^{i(phi_a-phi_b)}
        Den = Den + wab;
    end
end
gamma = abs(Num) ./ (Den + epsilon);
gamma = max(0, min(1, gamma));

%% Per-orientation coherence -> moments (M, m) and orientation map.
covx2 = zeros(rows, cols); covy2 = zeros(rows, cols); covxy = zeros(rows, cols);
for o = 1:norient
    NumO = complex(zeros(rows, cols)); DenO = zeros(rows, cols);
    for a = 1:nscale-1
        for b = a+1:nscale
            wab  = W{a,o} .* W{b,o};
            NumO = NumO + wab .* exp(1i*(PHI{a,o} - PHI{b,o}));
            DenO = DenO + wab;
        end
    end
    gammaO = abs(NumO) ./ (DenO + epsilon);

    angl  = (o-1) * pi / norient;
    covx2 = covx2 + gammaO * cos(angl)^2;
    covy2 = covy2 + gammaO * sin(angl)^2;
    covxy = covxy + gammaO * cos(angl) * sin(angl);
end
covx2 = covx2 / norient; covy2 = covy2 / norient; covxy = covxy / norient;
denom = sqrt(covxy.^2 + (covx2 - covy2).^2) + epsilon;
M = (covx2 + covy2 + denom) / 2;
m = (covx2 + covy2 - denom) / 2;
orient = atan2(covxy, covx2 - covy2) / 2;

end