function [PC, orient, M, m, EO] = computePhaseCongruency(img, nscale, norient, minWaveLength, mult, sigmaOnf)
% COMPUTEPHASECONGRUENCY Compute Phase Congruency features for SAR-optical registration
%
% This is a SELF-CONTAINED implementation - no external toolbox required!
%
% Usage:
%   [PC, orient, M, m, EO] = computePhaseCongruency(img)
%   [PC, orient, M, m, EO] = computePhaseCongruency(img, nscale, norient, minWaveLength, mult, sigmaOnf)
%
% Inputs:
%   img          - Grayscale image (uint8 or double)
%   nscale       - Number of wavelet scales (default: 4)
%   norient      - Number of orientations (default: 6)  
%   minWaveLength- Wavelength of smallest filter (default: 3)
%   mult         - Scaling factor between filters (default: 2.1)
%   sigmaOnf     - Bandwidth parameter (default: 0.55)
%
% Outputs:
%   PC           - Phase congruency map (0-1 normalized)
%   orient       - Orientation image (radians)
%   M            - Maximum moment of PC (edge features)
%   m            - Minimum moment of PC (corner features)
%   EO           - Complex filter responses {nscale x norient}
%
% Author: Based on Peter Kovesi's algorithm
% Modified for SAR-optical registration

%% Default parameters (optimized for SAR-optical)
if nargin < 2 || isempty(nscale),       nscale = 4;         end
if nargin < 3 || isempty(norient),      norient = 6;        end
if nargin < 4 || isempty(minWaveLength), minWaveLength = 3; end
if nargin < 5 || isempty(mult),         mult = 2.1;         end
if nargin < 6 || isempty(sigmaOnf),     sigmaOnf = 0.55;    end

% Additional parameters
k = 2.0;              % Noise compensation factor
cutOff = 0.5;         % Frequency spread cutoff
g = 10;               % Gain for sigmoid weighting
noiseMethod = -1;     % Use median estimate
epsilon = 0.0001;     % Small constant

%% Prepare image
img = double(img);
[rows, cols] = size(img);

%% Create frequency coordinate matrices
% Frequency values from -0.5 to 0.5
[u1, u2] = meshgrid(([1:cols]-(fix(cols/2)+1))/(cols-mod(cols,2)), ...
                    ([1:rows]-(fix(rows/2)+1))/(rows-mod(rows,2)));

% Polar coordinates in frequency space
radius = sqrt(u1.^2 + u2.^2);
radius(1,1) = 1; % Avoid log(0) at DC
theta = atan2(-u2, u1);

%% Compute FFT of image
imagefft = fft2(img);

%% Create low-pass filter
% Butterworth low-pass filter to avoid aliasing
n_lp = 15;  % Order of filter
lp = 1.0 ./ (1.0 + (radius ./ cutOff).^(2*n_lp));

%% Initialize output arrays
EO = cell(nscale, norient);
PC = cell(norient, 1);
covx2 = zeros(rows, cols);
covy2 = zeros(rows, cols);
covxy = zeros(rows, cols);

% For noise estimation
EnergyAll = zeros(rows, cols);
AnAll = zeros(rows, cols);

%% Build Log-Gabor filters and process each orientation
for o = 1:norient
    % Orientation angle
    angl = (o-1) * pi / norient;
    
    % Compute angular spread function
    ds = sin(theta) * cos(angl) - cos(theta) * sin(angl);
    dc = cos(theta) * cos(angl) + sin(theta) * sin(angl);
    dtheta = abs(atan2(ds, dc));
    
    % Angular Gaussian spread
    thetaSigma = pi / norient / 1.5;
    spread = exp((-dtheta.^2) / (2 * thetaSigma^2));
    
    % Initialize accumulators for this orientation
    sumE_ThisOrient = zeros(rows, cols);
    sumO_ThisOrient = zeros(rows, cols);
    sumAn_ThisOrient = zeros(rows, cols);
    maxAn = zeros(rows, cols);
    
    %% Process each scale
    for s = 1:nscale
        % Center frequency of this scale
        wavelength = minWaveLength * mult^(s-1);
        fo = 1.0 / wavelength;
        
        % Log-Gabor transfer function (radial component)
        logGabor = exp((-(log(radius/fo)).^2) / (2 * log(sigmaOnf)^2));
        logGabor(1,1) = 0;  % Set DC to zero
        
        % Apply low-pass filter and angular spread
        filter = logGabor .* spread .* lp;
        filter = fftshift(filter);
        
        % Convolve image with even and odd filters
        EO{s,o} = ifft2(imagefft .* filter);
        
        % Amplitude of response
        An = abs(EO{s,o});
        
        % Accumulate filter response
        sumAn_ThisOrient = sumAn_ThisOrient + An;
        sumE_ThisOrient = sumE_ThisOrient + real(EO{s,o});
        sumO_ThisOrient = sumO_ThisOrient + imag(EO{s,o});
        
        % Record maximum amplitude
        maxAn = max(maxAn, An);
        
        % For noise estimation
        if s == 1
            if noiseMethod == -1
                % Use median of finest scale response
                tau = median(An(:)) / sqrt(log(4));
            else
                tau = noiseMethod;
            end
        end
    end
    
    %% Compute phase congruency for this orientation
    
    % Energy = sqrt(sumE^2 + sumO^2)
    XEnergy = sqrt(sumE_ThisOrient.^2 + sumO_ThisOrient.^2) + epsilon;
    
    % Mean filter response vectors
    MeanE = sumE_ThisOrient ./ XEnergy;
    MeanO = sumO_ThisOrient ./ XEnergy;
    
    % Project each scale response onto mean direction
    for s = 1:nscale
        E = real(EO{s,o});
        O = imag(EO{s,o});
        EnergyAll = EnergyAll + E .* MeanE + O .* MeanO - abs(E .* MeanO - O .* MeanE);
    end
    
    % Noise threshold
    totalTau = tau * (1 - (1/mult)^nscale) / (1 - (1/mult));
    EstNoiseEnergy = totalTau * sqrt(pi/2);
    T = EstNoiseEnergy * k;
    
    % Width of filter response
    width = sumAn_ThisOrient ./ (maxAn + epsilon);
    weight = 1.0 ./ (1 + exp((cutOff - width) * g));
    
    % Phase congruency for this orientation
    Energy_ThisOrient = sqrt(sumE_ThisOrient.^2 + sumO_ThisOrient.^2);
    PC{o} = weight .* max(Energy_ThisOrient - T, 0) ./ (sumAn_ThisOrient + epsilon);
    
    % Accumulate covariance data for orientation estimation
    pcSum = sum(PC{o}(:));
    covx2 = covx2 + PC{o} * cos(angl)^2;
    covy2 = covy2 + PC{o} * sin(angl)^2;
    covxy = covxy + PC{o} * cos(angl) * sin(angl);
    
    AnAll = AnAll + sumAn_ThisOrient;
end

%% Combine PC across orientations
PC_combined = zeros(rows, cols);
for o = 1:norient
    PC_combined = PC_combined + PC{o};
end
PC = PC_combined;

%% Edge and corner measures (principal axis of covariance)
% Maximum moment (M) - edges
% Minimum moment (m) - corners
covx2 = covx2 / norient;
covy2 = covy2 / norient;
covxy = covxy / norient;

denom = sqrt(covxy.^2 + (covx2-covy2).^2) + epsilon;
M = (covx2 + covy2 + denom) / 2;  % Maximum moment (edges)
m = (covx2 + covy2 - denom) / 2;  % Minimum moment (corners)

%% Orientation
orient = atan2(covxy, covx2 - covy2) / 2;

end