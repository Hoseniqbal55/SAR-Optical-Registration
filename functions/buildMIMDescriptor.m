function [descriptors, MIM] = buildMIMDescriptor(EO, keypoints, params)
% BUILDMIMDESCRIPTOR Build Maximum Index Map descriptors for keypoints
%
% Based on RIFT (Radiation-Invariant Feature Transform) methodology.
% MIM encodes the orientation with maximum response at each pixel.
%
% FIXED: All array indices guaranteed to be positive integers

%% Default parameters
if nargin < 3, params = struct(); end

patchRadius = getParam(params, 'patchRadius', 48);
numRings = getParam(params, 'numRings', 6);
numSectors = getParam(params, 'numSectors', 6);

[nscale, norient] = size(EO);
if isempty(EO) || nscale == 0 || norient == 0
    descriptors = [];
    MIM = [];
    return;
end

[rows, cols] = size(EO{1,1});

%% Step 1: Build Maximum Index Map (MIM)
sumMag = zeros(rows, cols, norient);
for o = 1:norient
    for s = 1:nscale
        sumMag(:,:,o) = sumMag(:,:,o) + abs(EO{s,o});
    end
end

% Find orientation with maximum response
[~, MIM] = max(sumMag, [], 3);

%% Step 2: Extract descriptors
numKps = size(keypoints, 1);
descDim = numRings * numSectors * norient;
descriptors = zeros(numKps, descDim);

% Log-polar grid parameters
ringRadii = linspace(4, patchRadius, numRings);
sectorAngles = linspace(-pi, pi, numSectors + 1);

for k = 1:numKps
    % CRITICAL: Ensure integer coordinates
    cx = round(keypoints(k, 1));
    cy = round(keypoints(k, 2));
    
    % Ensure cx, cy are valid integers
    cx = max(1, min(cols, cx));
    cy = max(1, min(rows, cy));
    
    descIdx = 1;
    
    for r = 1:numRings
        rOuter = ringRadii(r);
        if r == 1
            rInner = 0;
        else
            rInner = ringRadii(r-1);
        end
        
        for s = 1:numSectors
            angleStart = sectorAngles(s);
            angleEnd = sectorAngles(s+1);
            
            % Collect pixels in this ring-sector
            hist_bin = zeros(1, norient);
            pixelCount = 0;
            
            % CRITICAL: Ensure loop bounds are integers
            rOuterInt = round(rOuter);
            
            % Sample points in this sector
            for dy = -rOuterInt:rOuterInt
                for dx = -rOuterInt:rOuterInt
                    % CRITICAL: Calculate pixel coordinates as integers
                    px = cx + dx;
                    py = cy + dy;
                    
                    % Check bounds - MUST be positive integers
                    if px < 1 || px > cols || py < 1 || py > rows
                        continue;
                    end
                    
                    % Ensure px, py are integers (defensive)
                    px = round(px);
                    py = round(py);
                    
                    % Check if in ring
                    dist = sqrt(double(dx)^2 + double(dy)^2);
                    if dist < rInner || dist > rOuter
                        continue;
                    end
                    
                    % Check if in sector
                    angle = atan2(double(dy), double(dx));
                    if angleEnd > angleStart
                        inSector = (angle >= angleStart) && (angle < angleEnd);
                    else
                        inSector = (angle >= angleStart) || (angle < angleEnd);
                    end
                    
                    if ~inSector
                        continue;
                    end
                    
                    % Get MIM value at this pixel - CRITICAL: ensure valid index
                    mimVal = MIM(py, px);
                    
                    % Validate mimVal is in range [1, norient]
                    if mimVal >= 1 && mimVal <= norient
                        hist_bin(mimVal) = hist_bin(mimVal) + 1;
                        pixelCount = pixelCount + 1;
                    end
                end
            end
            
            % Normalize histogram
            if pixelCount > 0
                hist_bin = hist_bin / pixelCount;
            else
                hist_bin = ones(1, norient) / norient;
            end
            
            descriptors(k, descIdx:descIdx+norient-1) = hist_bin;
            descIdx = descIdx + norient;
        end
    end
end

%% Normalize descriptors (SIFT-style)
% L2 normalize
norms = sqrt(sum(descriptors.^2, 2));
norms(norms < 1e-10) = 1;
descriptors = descriptors ./ norms;

% Clip large values
descriptors(descriptors > 0.2) = 0.2;

% Re-normalize
norms = sqrt(sum(descriptors.^2, 2));
norms(norms < 1e-10) = 1;
descriptors = descriptors ./ norms;

end

function val = getParam(params, field, default)
    if isfield(params, field)
        val = params.(field);
    else
        val = default;
    end
end