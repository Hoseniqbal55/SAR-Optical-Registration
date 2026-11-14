function [descriptors, graphInfo] = extractSpectralDescriptor(EO, keypoints, PC, params)
% EXTRACTSPECTRALDESCRIPTOR Spectral Graph Descriptor for Phase-Coherence Registration
%
% UPDATED IMPLEMENTATION (Innovation 1):
% Builds a graph where:
%   - Vertices = DETECTED KEYPOINTS in the spatial neighborhood (NOT frequency channels)
%   - Edge weights = phase coherence similarity between keypoint pairs
%   - Descriptor = eigenvalues of graph Laplacian (spectral signature)
%
% This encodes structural connectivity patterns among keypoints that remain
% stable across SAR and optical modalities.
%
% Reference: Algorithm 1 - Spectral Graph Descriptor Construction
%            Thesis Section 3.3.2

%% Default parameters
if nargin < 4, params = struct(); end

patchSize = getParam(params, 'patchSize', 64);      % Neighborhood size for graph
numEigs = getParam(params, 'numEigs', 10);          % Number of eigenvalues to use
maxNeighbors = getParam(params, 'maxNeighbors', 15); % Max neighbors per keypoint
spatialSigma = getParam(params, 'spatialSigma', 30); % Spatial distance weighting

[nscale, norient] = size(EO);
[rows, cols] = size(EO{1,1});
halfPatch = floor(patchSize / 2);

numKps = size(keypoints, 1);
descriptors = zeros(numKps, numEigs + norient);

graphInfo.numKeypoints = numKps;
graphInfo.nscale = nscale;
graphInfo.norient = norient;
graphInfo.description = 'Vertices = detected keypoints, Edges = phase coherence similarity';

%% Precompute phase coherence values at all keypoints
keypointPC = zeros(numKps, 1);
for k = 1:numKps
    x = round(keypoints(k, 1));
    y = round(keypoints(k, 2));
    x = max(1, min(cols, x));
    y = max(1, min(rows, y));
    keypointPC(k) = PC(y, x);
end

%% Process each keypoint - build LOCAL graph among NEIGHBORING KEYPOINTS
for k = 1:numKps
    cx = round(keypoints(k, 1));
    cy = round(keypoints(k, 2));
    
    %% STEP 1: Find neighboring keypoints within spatial window
    % These become VERTICES in the graph
    distances = sqrt((keypoints(:,1) - cx).^2 + (keypoints(:,2) - cy).^2);
    neighborMask = (distances > 0) & (distances < patchSize);
    neighborIdx = find(neighborMask);
    
    % Limit number of neighbors
    if length(neighborIdx) > maxNeighbors
        [~, sortIdx] = sort(distances(neighborIdx));
        neighborIdx = neighborIdx(sortIdx(1:maxNeighbors));
    end
    
    numNeighbors = length(neighborIdx);
    
    if numNeighbors < 3
        % Not enough neighbors - use fallback descriptor
        descriptors(k, :) = zeros(1, numEigs + norient);
        descriptors(k, 1) = keypointPC(k);  % At least store own PC value
        continue;
    end
    
    %% STEP 2: Build adjacency matrix W among neighboring keypoints
    % Edge weight = phase coherence similarity * spatial proximity
    W = zeros(numNeighbors, numNeighbors);
    
    for i = 1:numNeighbors
        for j = i+1:numNeighbors
            idx_i = neighborIdx(i);
            idx_j = neighborIdx(j);
            
            % Phase coherence similarity: product of PC values
            pc_i = keypointPC(idx_i);
            pc_j = keypointPC(idx_j);
            w_phase = pc_i * pc_j;
            
            % Spatial proximity weight (Gaussian)
            dist_ij = sqrt((keypoints(idx_i,1) - keypoints(idx_j,1))^2 + ...
                          (keypoints(idx_i,2) - keypoints(idx_j,2))^2);
            w_spatial = exp(-dist_ij^2 / (2 * spatialSigma^2));
            
            % Combined edge weight
            W(i,j) = w_phase * w_spatial;
            W(j,i) = W(i,j);
        end
    end
    
    %% STEP 3: Compute normalized Graph Laplacian
    % L_sym = I - D^(-1/2) * W * D^(-1/2)
    d = sum(W, 2);
    d(d < 1e-10) = 1e-10;
    D_inv_sqrt = diag(1 ./ sqrt(d));
    L_sym = eye(numNeighbors) - D_inv_sqrt * W * D_inv_sqrt;
    
    %% STEP 4: Eigenvalue decomposition - SPECTRAL SIGNATURE
    % Eigenvalues encode graph structure (connectivity patterns)
    try
        eigvals = eig(L_sym);
        eigvals = sort(real(eigvals));
        
        % Skip first eigenvalue (always ~0), take next numEigs
        % These eigenvalues d_k = [λ_2, λ_3, ..., λ_(k+1)] form the descriptor
        if length(eigvals) > numEigs
            spectralDesc = eigvals(2:numEigs+1);
        else
            spectralDesc = [eigvals(2:end); zeros(numEigs - length(eigvals) + 1, 1)];
        end
    catch
        spectralDesc = zeros(numEigs, 1);
    end
    
    %% STEP 5: Orientation histogram from EO responses
    % Aggregate amplitude across scales for each orientation
    orientHist = zeros(norient, 1);
    
    % Boundary handling
    x1 = max(1, cx - 8);
    x2 = min(cols, cx + 8);
    y1 = max(1, cy - 8);
    y2 = min(rows, cy + 8);
    
    for o = 1:norient
        for s = 1:nscale
            patch = abs(EO{s,o}(y1:y2, x1:x2));
            orientHist(o) = orientHist(o) + mean(patch(:));
        end
    end
    orientHist = orientHist / (sum(orientHist) + 1e-10);
    
    %% STEP 6: Combine spectral signature with orientation histogram
    descriptors(k, :) = [spectralDesc', orientHist'];
end

%% Normalize descriptors (L2 normalization)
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