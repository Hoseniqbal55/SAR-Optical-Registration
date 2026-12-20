function r = registerSAROptical(Is, Io, prm)
% REGISTERSAROPTICAL  Final method of the paper (Stages 1-5) with the parameters of Table 2.
%   r = registerSAROptical(Is, Io)  registers a SAR image Is to an optical image Io.
%   r.tform        : affinetform2d, SAR -> optical
%   r.matchedPts1/2: correspondences returned by Stages 1-4
%   r.success      : true if a model was found
% Any field of prm overrides the default value.
if nargin < 3, prm = struct(); end
def = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55, ...
    'coherenceMode','eq32','tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0, ...
    'alpha',0.35,'beta',0.65,'verbose',false,'expandRadius',2,'useHarris',true,'computeCM',false, ...
    'roughGuard',true,'roughTrials',20000,'topK',3, ...       % Stage 3: guarded one-to-one rough consensus
    'fineMode','cmpc','fineHalf',16);                       % Stage 5: cross-modal phase coherence, 33 x 33
f = fieldnames(prm);
for i = 1:numel(f), def.(f{i}) = prm.(f{i}); end
r = phaseCoherenceRegistrationE11(Is, Io, def);
end
