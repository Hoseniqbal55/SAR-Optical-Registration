function r = runMSHLMOWrapper(Is, Io, ~)
% MS-HLMO (Gao et al., TGRS 2022), official code and default parameters.
% Requires the MS-HLMO folders 'functions' and 'func_Math' on the path.
% Putative = output of Multiscale_Matching; the FSC step and the hash-based CMR are REMOVED.
G_resize = 2; nOctaves = 3; G_sigma = 1.6; nLayers = 4;
thresh = 50; radius = 2; Npoint = 2000; patchsize = 72;
NBA = 12; NBO = 12; K = 1; int_flag = 1; rot_flag = 1; scl_flag = 1; RELAXED_ERROR = 50;
ims = toGray01(Is); imo = toGray01(Io);
kpo = Detect_Keypoint(imo, 6, thresh, radius, Npoint, nOctaves, G_resize, 0);
kps = Detect_Keypoint(ims, 6, thresh, radius, Npoint, nOctaves, G_resize, 0);
r = struct('kp1', kps(:,1:2), 'kp2', kpo(:,1:2));
if size(kps,1) < 10 || size(kpo,1) < 10, r = commonRansac([], [], r); return; end
dO = Multiscale_Descriptor(imo, kpo, patchsize, NBA, NBO, nOctaves, nLayers, G_resize, G_sigma, int_flag, rot_flag);
dS = Multiscale_Descriptor(ims, kps, patchsize, NBA, NBO, nOctaves, nLayers, G_resize, G_sigma, int_flag, rot_flag);
[cO, cS] = Multiscale_Matching(dO, dS, nOctaves, nOctaves, nLayers, RELAXED_ERROR, K, scl_flag);
if isempty(cO), r = commonRansac([], [], r); return; end
r = commonRansac(cS(:,1:2), cO(:,1:2), r);   % columns 1:2 = original-image coordinates
end
