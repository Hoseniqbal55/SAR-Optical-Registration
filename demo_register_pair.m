%% demo_register_pair.m - register one SAR-optical pair with the proposed method
clear; close all;
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'functions')));
[f1, p1] = uigetfile({'*.png;*.jpg;*.tif'}, 'Select the SAR image');      Is = imread(fullfile(p1, f1));
[f2, p2] = uigetfile({'*.png;*.jpg;*.tif'}, 'Select the optical image');  Io = imread(fullfile(p2, f2));
prm = struct('nscale',4,'norient',6,'minWaveLength',3,'mult',2.1,'sigmaOnf',0.55,'coherenceMode','eq32', ...
             'tauW',0.30,'lambdaPC',0.5,'inlierThresh',3.0,'alpha',0.35,'beta',0.65,'verbose',true, ...
             'expandRadius',2,'useHarris',true);
rng(2026, 'twister');
r = phaseCoherenceRegistration(Is, Io, prm);
if isempty(r.tform), disp('Registration failed.'); return; end
disp('Estimated affine transformation (SAR -> optical):'); disp(r.tform.A);
Iw = imwarp(Is, r.tform, 'OutputView', imref2d([size(Io,1) size(Io,2)]));
figure; imshowpair(Iw, Io, 'checkerboard'); title('Registered SAR / optical (checkerboard)');
