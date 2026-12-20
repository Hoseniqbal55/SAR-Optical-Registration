%% demo_register_pair.m - register one SAR-optical pair with the final method (Stages 1-5)
clear; close all;
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'functions')));
[f1, p1] = uigetfile({'*.png;*.jpg;*.tif'}, 'Select the SAR image');      Is = imread(fullfile(p1, f1));
[f2, p2] = uigetfile({'*.png;*.jpg;*.tif'}, 'Select the optical image');  Io = imread(fullfile(p2, f2));
rng(2026, 'twister');
r = registerSAROptical(Is, Io, struct('verbose', true));
if isempty(r.tform) || ~r.success, disp('Registration failed.'); return; end
disp('Estimated affine transformation (SAR -> optical):'); disp(r.tform.A);
Iw = imwarp(Is, r.tform, 'OutputView', imref2d([size(Io,1) size(Io,2)]));
figure; imshowpair(Iw, Io, 'checkerboard'); title('Registered SAR / optical (checkerboard)');
