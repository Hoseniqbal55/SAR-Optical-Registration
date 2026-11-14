function g = toGray01(I)
if size(I,3) == 3, I = rgb2gray(I); end
g = im2double(I);
end
