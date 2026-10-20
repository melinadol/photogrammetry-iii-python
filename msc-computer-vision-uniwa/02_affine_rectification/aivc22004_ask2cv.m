clc;
clear;
close all;

% declare 4 points on the frame of the painting
a=[238 191];
a=a';
b=[3663 282];
b=b';
c=[3574 2570];
c=c';
d=[321  2665];
d=d';
x=[a(1) b(1) c(1) d(1)];
y=[a(2) b(2) c(2) d(2)];
 
% import image and show Brueghel.jpg and 4 points
% 
ig=imread('Brueghel.jpg');
imshow(ig);
title('Brueghel Image');
hold on
plot(x, y, 'rs', 'MarkerSize',8);
label=['1','2','3','4'];
for i=1:4
    text(x(i), y(i), label(i),'Color','r', 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom','FontSize', 8);
end
%convert image 2D coordinates to homogenous coordinates
ha=[a(:);1];
hb=[b(:);1];
hc=[c(:);1];
hd=[d(:);1];

% calculate lines that depict the frame of the painting
ab=cross(ha,hb);
n_ab= ab/norm(ab);

cd=cross(hd,hc);
n_cd= cd/norm(cd);

ad=cross(ha,hd);
n_ad= ad/norm(ad);

bc=cross(hc,hb);
n_bc= bc/norm(bc);

%Calculate coordinates of vanishing points
vp1=cross(n_ab,n_cd);
vp2=cross(n_ad,n_bc);

%Calculate parameters of vanishing line
vline=cross(vp1,vp2);
%infinity line:
vline=vline./vline(3);
Hp=[1 0 0; 0 1 0; vline(1) vline(2) vline(3)];
% invHP=inv(Hp)
% xt=(Hp').*im;
% (vline').*inv(Hp)
tform=projective2d(Hp'); %transformation
x_tr=imwarp(ig,tform); %apply transformation on image, new image is called xtr
figure;
imshow(x_tr);
title('Application of projective Transformation');
imwrite(x_tr,'projection_image.jpg');


A1=[232,191];
B2=[40070,307];
C3=[41040,2961];
D4=[351,2836];
d_ad=norm(A1-D4);
d_dc=norm(D4-C3);
r=d_dc/d_ad;
theta = atan(r);
% Display the results in degrees
disp(['The angle theta depicted on image, due to skewness error is ', num2str(rad2deg(theta)), ' degrees.']);

s=rad2deg(theta)-90; % mi orthogwnikotita metaxy axonwn
% diaforetika ypologizetai  i klisi tis eytheas apo ta points(3,4) kai to
% orizontio epipedo gia ta x kai tin (1,4) apo to katakoryfo epipedo. oi
% gwnies aytes prostithontai stis antistoixes theseis ston Hs: Hs=[1 -0.04 0; -0.03 1 0; 0 0 1];

%2os tropos me  dokimes:
s=-0.05;
Hs=[1 s 0; 0 1 0; 0 0 1];
%Hs=[1 -0.04 0; -0.03 1 0; 0 0 1];
tform=projective2d(Hs');
ig_s=imwarp(x_tr,tform);
figure;
imshow(ig_s);
title('Application of Skewness correction');