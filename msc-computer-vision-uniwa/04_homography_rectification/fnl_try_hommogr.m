clc;
clear;
close all;
format compact;
XYZ = importdata('points.txt');
X = XYZ(1,:);
Y = XYZ(2,:);
Z = XYZ(3,:);
%% points, ij in image:
p1 = [824, 1868];
p2 = [1328, 1814.7];
p3 = [154, 2429];
p4 = [1603.5, 1618.0];
p5 = [1621.5, 2207.5];
p6 = [1058.7, 2894.7];
p7 = [2285.5, 3105.0];
p8 = [981.3, 2557.3];
po = [p1; p2; p3; p4; p5; p6; p7; p8];
% --------------------------------------------------

pj=po(:,1); % change i to j
pi=po(:,2); % change i to j
% --------------------------------------------------
figure(1);

% Load the image with its colormap
ig = imread('homography.png'); 
imshow(ig);
title('Original Image');
hold on;
plot(po(:,1), po(:,2), '+', 'MarkerSize',10); hold on;
label=['1','2','3','4','5','6','7','8'];
for K=1:8
    text(po(K,1), po(K,2), label(K),'Color','k', 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom','FontSize', 13);
end
hold off;
%% (j,i,1)'=Hinv*(X,Y,1)'
A=zeros(length(XYZ)*2,9);
for K = 1:length(XYZ)
    A(2*K-1,:) = [pj(K), pi(K), 1, 0, 0, 0, -pj(K)*X(1, K), -X(1, K)*pi(K), -X(1, K)];
    A(2*K, :) = [0, 0, 0, pj(K), pi(K), 1, -Y(1, K)*pj(K), -Y(1, K)*pi(K), -Y(1, K)];

end

tic;
%% x=H*X ευρεση πίνακα Η 
[U, D, V] = svd(A);
H= V(:,size(V,2));
H = reshape(H,3,3)';
% --------------------------------------------------
h = inv(H); % αρχική λυση
% --------------------------------------------------

% --------------------------------------------------
xyproj=[];
for k=1:length(XYZ)
    xx = (pj(k)*H(1,1)+H(1,2)*pi(k)+H(1,3))/(H(3,1)*pj(k)+H(3,2)*pi(k)+H(3,3));
    yy = (pj(k)*H(2,1)+H(2,2)*pi(k)+H(2,3))/(H(3,1)*pj(k)+H(3,2)*pi(k)+H(3,3));
    % Add xa and ya values to matrix IJproj
    xyproj = [xyproj; xx, yy];
end
xyproj=xyproj';
%reprojection error vx, vy:
Vx = XYZ(1,:) - xyproj(1,:);
Vy = XYZ(2,:) -xyproj(2,:);
so = sqrt(sum(Vx.^2 + Vy.^2)/(length(XYZ)*2-8));
% --------------------------------------------------

%% Diastaseis arxikis  ypologismos  synt/nwn gia ta akra tis eikonas
D=0.01;
jmax=size(ig,2);
imax=size(ig,1);
jmin=1;
% --------------------------------------------------
imin=1600; % λογω προοπτικών παραμορφώσεων που δημιουργεί η ύπαρξη των σημείων φυγής στην εικόνα,
%θέτω ελάχιστο i το σημείο που θα αρχίσει να διορθώνει την αναγωγή.
% --------------------------------------------------
%% επίλυση με την αναλυτική σχέση για να ελέγξω αν τα αποτελέσματα είναι τα ίδια
%% point A(i,j)=(1,1)
% --------------------------------------------------
% εδώ έχω κάνει αλλαγές
j=jmin; i =imin; 
xa = (j*H(1,1)+H(1,2)*i+H(1,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
ya = (j*H(2,1)+H(2,2)*i+H(2,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
% point b=(size(ig,2),1)
j=size(ig,2); i=imin;
xb=(j*H(1,1)+H(1,2)*i+H(1,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
yb=(j*H(2,1)+H(2,2)*i+H(2,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
% point c= (size(ig,1),size(ig,2))
i=imax; j=jmax;
xc=(j*H(1,1)+H(1,2)*i+H(1,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
yc=(j*H(2,1)+H(2,2)*i+H(2,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
% point d= (1,imax)
j=1; i=imax;
xd=(j*H(1,1)+H(1,2)*i+H(1,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
yd=(j*H(2,1)+H(2,2)*i+H(2,3))/(H(3,1)*j+H(3,2)*i+H(3,3));
% --------------------------------------------------

XMAX = max([xa, xb, xc, xd]);
YMAX = max([ya, yb, yc, yd]);
XMIN = min([xa, xb, xc, xd]);
YMIN = min([ya, yb, yc, yd]);

culs = round((XMAX - XMIN) / D);
rows = round((YMAX - YMIN) / D);
Re = zeros(rows, culs, 3, 'uint8'); % Initialize Re as a 3D array
for I=1:rows  %% I// Y
    for J=1:culs %% J// X
        Xim = XMIN + (J-1)*D;
        Yim = YMAX - (I-1)*D;
        point_original = h * [Xim; Yim; 1];
        jj = round(point_original(1) / point_original(3));
        ii = round(point_original(2) / point_original(3));
% --------------------------------------------------

        if ((ii>=imin) && (jj>=jmin) && (ii<imax) && (jj<jmax))  
            Re(I,J,:)=ig(ii,jj,:);
        end

    end
end
figure(2);
imshow(uint8(Re));
title('Transformed Image');
saveas(gcf,'Transformed Image- Homography.png');
toc;