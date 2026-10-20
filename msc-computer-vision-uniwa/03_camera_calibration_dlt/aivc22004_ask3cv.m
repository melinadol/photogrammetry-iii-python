clc;
clear;
close all;
format compact;
tic;
% 1.

%import txt files of object points
XYZ = importdata('object_points_m.txt');
%Define first line as x coordinates, second line as y and third as z
X = XYZ(1,:);
Y = XYZ(2,:);
Z = XYZ(3,:);
xy=importdata('image_points_pix.txt');
x=xy(1,:);
y=xy(2,:);
A = zeros(length(XYZ)*2,12);
for i = 1:length(XYZ)
        A(2*i-1, :) =[X(i), Y(i), Z(i), 1, 0, 0, 0, 0, -x(i)*X(i), -x(i)*Y(i), -x(i)*Z(i), -x(i)];
   
        A(2*i, :) =[0, 0, 0, 0, X(i), Y(i), Z(i), 1, -y(i)*X(i), -y(i)*Y(i), -y(i)*Z(i), -y(i)];   
end
   
[U, D, V] = svd(A);
P=[];
P= V(:,size(V,2));
P = reshape(P,4,3)';

% 2.
Vx= zeros(length(XYZ),1);
Vy = zeros(length(XYZ),1);

% create a row vector of ones
ones_row = ones(1, size(XYZ, 2));
hxyz = vertcat(XYZ, ones_row); % convert to image coordinates to homogenous
xyz_proj = P* hxyz; %Projection coordinates of 3D points
for  i=1:length(xyz_proj)
    xyz_proj(:,i) = xyz_proj(:,i) ./ xyz_proj(3,i); %Transformation from 3d to 2d
end
Xproj(:) = xyz_proj(1,:); %Projected x of each point storages in proj_x matrix
Yproj(:) = xyz_proj(2,:); %Projected y of each point storages in proj_y matrix
% reprojection error vx, vy:
Vx = x - Xproj;
Vy = y - Yproj;

%Mean squared error
so = sqrt(sum(Vx.^2 + Vy.^2)/25);

% 3ο ερωτημα
   
B= [P(:,1)  P(:,2)   P(:,3)];
[R,K1]=rq3(B);
K1=K1/K1(3,3);
%R=R/R(3,3);

[K, Rc_w, Pc, pp, pv] = decomposecamera(P);
K=K/K(3,3); % normalization of K matrix, 
%Rc_w=Rc_w/Rc_w(3,3);

% προκειμένου να προκύψουν οι σωστές τιμές 
% για τα 5 στοιχεία του εσωτερικού προσανατολισμού
%της εικόνας (σταθερά μηχανής, εικονοσυντεταγμένες
% πρωτεύοντος σημείου εικόνας, αφινικές παραμορφώσεις 
% –απόκλιση από την ορθογωνικότητα και συντελεστής σχετικής κλίμακας– της εικόνας).
% check  R and Rc_w matrix: 
checkdet(Rc_w)
checkdet(R)

%%%% αλλιως, 2ος αναλυτικός τρόπος %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% principal  point 
pp1=B*B(3,:)';
pp1 = pp1/pp1(3);
pp1 = pp1(1:2);  % Make inhomogeneous

% Camera centre, analytic solution
p1 = P(:,1);
p2 = P(:,2);
p3 = P(:,3);
p4 = P(:,4);    

% Camera centre, analytic solution
Xo =  det([p2 p3 p4]);
Yo = -det([p1 p3 p4]);
Zo =  det([p1 p2 p4]);
To = -det([p1 p2 p3]);    
Pc = [Xo;Yo;Zo;To];  %Pc - Camera centre position in world coordinates.
Pc = Pc/Pc(4);   
Pc = Pc(1:3);     % Make inhomogeneous


% Principal ray pointing out of camera
    pv = det(B)*B(3,:);
    pv = pv/norm(pv);

toc;
%%%%%%%%%%%%%%%%%%%%%%% end %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%5555
function [] =checkdet(R)
tol = 1e-6; % set tolerance
if abs(det(R) - 1) < tol
    disp('The determinant of R is equal to 1')
else
    disp('The determinant of R is not equal to 1')
end
end


