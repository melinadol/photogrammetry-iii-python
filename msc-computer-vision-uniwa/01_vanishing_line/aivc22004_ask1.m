clc;
clear;
close all;
figure;
hold on;
% Define the x and y coordinates of the four points
x = [25 25 -25 -25];
y = [25 -25 -25 25];
z= [0 0 0 0];
xyz = vertcat(x, y, z);
xyz_t=xyz.';

w=0;
f=0;
k=-25;
k=k*pi/180;
R=rotation(w,f,k);

A=[25,25,0];
A=A.';
B=[25,-25,0];
B=B.';
a=R*A;
b=R*B;

PO=xyz_t*R;
% Plot the rectangle using patch function
patch (PO(:,1), PO(:,2), PO(:,3), [0 0 1],'FaceAlpha',0.5);
%patch (x,y,z, [0 0 1],'FaceAlpha',0.5);
view(3);
% Set the axis limits
xlim([-40, 40]);
ylim([-40, 40]);
zlim([-1, 1]);
% Add labels and title
xlabel('X');
ylabel('Y');
zlabel('Z');
title('3D Surface Plot');



%creating a new dimension, to define vanishine plane, where vanishing points
%and lines belong.
PO(:,3)=1;
vanli=zeros(4,3);

vanli(1,:)=cross(PO(1,:),PO(2,:));  
vanli(2,:)=cross(PO(4,:),PO(3,:));
vanli(3,:)=cross(PO(1,:),PO(4,:));
vanli(4,:)=cross(PO(2,:),PO(3,:));
%. Το προκύπτον σημείο 𝐱 = (b,−α, 0)T, αν γραφεί µε 
% µη ομογενείς συντεταγμένες, δίνει το σημείο (b/0, −α/0)T
% το οποίο δεν έχει νόημα πέραν του να υποδηλώσει 
% πως το σημείο τομής βρίσκεται στο άπειρο. 
vanpo=zeros(4,3);
vanpo(1,:)=cross(vanli(1,:),vanli(2,:));  
vanpo(2,:)=cross(vanli(3,:),vanli(4,:));
%ευθεία του απείρου, η οποία ορίζεται από τα 
% υπολογισμέ­να ιδεατά σημεία των διευθύνσεων των πλευρών
%vanishing-line that the 2 vanishing points belong :
euth_Figis=cross(vanpo(1,:),vanpo(2,:));
line=euth_Figis(:)/euth_Figis(3);
disp('Η ευθεία φυγής έχει διανυσμα:');
disp(line);

%diagonial points crossing on: 
diagl1=cross(PO(1,:),PO(3,:));
diagl2=cross(PO(4,:),PO(2,:));
%%το­μές των διαγωνίων με την ευθεία του απείρου
%1:τομή της 1ης διαγωνίου με ευθεία απείρου
diag1cross=cross(diagl1,euth_Figis);
%2: τομή της 2ης διαγωνίου  με ευθεία απείρου
diag2cross=cross(diagl2,euth_Figis);
%%%%%%% end   %%%%%%% 


%%%%%%%  USED FUNCTIONS    %%%%%%%%%%%%%%
function R=rotation(w,f,k)
R = [cos(f)*cos(k) cos(w)*sin(k)+sin(w)*sin(f)*cos(k)     sin(w)*sin(k)-cos(w)*sin(f)*cos(k);
-cos(f)*sin(k) cos(w)*cos(k)-sin(w)*sin(f)*sin(k) sin(w)*cos(k)+cos(w)*sin(f)*sin(k);
  		  sin(f) -sin(w)*cos(f) cos(w)*cos(f)];
end