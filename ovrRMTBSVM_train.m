function model = ovrRMTBSVM_train(X, Y, param)
%RMTBSVM Summary of this function goes here
%   Detailed explanation goes here

[nSample, nFeature] = size(X);
uY = unique(Y);
nClass = numel(uY);

if strcmp(param.kernel.type, 'lin')
    model.W = zeros(nFeature, nClass);
else
    model.W = zeros(nSample, nClass);
end

model.B = zeros(1, nClass);
model.kernel = param.kernel;
model.uY = uY;

for ii = 1:nClass
    posLabel = uY(ii);
    mask = (Y == posLabel);
    
    [model.W(:, ii), model.B(ii)] = oneRMTBSVM_train(X, mask, param);
end

if ~strcmp(model.kernel.type, 'lin')
    model.X = X;
end

end

function [w, b] = oneRMTBSVM_train(X, mask, param)
%RMTBSVM Summary of this function goes here
%   Detailed explanation goes here

% Constants
ITER_LIMIT = 10;
EPSILON = 1e-3;

Xpos = X(mask, :);
Xneg = X(~mask, :);

c = param.c;
r = param.r;
mu = param.mu;
ep = param.epsilon;
kerfPara = param.kernel;
m1 = size(Xpos,1);
m2 = size(Xneg,1);
e1 = -ones(m1,1);
e2 = -ones(m2,1);

% kernel
if strcmp(kerfPara.type, 'lin')
    KA = [Xpos,-e1];
    KB = [Xneg,-e2];
    K = [X, -ones(m1+m2, 1)];
else
    KA = [kernelfun(Xpos, kerfPara, X), -e1];
    KB = [kernelfun(Xneg, kerfPara, X), -e2];
    
    KI = kernelfun(X, kerfPara, X);
    K  = [KI, -ones(m1+m2, 1)];
    KI = [KI, zeros(size(KI, 1), 1); zeros(1, size(KI, 2)), 1];
end

% Graph
F = [ones(m1) / m1, zeros(m1, m2); zeros(m2, m1), ones(m2) / m2];

% iteration for RMTBSVM
D = eye(m1);
alpha = ones(m2, 1);
G = 0;
for lp = 1:ITER_LIMIT
    KAA = KA'*D*KA;
    if strcmp(kerfPara.type, 'lin')
        KAA = KAA + r * eye(size(KAA)) + mu * K'*G*K;%regularization
    else
        KAA = KAA + r * KI + EPSILON*eye(size(KAA)) + mu * K'*G*K;%regularization
    end
    
    KAB = KAA\KB';
    KQA = KB*KAB;
    KQA = (KQA+KQA')/2;
    
    % Update alpha and vpos
    old_alpha = alpha;
    alpha = cqpsor(KQA, 0.5, c, 0.05); %SOR
    vpos  = -KAB * alpha;
    
    if norm(alpha - old_alpha) < EPSILON
        break;
    end
    
    % Update G
    G = F ./ (pdist2(K*vpos, K*vpos) + EPSILON);
    G(eye(size(F)) > 0) = 0;
    G = diag(sum(G)) - G;
    
    % Update D
    D = diag((abs(KA*vpos) <= ep) ./ (abs(KA*vpos) + EPSILON));
end

w = vpos(1:(length(vpos)-1));
b = vpos(length(vpos));

end