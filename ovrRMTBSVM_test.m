function [pred, accu] = ovrRMTBSVM_test(Xtest, Ytest, model)
%RMTBSVM Summary of this function goes here
%   Detailed explanation goes here
W = model.W;
B = model.B;

% m = size(Xtest, 1);
if strcmp(model.kernel.type,'lin')
    wNorm = sqrt(sum(W.^2));
    y = Xtest * W + B;  
else
    K = kernelfun(model.X, model.kernel, model.X);
    H = kernelfun(Xtest, model.kernel, model.X);
    wNorm = sqrt(diag(W'*K*W))';
    y = H * W + B;  
    clear H K;
end

score = abs(y) ./ wNorm;
[~, mid] = min(score, [], 2);
pred = model.uY(mid);
accu = 100 * sum(pred(:) == Ytest(:)) / numel(Ytest);

end

function mappedLabel = labelMap(Y_pn, uY)
scaleY = Y_pn * (uY(1)-uY(2)) / 2;
shift = (uY(1)+uY(2)) / 2;
mappedLabel = scaleY + shift;
end