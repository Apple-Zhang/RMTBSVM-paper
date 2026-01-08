clc;
clear;
close;

trainRate = 0.6;

[label, sample] = libsvmread('./data/dna_scale');
clear dataFilePath s2c;

% basic info of dataset
nTotal = size(label, 1);
nTrain = round(nTotal * trainRate);
nTest  = nTotal - nTrain;

rng default;

ind = randperm(nTotal, nTrain);
train_ind = false(nTotal, 1);
train_ind(ind) = true;

Xtrain = sample(train_ind, :);
Xtest = sample(~train_ind, :);
Ytrain = label(train_ind);
Ytest = label(~train_ind);

param.c = 2;
param.r = 0.1;
param.mu = 1e-6;
param.epsilon = 0.5;
param.kernel.type = 'rbf';
param.kernel.pars = 32;

tic;
model = ovrRMTBSVM_train(Xtrain, Ytrain, param);
[~, accu] = ovrRMTBSVM_test(Xtest, Ytest, model);
fprintf("Accuracy: %.2f%%\n", accu);