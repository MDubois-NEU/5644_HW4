function [p, ave_error] = optPerceptrons(train, pers)
    %FROM HW3
    N = length(train.x);
    K = 5;
    %choose K = 5 to have larger validation set

    % Divide the data set into K approximately-equal-sized partitions
    dummy = ceil(linspace(0,N,K+1));
    for k = 1:K
        indPartitionLimits(k,:) = [dummy(k)+1,dummy(k+1)];
    end
   
    x = train.x';
    y = train.hot;
    y = categorical(y);

    for i = 1:length(pers)
        %FROM kfoldMLP.m, HW3Q1

        err = zeros(1,5);
        fprintf('\n\nPerceptron #: %d\n', pers(i))
        for k = 1:K
            %fprintf('\nK-fold: %d\n', k)
            indValidate = [indPartitionLimits(k,1):indPartitionLimits(k,2)];
            xValidate = x(:, indValidate); % Using fold k as validation set
            yValidate = y(indValidate);
            if k == 1
                indTrain = [indPartitionLimits(k+1,1):N];
            elseif k == K
                indTrain = [1:indPartitionLimits(k-1,2)];
            else
                indTrain = [1:indPartitionLimits(k-1,2),indPartitionLimits(k+1,1):N];
            end
            xTrain = x(:,indTrain); % using all other folds as training set
            yTrain = y(indTrain);
            Ntrain = length(indTrain); Nvalidate = length(indValidate);
            [mymdl, info] = optP(pers(i), xTrain', yTrain', xValidate', yValidate');

            %then use NN:
            y_pred = predict(mymdl, xValidate');
            y_posteriors = scores2label(y_pred, categorical([0,1]));
           
            %then calculate errors:
            tpos = find(y_posteriors == yValidate');
            err(k) = (length(indValidate)-nnz(tpos))/length(indValidate);
           %fprintf('Error: %1.4f\n', err(k))
        end
        ave_error(i) = mean(err);
        fprintf('\nK-fold error for %d Perceptrons: %1.4f\n', pers(i), ave_error(i))
        disp("------------------------------")
    end
    %create table of perceptrons and stuff to view
    
    [opt_err, p] = min(ave_error);
    fprintf('\n\nThe optimal number of perceptrons is %d, with error %1.4f\n', pers(p), opt_err);
     p = pers(p);
end

function [net, info] = optP(numP, X, Y, xval, yval)
    %create layers:
    layers = [ ...
        featureInputLayer(2, "Name", "Data")
        fullyConnectedLayer(numP, "WeightsInitializer", "glorot", "Name", 'fc1')
        QuadraticActivationLayer
        fullyConnectedLayer(2, "Name","fc2", "WeightsInitializer", "glorot")
        softmaxLayer("Name","softmax")];
    %solver options for weights:
    opt = trainingOptions('adam', ...
       'InitialLearnRate', 0.005, ...
       'LearnRateSchedule', 'piecewise', ...
       'LearnRateDropFactor', 0.1, ...
       'LearnRateDropPeriod', 100, ...  
       'MaxEpochs', 200,...
       'ValidationPatience', 10,...
       'ValidationData', {xval, yval},...
       "ValidationFrequency", 25, ...
       "MiniBatchSize", 32,...
       'Shuffle', 'every-epoch', ...
       'Verbose', false, ...
       Plots='training-progress');
    %optimize crossentropy loss
    [net, info] =  trainnet(X, Y, layers, "crossentropy", opt);
    disp(info.StopReason)
end