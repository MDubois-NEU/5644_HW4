%HW4 Q1
clear all
close all 
%generate training data:
%nTrain = 1000; nTest = 10000;
%[train_dat] = hw4data(nTrain);
%[test_dat] = hw4data(nTest);

load("/Users/moniquedubois/MATLAB/train_dat.mat")
load("/Users/moniquedubois/MATLAB/test_dat.mat")
nTrain = length(train_dat.x);
nTest = length(test_dat.x);

%% plot training and test data
    figure
    subplot(3,1,1)
    scatter(train_dat.pos(:,1), train_dat.pos(:,2), 15, 'g', 'filled');
    title('Training data, label == 1')
    xlabel('X1');
    ylabel('X2');
    
    subplot(3,1,2)
    scatter(train_dat.neg(:,1), train_dat.neg(:,2),15, 'b', 'filled');
    title('Training data, label == -1')
    xlabel('X1');
    ylabel('X2');
    
    subplot(3,1,3)
    scatter(train_dat.neg(:,1), train_dat.neg(:,2), 15, 'b', 'filled');
    hold on
    scatter(train_dat.pos(:,1), train_dat.pos(:,2), 15, 'g', 'filled');
    title('All training data')
    xlabel('X1');
    ylabel('X2');
    legend('label == -1', "label == 1");

    figure
    subplot(3,1,1)
    scatter(test_dat.pos(:,1), test_dat.pos(:,2), 15, 'g', 'filled');
    title('Test data, label == 1')
    xlabel('X1');
    ylabel('X2');
    
    subplot(3,1,2)
    scatter(test_dat.neg(:,1), test_dat.neg(:,2),15, 'b', 'filled');
    title('Training data, label == -1')
    xlabel('X1');
    ylabel('X2');
    
    subplot(3,1,3)
    scatter(test_dat.neg(:,1), test_dat.neg(:,2), 15, 'b', 'filled');
    hold on
    scatter(test_dat.pos(:,1), test_dat.pos(:,2), 15, 'g', 'filled');
    title('All Test data')
    xlabel('X1');
    ylabel('X2');
    legend('label == -1', "label == 1");


    %% choose opt parameters with MLP and SVM
    
    %perceptron # to cycle through
    pers = [8, 16, 32, 64, 128];

    %train neural network
   [optnum, ave_err] = optPerceptrons(train_dat, pers);

    %train SVM
    rng default
    opts = struct('AcquisitionFunctionName','expected-improvement-plus', 'MaxObjectiveEvaluations', 100);    
    Mdl = fitcsvm(train_dat.x, train_dat.label,...
    'OptimizeHyperparameters','auto',...
    'KernelFunction', 'gaussian',...
    'HyperparameterOptimizationOptions', opts);

    %% create final models with parameters chosen
    %optimal parameters:
    %choose loss option
    %SVM: 
    fprintf('\nTraining SVM model...\n')
    optBox = Mdl.ModelParameters.BoxConstraint;
    optkscale = Mdl.KernelParameters.Scale;
    optstand = Mdl.ModelParameters.StandardizeData;
    svm_mdl = fitcsvm(train_dat.x,train_dat.label,'BoxConstraint', optBox,...
        'KernelFunction','gaussian', 'KernelScale', optkscale,...
        'Standardize', optstand); 
        cross_loss = resubLoss(svm_mdl, 'LossFun', 'classiferror');
    fprintf('Training classification loss for SVM: %.5f\n', cross_loss)
    %traning error?
    %NN:
    fprintf('\nTraining NN model...\n')
    [netmdl, all_inf, train_err] = trainNNModel(optnum, train_dat.x, categorical(train_dat.hot)');
    
    %get training error:
    train_post = predict(netmdl, train_dat.x);
    y_train = scores2label(train_post, categorical([0,1]));
    y_val = categorical(train_dat.hot)';
    tpos = find(y_train == y_val);
    trainMLP_err = (nTrain-nnz(tpos))/nTrain;

    %% run on our test data:
     fprintf('\nRunning validation data on NN model...\n')
     
   %now that model has been trained, use model on the test set!
    y_posteriors = predict(netmdl, test_dat.x);
    y_pred = scores2label(y_posteriors, categorical([0,1]));
    y_val = categorical(test_dat.hot)';
    tpos = find(y_pred == y_val);
    MLP_err = (nTest-nnz(tpos))/nTest;
    fprintf('\nNN Validation Error: %1.4f\n', MLP_err)
    disp('***************************')

   fprintf('\nRunning validation data on SVM model...\n')
     
   %now that model has been trained, use model on the test set!
    [y_label, mdl_score] = predict(svm_mdl, test_dat.x);
    y_svmval = test_dat.label';
    tpos = find(y_label == y_svmval);
    SVM_err = (nTest-nnz(tpos))/nTest;
    fprintf('\nSVM Validation Error: %1.4f\n', SVM_err)
    disp('***************************')


    %% plot training data
    %%plotting SVM model with training data
    X = train_dat.x;
    x1_range = linspace(-6, 6, 200);
    x2_range = linspace(-6, 6, 200);
    [X1_grid, X2_grid] = meshgrid(x1_range, x2_range);

    % Predict class for each grid point
    X_grid = [X1_grid(:), X2_grid(:)];
    [labels, scores] = predict(svm_mdl, X_grid);
    scores_grid = reshape(scores(:,2), size(X1_grid));
    % Plot
    figure;
    subplot(1,2,1)
    % Decision boundary (using contour at decision boundary = 0)
    contour(X1_grid, X2_grid, scores_grid, [0 0], 'k--', 'LineWidth', 2);
   %colormap([0.9 0.9 1; 1 0.9 0.9]); % light colors for regions
    hold on;
    
    % Plot original data points   
    gscatter(X(:,1), X(:,2), train_dat.label, 'br', '.',[6, 6]);
    
    % Plot support vectors
    svIndices = svm_mdl.IsSupportVector;
    plot(X(svIndices,1), X(svIndices,2), 'ko', 'LineWidth', 0.5);
    
    xlabel('Feature 1');
    ylabel('Feature 2');
    title('SVM Decision Boundary On training set');
    legend('Boundary','Class=-1', 'Class=1', 'Support Vectors', 'Location','northeast');
    hold off;
    axis("equal");
    xlim([-7 7]);  
    ylim([-7 7]); 
    %%plotting NN model

    %plot decision boundary w points:
    subplot(1,2,2)
    hold on;

    xTrain = train_dat.x';
    % Plot data
    plot(xTrain(1,train_dat.label==-1), xTrain(2,train_dat.label==-1), 'b.', 'MarkerSize',6);
    plot(xTrain(1,train_dat.label==1), xTrain(2,train_dat.label==1), 'r.',  'MarkerSize',6);
    
    % Plot learned boundary: 
    x_range = linspace(-6, 6, 200);
    y_range = linspace(-6, 6, 200);
    [X1_mesh, X2_mesh] = meshgrid(x_range, y_range);
    % Predict on grid points
    X_grid = [X1_mesh(:)'; X2_mesh(:)'];
    y_posts = predict(netmdl, X_grid');
    Y_pred = scores2label(y_posts, categorical([0,1]));
    Y_doub = double(Y_pred);
    % Reshape predictions back to grid
    
    class_grid = reshape(Y_doub,[], length(X1_grid));

    contour(X1_mesh, X2_mesh, class_grid', 1, 'k--', 'LineWidth', 2);
    title('NN Boundary on training set');
    legend('Class -1', 'Class +1', 'Decision boundary', 'Location','northeast');
    xlabel('Feature 1');
    ylabel('Feature 2');
    hold off;
    axis("equal");
    xlim([-7 7]);  
    ylim([-7 7]);  
%% PLOT TEST DATA accuracy: 
%SVM

    %NN Test:
    y_doub = str2num(char(y_pred));
    y_val = test_dat.hot';
    ind00 = find(y_doub==0 & y_val == 0); %correct label -1
    ind10 = find(y_doub==1 & y_val==0); %incorrectly labeled 1
    ind01 = find(y_doub==0 & y_val==1); %incorrectly labeled -1 
    ind11 = find(y_doub==1 & y_val==1); %correctly labeled 1
    figure
    subplot(1,2,1)
    hold on
    scatter(test_dat.x(ind00,1), test_dat.x(ind00,2), 'og');
    scatter(test_dat.x(ind10,1),test_dat.x(ind10,2), 'or'); 
    scatter(test_dat.x(ind01,1),test_dat.x(ind01,2), '+r'); 
    scatter(test_dat.x(ind11,1),test_dat.x(ind11,2), '+g'); 
    xlabel('Feature 1', 'FontSize', 10);
    ylabel('Feature 2', 'FontSize', 10);
    title(sprintf('Neural Network Performance (Error: %.2f%%)', MLP_err*100), 'FontSize', 11);
    legend('Correct L=-1', 'Incorrect L=-1', 'Correct L=1', 'Incorrect L=1');
        axis("equal");
    xlim([-7 7]);  
    ylim([-7 7]);  
    subplot(1,2,2)
    % SVM TEST:
    ind00 = find(y_label==-1 & y_svmval ==-1); %correct label -1
    ind10 = find(y_label==1 & y_svmval==-1); %incorrectly labeled 1
    ind01 = find(y_label==-1 & y_svmval==1); %incorrectly labeled -1 
    ind11 = find(y_label==1 & y_svmval==1); %correctly labeled 1
    hold on
    scatter(test_dat.x(ind00,1), test_dat.x(ind00,2), 'og');
    scatter(test_dat.x(ind10,1),test_dat.x(ind10,2), 'or'); 
    scatter(test_dat.x(ind01,1),test_dat.x(ind01,2), '+r'); 
    scatter(test_dat.x(ind11,1),test_dat.x(ind11,2), '+g'); 
    xlabel('Feature 1', 'FontSize', 10);
    ylabel('Feature 2', 'FontSize', 10);
    title(sprintf('SVM Performance (Error: %.2f%%)', SVM_err*100), 'FontSize', 11);
    legend('Correct L=-1', 'Incorrect L=-1', 'Correct L=1', 'Incorrect L=1');
    axis("equal");
    xlim([-7 7]);  
    ylim([-7 7]);  

%% plot test data boundary:
  X = test_dat.x;
    x1_range = linspace(-6, 6, 200);
    x2_range = linspace(-6, 6, 200);
    [X1_grid, X2_grid] = meshgrid(x1_range, x2_range);

    % Predict class for each grid point
    X_grid = [X1_grid(:), X2_grid(:)];
    [labels, scores] = predict(svm_mdl, X_grid);
    scores_grid = reshape(scores(:,2), size(X1_grid));
    % Plot
    figure;
    subplot(1,2,1)
    % Decision boundary (using contour at decision boundary = 0)
    contour(X1_grid, X2_grid, scores_grid, [0 0], 'k--', 'LineWidth', 4);
   %colormap([0.9 0.9 1; 1 0.9 0.9]); % light colors for regions
    hold on;
    
    % Plot original data points   
    gscatter(X(:,1), X(:,2), test_dat.label, 'br', '.',[6, 6]);
    
    % Plot support vectors
    svIndices = svm_mdl.IsSupportVector;
    plot(X(svIndices,1), X(svIndices,2), 'ko', 'LineWidth', 0.5);
    
    xlabel('Feature 1');
    ylabel('Feature 2');
    title('SVM Decision Boundary On Test set');
    legend('Boundary','Class=-1', 'Class=1', 'Support Vectors', 'Location','northeast');
    hold off;
    axis("equal");
    xlim([-7 7]);  
    ylim([-7 7]); 
    %%plotting NN model

    %plot decision boundary w points:
    subplot(1,2,2)
    hold on;

    X = test_dat.x';
    % Plot data
    plot(X(1,test_dat.label==-1), X(2, test_dat.label==-1), 'b.', 'MarkerSize',6);
    plot(X(1,test_dat.label==1), X(2,test_dat.label==1), 'r.',  'MarkerSize',6);
    
    % Plot learned boundary: 
    x_range = linspace(-6, 6, 200);
    y_range = linspace(-6, 6, 200);
    [X1_mesh, X2_mesh] = meshgrid(x_range, y_range);
    % Predict on grid points
    X_grid = [X1_mesh(:)'; X2_mesh(:)'];
    y_posts = predict(netmdl, X_grid');
    Y_pred = scores2label(y_posts, categorical([0,1]));
    Y_doub = double(Y_pred);
    % Reshape predictions back to grid
    
    class_grid = reshape(Y_doub,[], length(X1_grid));

    contour(X1_mesh, X2_mesh, class_grid', 1, 'k--', 'LineWidth', 4);
    title('NN Boundary on Test set');
    legend('Class -1', 'Class +1', 'Decision boundary', 'Location','northeast');
    xlabel('Feature 1');
    ylabel('Feature 2');
    hold off;
    axis("equal");
    xlim([-7 7]);  
    ylim([-7 7]);  
%% FUNCTIONS
%% 1. Hyperparameter Optimization Traces
    results = Mdl.HyperparameterOptimizationResults;
    [idx, min_err] = min(results.ObjectiveTrace);
    model_name = 'SVM';
    fig = figure;
    subplot(2,1,1)
    hold on
     plot(results.ObjectiveTrace, 'LineWidth', 2);
    plot(min_err, idx, 'r*', 'MarkerSize', 8);
    xlabel('Iteration');
    ylabel('Cross-Validation Error');
    title(sprintf('%s Hyperparameter Optimization Progress', model_name));
    legend('error', 'least error')
    grid on;

        opt_results = results.XTrace;
        % Extract the relevant data
        iterations = (1:height(opt_results))';
        box_constraint = opt_results.BoxConstraint;
        kernel_scale = opt_results.KernelScale;
        objective = results.ObjectiveTrace;
        
        % Check if Standardize was optimized
        if ismember('Standardize', opt_results.Properties.VariableNames)
            standardize = opt_results.Standardize;
            standardize = (standardize == 'true');
            param_table = table(iterations, box_constraint, kernel_scale, standardize, objective, ...
                'VariableNames', {'Iteration', 'BoxConstraint', 'KernelScale', 'Standardize', 'CV_Error'});
        else
            param_table = table(iterations, box_constraint, kernel_scale, objective, ...
                'VariableNames', {'Iteration', 'BoxConstraint', 'KernelScale', 'CV_Error'});
        end
        title_text = sprintf('SVM Hyperparameters');
        % Convert table to cell array for display
        col_names = param_table.Properties.VariableNames;
        table_data = table2cell(param_table);
 
        % Create uitable
        hAx= subplot(2,1,2);
        t = uitable('Data', table_data, ...
                   'ColumnName', col_names, ...
                   'RowName', [], ...
                   'Units', 'Normalized', ...
                   'Position', hAx.Position);
[~, best_idx] = min(objective);
s = uistyle("BackgroundColor", 'g');
addStyle(t,s,"row",(best_idx));

        % Add title
        annotation('textbox', [0.55, 0.92, 0.4, 0.05], ...
                  'String', title_text, ...
                  'EdgeColor', 'none', ...
                  'HorizontalAlignment', 'center', ...
                  'FontWeight', 'bold', ...
                  'FontSize', 10);

        % Highlight best iteration       
        % fprintf('\nBest iteration: %d\n', best_idx);
        % fprintf('Best CV Error: %.6f\n', objective(best_idx));
        % fprintf('BoxConstraint: %.6f\n', box_constraint(best_idx));
        % fprintf('KernelScale: %.6f\n', kernel_scale(best_idx));
        % if exist('standardize', 'var')
        %     fprintf('Standardize: %s\n', string(standardize(best_idx)));
        % end

%% plot choosing perceptrons
figure
    idx = nTrain;
    cv_errors = ave_err;
    
    % Plot with optimal marked
    plot(pers, cv_errors*100, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 6);
    hold on;
    
    % Mark the optimal
    optimal_idx = find(pers == optnum);
    plot(pers(optimal_idx), cv_errors(optimal_idx)*100, 'ro', ...
        'MarkerSize', 12, 'LineWidth', 2, 'DisplayName', 'Selected');
    
    xlabel('Number of Perceptrons', 'FontSize', 10);
    ylabel('Cross-Validation Error (%)', 'FontSize', 10);
    title('Cross Entropy Validation loss for Perceptron variance');
    grid on;
    legend('Location', 'best');

  
%% error comp
    figure;
    errors = [train_err, SVM_err; ...
              trainMLP_err, MLP_err];
    bar(errors);
    set(gca, 'XTickLabel', {'SVM', 'MLP'});
    ylabel('Error Rate');
    legend('Training Error', 'Test Error', 'Location', 'best');
    title('Error Comparison: Training vs CV vs Test');
    grid on;

%% train NN model
function [bestNet, info, best] = trainNNModel(P, X, Y)
best = 1;
%X = X';
    for run = 1:5
        N = length(X);
        rng(run);
       layers = [ ...
        featureInputLayer(2, "Name", "Data")
        fullyConnectedLayer(P, "WeightsInitializer", "glorot", "Name", 'fc1')
        QuadraticActivationLayer
        fullyConnectedLayer(2, "Name","fc2", "WeightsInitializer", "glorot")
        softmaxLayer("Name","softmax")];
    
        %solver options for weights:
        opt = trainingOptions('adam',...
            'MaxEpochs', 300, ...
            'InitialLearnRate', 0.006, ...
            'LearnRateSchedule', 'piecewise', ...
            'LearnRateDropFactor', 0.1, ...
            'LearnRateDropPeriod', 100, ...
            'Shuffle', 'every-epoch', ...
            "MiniBatchSize", 32,...
            'Verbose', 0);
    %'Plots', 'training-progress'
        %optimize crossentropy loss
        %[net, info] =  trainnet(X, Y, layers, "crossentropy", opt);
        evalc('[net,info] = trainnet(X, Y, layers, "crossentropy", opt)');
       % disp(info.StopReason)
        trainTable = info; 
        % Evaluate performance according to crossentropy loss -min
        cross_loss = info.TrainingHistory.Loss(end);
        % Store results
        allResults(run) = cross_loss;
        
        fprintf('Run %2d: Error = %.4f', run, cross_loss);

        % Keep best model
        if cross_loss < best
            best = cross_loss;
            bestInfo = {trainTable};
            bestNet = net;
            fprintf(' ← New best!');
        end
        fprintf('\n');
    end

    fprintf('Best error: %.4f (from run with lowest training loss)\n', best);
end
