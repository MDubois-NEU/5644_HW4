clear all, close all,
warning('off', 'all');

filenames{1,1} = 'color_100/69040.jpg';
filenames{1,2} = 'color_100/108082.jpg';
filenames{1,3} = 'bw_25/155060.jpg';
filenames{1,4} = 'bw_25/365025.jpg';

kval = [2,3,4,5,6]; % desired numbers of clusters/gaussian orders

for imageCounter = 1:4 %size(filenames,2)
    imdata = imread(filenames{1,imageCounter}); 
    figure(imageCounter), subplot(2, 1, 1), imshow(imdata);
    %dissect data:
   % figure(1), subplot(size(filenames,2),length(kval)+1,(imageCounter-1)*(length(kval)+1)+1), imshow(imdata);
    if length(size(imdata))==2 % grayscale image
        [R,C] = size(imdata); N = R*C; imdata = double(imdata); % overwriting, since I don't need the uint8 format anymore
        D = 0;
        rowIndices = [1:R]'*ones(1,C); colIndices = ones(R,1)*[1:C];
        features = [rowIndices(:)';colIndices(:)';imdata(:)']; 
        minf = min(features,[],2); maxf = max(features,[],2); ranges = maxf-minf;
        x = diag(ranges.^(-1))*(features-repmat(minf,1,N)); % each feature normalized to the unit interval [0,1]
    elseif length(size(imdata))==3 % color image with RGB color values
        [R,C,D] = size(imdata); N = R*C; imdata = double(imdata);
        rowIndices = [1:R]'*ones(1,C); colIndices = ones(R,1)*[1:C];
        features = [rowIndices(:)';colIndices(:)']; % initialize with row and column indices
        for d = 1:D
            imdatad = imdata(:,:,d); % pick one color at a time
            features = [features;imdatad(:)'];
        end
        minf = min(features,[],2); maxf = max(features,[],2);
        ranges = maxf-minf;
        x = diag(ranges.^(-1))*(features-repmat(minf,1,N)); % each feature normalized to the unit interval [0,1]
    end
    d = size(x,1); % feature dimensionality
    len = size(x,2);
    tstart = tic;
    for j = 1:10
        %k-fold for current model order j
        [ave_val(j), ave_train(j), param(j), LL_test(:,j)]  = kfold_val(x, j);
        %[AIC(j), BIC(j)] = compute_IC(ave_val(j), j, len);
        gap(j) = abs(ave_train(j) - ave_val(j)) ./ abs(ave_train(j)) * 100;
        Tmodel(j, imageCounter) = toc;
    end
    LL_img(:,imageCounter) = ave_val;
    gap_img(:, imageCounter) = gap; 
    Ttotal(imageCounter) = toc(tstart);

    im(imageCounter) = {x};
    Rs(imageCounter) = R;
    Cs(imageCounter) = C;
    Ds(imageCounter) = D;
end
%%
for i = 1:4
    
    LL = LL_img(:,i);
    gap = gap_img(:,i);
    ideal_order = 0;
    disp('***************************')
    fprintf('\nSelecting the Model order for image %d:\n', i)
    %Using purely max likelihood:
    [max_LL, ideal_order] = max(LL);
    gap_idealLL = gap(ideal_order);
    [min_gap, gap_ind] = min(gap);
    fprintf('\nUsing the Max LL: \nThe ideal order is %d \nThe LL is %f\n', ideal_order, max_LL)
    fprintf('The performance gap for ideal order is: %f\n', gap_idealLL)
    best(i) = ideal_order;

end

%% build model on gaussian ideal_order

for j = 1:4
    x = im{j};
    R = Rs(j); C = Cs(j); D = Ds(j); 
    opts = statset('Display', 'final', 'MaxIter', 150);
    mdl = fitgmdist(x', best(j), Replicates=5, RegularizationValue=1e-5);
    posteriors = posterior(mdl, x');
    %CHECK:
    % Size: (n_pixels x K_optimal)
    % Each row sums to 1
    fprintf('\nPosteriors size: %d x %d\n', size(posteriors));
    fprintf('First pixel posteriors sum: %.4f\n', sum(posteriors(1,:)));
    %choose labels
    [~, labels] = max(posteriors, [], 2);

    labelImage = reshape(labels,R,C);
    figure(j), subplot(2, 1, 2)
    imshow(uint8(labelImage*255/best(j)));
    title(strcat({'Clustering with order = '},num2str(best(j))));
end




%% functions:
%k-means:
function [labels, centroids] = kmeans(x, d, K)
        centroids = x(:, randperm(length(x), K));
        converged = 0;
        SampleDistancesToCentroids = pdist2(centroids',x','euclidean');
        [~,labels] = min(SampleDistancesToCentroids,[],1);
       % unique(labels)
        while ~converged
            for l = 1:K
                centroids(:,l) = an(x(:,labels==l),2);
            end
            SampleDistancesToCentroids = pdist2(centroids',x','euclidean');
            [~,newlabels] = min(SampleDistancesToCentroids,[],1);
            converged = isempty(find(newlabels~=labels));
            labels = newlabels; % get ready for next iteration, in case not converged
        end
end
%% k-fold
%k-fold validation
function [ave_LL_val, ave_LL_test, param, LL_test] = kfold_val(x, order)
    %FROM kfoldMLP
    d = size(x,1);
    N = length(x);
    K = 10;

    % Divide the data set into K approximately-equal-sized partitions
    dummy = ceil(linspace(0,N,K+1));
    for k = 1:K
        indPartitionLimits(k,:) = [dummy(k)+1,dummy(k+1)];
    end
    %fprintf('\nModel Order %d\n with %d samples', order, N);
    for k = 1:K
        %fprintf('\nK-fold: %d', k)
        indValidate = [indPartitionLimits(k,1):indPartitionLimits(k,2)];
        xValidate = x(:, indValidate); % Using folk k as validation set

        if k == 1
            indTrain = [indPartitionLimits(k+1,1):N];
        elseif k == K
            indTrain = [1:indPartitionLimits(k-1,2)];
        else
            indTrain = [1:indPartitionLimits(k-1,2),indPartitionLimits(k+1,1):N];
        end

        xTrain = x(:,indTrain); % using all other folds as training set
        Ntrain = length(indTrain); 
        Nvalidate = length(indValidate);
        
        %find k-means initialization:
        [~, mu_x] = kmeans(xTrain, d, order);

        %use loglikelihood:
         [alpha, mu, sigma, LL_test(k), test_flag] = MOS(order, Ntrain, xTrain, mu_x);
       
        %calculate log-likelihood of the validate set:
        [LL_val(k), val_flag] = compute_LL(alpha, mu, sigma, xValidate, order);
       % fprintf('Validation LL: %1.4f\n', LL_val(k))
        
       %I used a flag to see when likelihood was 0, but when increasing
       %iterations, it became too much
       % if test_flag
       %     fprintf('test likelihood is 0 for model %d on fold %d\n', order, k)
       % end
       % if val_flag
       %     fprintf('validation likelihood is 0 for model %d on fold %d\n', order, k)
       % end
        if(k == 1) 
            a_best = alpha;
            mu_best = mu;
            sig_best = sigma;
            param = struct('a', a_best, 'mu', mu_best, 'cov', sig_best);
        elseif (LL_val(k) > LL_val(k-1))
            a_best = alpha;
            mu_best = mu;
            sig_best = sigma;
            param = struct('a', a_best, 'mu', mu_best, 'cov', sig_best);
        end
       % fprintf('Log-likelihood: %1.4f\n', err(k))
    end
    ind = find(isinf(LL_val));
    LL_val(ind) = [];
    ave_LL_test = mean(LL_test)/Ntrain;
    ave_LL_val = mean(LL_val)/Nvalidate;
   % fprintf('\n\nAverage val K-fold LL for order %d: %1.4f\n', order, ave_LL_val)
    %disp("------------------------------")
end    


%% MOS
function [alpha, mu, Sigma, LL_new, flag] = MOS(ord, N, x, mu)
    %Used code from EMfromGMM.m
    %initialize weights, mu, and sigma evenly
    flag = 0;
     d = size(x,1);
    alpha = ones(1,ord)/ord;
    Sigma = zeros(d, d, ord);
    for k = 1:ord
        Sigma(:,:,k) = eye(d);
    end

    epsilon = 1e-5;
    regWeight = 1e-6; % regularization parameter for covariance estimates
    t = 1;
    conv = 0;
    prob =  zeros(ord,N);
    while ~conv
      for l = 1:ord
          prob(l,:) = repmat(alpha(l),1,N).*evalGaussian(x,mu(:,l),Sigma(:,:,l));
      end

        prob(prob == 0) = 1e-10;

        %each col of plgivenx should add to 1
        plgivenx = prob./sum(prob,1);
        alphaN = mean(plgivenx,2);
        w = plgivenx./repmat(sum(plgivenx,2),1,N);
        muN = x*w';

      for l = 1:ord
        v = x-repmat(muN(:,l),1,N);
        u = repmat(w(l,:),d,1).*v;
        SigmaNew(:,:,l) = u*v' + regWeight*eye(d,d); % adding a small regularization term
      end
       
      %base convergence off of log likelihood:     
      [LL_old, flaga] = compute_LL(alpha, mu, Sigma, x, ord);
      [LL_new, flagb] = compute_LL(alphaN, muN, SigmaNew, x, ord);
      if (LL_new - LL_old) / abs(LL_old) < epsilon
          conv = 1;
          LL_test = max(LL_new, LL_old);
          %fprintf('\nConverged at iteration %d\n', t);
          %fprintf('Training LL: %1.4f\n', LL_test)
      end
      if conv && LL_test == LL_new
        alpha = alphaN; mu = muN; Sigma = SigmaNew;
        if flagb
            flag = 1;
        end
      elseif ~conv
        alpha = alphaN; mu = muN; Sigma = SigmaNew;
        t = t+1; 
      elseif conv && LL_test == LL_old
        if flagb
            flag = 1;
        end
        break;
      end
      %displayProgress(t,x,alpha,mu,Sigma);
    end
end

%% compute LL
function [likelihood, flag] = compute_LL(alpha, mu, Sigma, X, order)
    N = length(X);
    dens = zeros(N, order);
    flag = 0;
    for k = 1:order
        dens(:, k) = alpha(k) * evalGaussian(X, mu(:,k), Sigma(:,:,k));
        if(any(sum(dens, 2) == 0))
            %fprintf('\n***Gaussian eval is 0***\n')
        end
    end
    if sum(dens, 2) == 0
       % fprintf('\n***Poor fit! likelihood is 0! Log Likelihood will be -Inf***\n')
        flag = 1;
    end
    likelihood = sum(log(sum(dens, 2)));
end
