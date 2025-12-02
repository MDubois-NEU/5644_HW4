function [data] = hw4data(N)

    r_neg = 2;
    r_pos = 4;
    sig = 1; noise = sig*randn(N,2);
    prior = 0.5;
    label = zeros(1,N);
    u = rand(1,N); 
    label(u<=prior)=1;
    hotlabel = label; 
    label(hotlabel == 0) = -1;

    theta = unifrnd(-pi, pi, N, 1);
    r_vec = zeros(N, 1); r_vec(label == 1) = r_pos; r_vec(label == -1) = r_neg;

    data_x = r_vec .* [cos(theta), sin(theta)];
    data_x = data_x + noise;
    pos_data = data_x(label ==1,:);
    neg_data = data_x(label ==-1,:);

    data = struct('x', data_x, 'pos', pos_data,'neg', neg_data, 'label', label, 'hot', hotlabel);

end
