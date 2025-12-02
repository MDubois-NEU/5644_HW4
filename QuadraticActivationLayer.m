classdef QuadraticActivationLayer < nnet.layer.Layer
    
    properties (Learnable)
        Alpha  % Coefficient for x^2 term
        Beta   % Coefficient for x term
        Delta
        Gamma  % Bias term
    end
    
    methods
        function layer = QuadraticActivationLayer(name)
            % Constructor
            if nargin < 1
                name = 'quadratic';
            end
            layer.Name = name;
            layer.Description = "Quadratic activation: alpha*x^2 + beta*x + gamma";
            
            % Initialize learnable parameters (scalar values work for any P)
            layer.Delta = randn;
            layer.Alpha = randn;
            layer.Beta = randn;
            layer.Gamma = randn;
        end
        
        function Z = predict(layer, X)
            % Forward pass: f(x) = alpha*x^2 + beta*x + gamma
            Z = layer.Delta .* X.^3 + layer.Alpha .* X.^2 + layer.Beta .* X + layer.Gamma;
        end
        
        function [dLdX, dLdDelta, dLdAlpha, dLdBeta, dLdGamma] = backward(layer, X, ~, dLdZ, ~)
            % Backward pass - compute gradients
            % df/dx = 2*alpha*x + beta
            dLdX = dLdZ .* (3 * layer.Delta .* X.^2 + 2 * layer.Alpha .* X + layer.Beta);
            
            % Gradients for learnable parameters
            dLdDelta = sum(dLdZ .* X.^3, 'all');
            dLdAlpha = sum(dLdZ .* X.^2, 'all');
            dLdBeta = sum(dLdZ .* X, 'all');
            dLdGamma = sum(dLdZ, 'all');
        end
    end
end