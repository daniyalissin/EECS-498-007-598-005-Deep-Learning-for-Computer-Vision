"""
Implements a style transfer in PyTorch.
WARNING: you SHOULD NOT use ".to()" or ".cuda()" in each implementation block.
"""

import torch
import torch.nn as nn
from a6_helper import *

def hello():
  """
  This is a sample function that we will try to import and run to ensure that
  our environment is correctly set up on Google Colab.
  """
  print('Hello from style_transfer.py!')

def content_loss(content_weight, content_current, content_original):
    """
    Compute the content loss for style transfer.
    
    Inputs:
    - content_weight: Scalar giving the weighting for the content loss.
    - content_current: features of the current image; this is a PyTorch Tensor of shape
      (1, C_l, H_l, W_l).
    - content_original: features of the content image, Tensor with shape (1, C_l, H_l, W_l).

    Returns:
    - scalar content loss
    """
    ############################################################################
    # TODO: Compute the content loss for style transfer.                       #
    ############################################################################
    # Replace "pass" statement with your code
    c = content_current.shape[1]
    m = content_current.shape[2] * content_current.shape[3]
    
    # F = content_current.squeeze(0).reshape(c, m) #(C, M)
    # P = content_original.squeeze(0).reshape(c, m) #(C, M)
    # content_loss = content_weight * torch.sum((F-P).pow(2))
    content_loss = content_weight * torch.sum((content_current-content_original).pow(2))
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return content_loss

def gram_matrix(features, normalize=True):
    """
    Compute the Gram matrix from features.
    
    Inputs:
    - features: PyTorch Tensor of shape (N, C, H, W) giving features for
      a batch of N images.
    - normalize: optional, whether to normalize the Gram matrix
        If True, divide the Gram matrix by the number of neurons (H * W * C)
    
    Returns:
    - gram: PyTorch Tensor of shape (N, C, C) giving the
      (optionally normalized) Gram matrices for the N input images.
    """
    gram = None
    ############################################################################
    # TODO: Compute the Gram matrix from features.                             #
    # Don't forget to implement for both normalized and non-normalized version #
    ############################################################################
    # Replace "pass" statement with your code
    n = features.shape[0]
    c = features.shape[1]
    m = features.shape[2] * features.shape[3]
    
    F = features.reshape(n, c, m) #(C, M)
    
    gram = torch.bmm(F, F.permute(0, 2, 1))
    
    if normalize:
        gram /= c*m
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return gram


def style_loss(feats, style_layers, style_targets, style_weights):
    """
    Computes the style loss at a set of layers.
    
    Inputs:
    - feats: list of the features at every layer of the current image, as produced by
      the extract_features function.
    - style_layers: List of layer indices into feats giving the layers to include in the
      style loss.
    - style_targets: List of the same length as style_layers, where style_targets[i] is
      a PyTorch Tensor giving the Gram matrix of the source style image computed at
      layer style_layers[i].
    - style_weights: List of the same length as style_layers, where style_weights[i]
      is a scalar giving the weight for the style loss at layer style_layers[i].
      
    Returns:
    - style_loss: A PyTorch Tensor holding a scalar giving the style loss.
    """
    ############################################################################
    # TODO: Computes the style loss at a set of layers.                        #
    # Hint: you can do this with one for loop over the style layers, and       #
    # should not be very much code (~5 lines).                                 #
    # You will need to use your gram_matrix function.                          #
    ############################################################################
    # Replace "pass" statement with your code
    style_loss = 0
    for idx, value in enumerate(style_layers):
        G = gram_matrix(feats[value])
        style_loss += style_weights[idx] * torch.sum((G - style_targets[idx])**2)
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return style_loss

def tv_loss(img, tv_weight):
    """
    Compute total variation loss.
    
    Inputs:
    - img: PyTorch Variable of shape (1, 3, H, W) holding an input image.
    - tv_weight: Scalar giving the weight w_t to use for the TV loss.
    
    Returns:
    - loss: PyTorch Variable holding a scalar giving the total variation loss
      for img weighted by tv_weight.
    """
    ############################################################################
    # TODO: Compute total variation loss.                                      #
    # Your implementation should be vectorized and not require any loops!      #
    ############################################################################
    # Replace "pass" statement with your code
    img_h = img[:, :, :-1, :]
    img_h = torch.cat((torch.zeros(img.shape[0], img.shape[1], 1, img.shape[3]), img_h), dim=2)
    img_w = img[:, :, :, :-1]
    img_w = torch.cat((torch.zeros(img.shape[0], img.shape[1], img.shape[2], 1), img_w), dim=3)
    img_h1 = img.clone()
    img_w1 = img.clone()
    img_h1[:, :, 0, :] = 0
    img_w1[:, :, :, 0] = 0
    loss = tv_weight * (torch.sum((img_h1-img_h)**2) + torch.sum((img_w1-img_w)**2))
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return loss

def guided_gram_matrix(features, masks, normalize=True):
    """
    Inputs:
    - features: PyTorch Tensor of shape (N, R, C, H, W) giving features for
      a batch of N images.
    - masks: PyTorch Tensor of shape (N, R, H, W)
    - normalize: optional, whether to normalize the Gram matrix
        If True, divide the Gram matrix by the number of neurons (H * W * C)
    
    Returns:
    - gram: PyTorch Tensor of shape (N, R, C, C) giving the
      (optionally normalized) guided Gram matrices for the N input images.
    """
    guided_gram = None
    ##############################################################################
    # TODO: Compute the guided Gram matrix from features.                        #
    # Apply the regional guidance mask to its corresponding feature and          #
    # calculate the Gram Matrix. You are allowed to use one for-loop in          #
    # this problem.                                                              #
    ##############################################################################
    # Replace "pass" statement with your code
    n = features.shape[0]
    r = features.shape[1]
    c = features.shape[2]
    m = features.shape[3]*features.shape[4]
    
    F = features.permute(2, 0, 1, 3, 4)
    F_masked = torch.empty_like(F)
    for i in range(c):
        F_masked[i] = F[i]*masks
        
    F_masked = F_masked.permute(1, 2, 0, 3, 4).reshape(n, r, c, m) # (N, R, C, H, W) -> (N, R, C, M)
    F_masked_t = torch.transpose(F_masked, 2, 3)
    # gram = torch.bmm(F, F.permute(0, 2, 1))
    guided_gram = F_masked@F_masked_t

    if normalize:
        guided_gram /= c*m
  
    ##############################################################################
    #                               END OF YOUR CODE                             #
    ##############################################################################
    return guided_gram

def guided_style_loss(feats, style_layers, style_targets, style_weights, content_masks):
    """
    Computes the style loss at a set of layers.
    
    Inputs:
    - feats: list of the features at every layer of the current image, as produced by
      the extract_features function.
    - style_layers: List of layer indices into feats giving the layers to include in the
      style loss.
    - style_targets: List of the same length as style_layers, where style_targets[i] is
      a PyTorch Tensor giving the guided Gram matrix of the source style image computed at
      layer style_layers[i].
    - style_weights: List of the same length as style_layers, where style_weights[i]
      is a scalar giving the weight for the style loss at layer style_layers[i].
    - content_masks: List of the same length as feats, giving a binary mask to the
      features of each layer.
      
    Returns:
    - style_loss: A PyTorch Tensor holding a scalar giving the style loss.
    """
    ############################################################################
    # TODO: Computes the guided style loss at a set of layers.                 #
    ############################################################################
    # Replace "pass" statement with your code
    style_loss = 0
    for idx, value in enumerate(style_layers):
        G = guided_gram_matrix(feats[value], content_masks[value])
        style_loss += style_weights[idx] * torch.sum((G - style_targets[idx])**2)
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return style_loss