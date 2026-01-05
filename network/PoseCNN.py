import torch
import torch.nn as nn
import pytorch_lightning as pl
import torchvision.models as models

import mlflow


def conv(in_channels, out_channels, kernel_size=3, stride=1, relu=True):
    if relu:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=(kernel_size-1)//2, bias=True),
            nn.ReLU(inplace=True)
        )
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=(kernel_size-1)//2, bias=True)

def upsample(scale_factor):
    return nn.Upsample(scale_factor=scale_factor, mode='bilinear')

class PoseCNN(pl.LightningModule):
    def __init__(self, num_classes=10, num_units=64, rgbd_input=False):
        super(PoseCNN, self).__init__()

        self.num_classes = num_classes
        self.num_units = num_units

        # only use the feature extractor part of VGG16
        vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES)
        features = vgg16.features[:30] # up to conv5_3 in vgg16

        if rgbd_input: # if true the input will have 6 channels rgb + xyz
            conv0 = conv(6, 64, kernel_size=3, relu=False)
            conv0.weight.data[:, :3, :, :] = features[0].weight.data
            conv0.weight.data[:, 3:, :, :] = features[0].weight.data
            conv0.bias.data = features[0].bias.data
            features[0] = conv0

        self.feature_extractor = nn.ModuleList(features)
        self.classifier = vgg16.classifier[:-1] # remove last layer (softmax we will add our own)

        # freeze all the convolution layers in the feature extractor
        for i in [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]:
            self.feature_extractor[i].weight.requires_grad = False
            self.feature_extractor[i].bias.requires_grad = False

        # semantic segmentation head
        ## embedding stage
        ### conv4_3 has 512 channels 1/8 size of the original image
        #### convolution with 64 filters
        self.seg_embedding_conv4_3 = conv(512, self.num_units, kernel_size=1, relu=True)
        ### conv5_3 has 512 channels 1/16 size of the original image
        #### convolution with 64 filters
        self.seg_embedding_conv5_3 = conv(512, self.num_units, kernel_size=1, relu=True)
        #### deconvolution to upsample to 1/8 size
        self.upsample_conv5_3 = upsample(scale_factor=2)

        self.dropout = nn.Dropout()
        ### sum up the two 1/8 size feature maps
        ### upsampling stage by 8 times to the original image size
        self.upsample_final = upsample(scale_factor=8)
        ### final convolution to get the num_classes score map 
        self.seg_final_conv = conv(self.num_units, self.num_classes, kernel_size=1, relu=True)

        # per class translation estimation head 
        # This stage uses 2*num_units feature maps from the segmentation head since 
        # output of this stage predicts three values per class label as ouput
        # on this part we do not use any relu since the network predicts 
        # the distance from the center of the object per pixel, hence might also be negative
        # depending on the pixel location with respect to the object center
        self.vertex_embedding_conv4_3 = conv(512, 2*self.num_units, kernel_size=1, relu=False)
        self.vertex_embedding_conv5_3 = conv(512, 2*self.num_units, kernel_size=1, relu=False)
        self.vertex_final_conv = conv(2*self.num_units, 3*self.num_classes, kernel_size=1, relu=False)

        self.segmentation_softmax = nn.Softmax(dim=1)



    def forward(self, x):

        for layer in self.feature_extractor:
            x = layer(x)
            if layer == self.feature_extractor[22]: # conv4_3 (conv4_3 + relu)
                conv4_3_feat = x
            if layer == self.feature_extractor[29]: # conv5_3 (conv5_3 + relu)
                conv5_3_feat = x

        # semantic segmentation head
        conv4_3_emb = self.seg_embedding_conv4_3(conv4_3_feat)
        conv5_3_emb = self.seg_embedding_conv5_3(conv5_3_feat)
        conv5_3_emb_upsampled = self.upsample_conv5_3(conv5_3_emb)
        fused_feat = self.dropout(conv4_3_emb + conv5_3_emb_upsampled)
        upsampled_fused_feat = self.upsample_final(fused_feat) # original image size
        segmentation_output_logits = self.seg_final_conv(upsampled_fused_feat) # before softmax layer

        # translation regression head
        conv4_3_vertex_emb = self.vertex_embedding_conv4_3(conv4_3_feat)
        conv5_3_vertex_emb = self.vertex_embedding_conv5_3(conv5_3_feat)
        conv5_3_vertex_emb_upsampled = self.upsample_conv5_3(conv5_3_vertex_emb)
        vertex_fused_feat = self.dropout(conv4_3_vertex_emb + conv5_3_vertex_emb_upsampled)
        upsampled_vertex_fused_feat = self.upsample_final(vertex_fused_feat) # original image size
        center_offset_output = self.vertex_final_conv(upsampled_vertex_fused_feat) # B x (3*num_classes) x H x W

        # Hough voting
        # uses the segmentation mask [0,.., C-1](BxHxW) and center offset output (B x (3*num_classes) x H x W)
        seg_prob = self.segmentation_softmax(segmentation_output_logits)
        seg_mask = torch.argmax(seg_prob, dim=1) # B x H x W

        # rotation and bbox regression head

        return segmentation_output_logits
    
    def training_step(self, batch, batch_idx):
        img, mask = batch
        logits = self(img)

        # segmentation head loss
        # we have to apply weighted cross entropy loss here
        # since i have foreground background imbalance, i might change this to focal loss later



        if(self.loss_name == "dice"):
            # expects long Tensor
            y = y.long()
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss)
        print(f"Batch_idx: {batch_idx}, train_loss: {loss}")
        return loss

    def predict_step(self, batch, batch_idx):
        images = batch  
        preds = self(images)
        print(f"Processing batch {batch_idx}")
        return preds

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        if(self.loss_name == "dice"):
            # expects long Tensor
            y = y.long()
        loss = self.loss_fn(logits, y)
        self.log("val_loss", loss)
        print(f"Batch_idx: {batch_idx}, validation_loss: {loss}")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

        

