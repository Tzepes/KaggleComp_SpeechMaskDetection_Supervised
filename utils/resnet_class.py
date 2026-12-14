import torch
import torch.nn as nn

# Residual Block as used in ResNet architectures
 
class ResidualBlock(nn.Module): # nn.Module -> Base class for all neural network modules
    def __init__(self, in_channels, out_channels, stride = 1):
        super(ResidualBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.conv1 = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU())
        self.conv2 = nn.Sequential(
                        nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1),
                        nn.BatchNorm2d(out_channels))

        self.downsample_layer = None
        if self.stride != 1 or self.in_channels != self.out_channels:
            self.downsample_layer = nn.Sequential(
                            nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride, bias = False),
                            nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x # Save input for the skip connection
        F_x = self.conv1(x) # First layer: conv + BN + ReLU
        F_x = self.conv2(F_x) # Second layer: conv + BN
        if self.downsample_layer is not None: # If dimensions do not match, apply downsampling to the input
            residual = self.downsample_layer(x)
        F_x += residual # Add skip connection
        F_x = self.relu(F_x) # Final ReLU activation
        return F_x

class ResNetModel(nn.Module):
    def __init__(self, model_name="ResNet18", model_number = 18, num_channels=1, num_feats=64): 
        super(ResNetModel, self).__init__()
        self.name=model_name
        self.num_blocks=8 # default of 8 residual blocks  
        self.model_number_type = model_number # resnet 18 and 34 have different configurations of residual blocks
        self.residual_configuration = [2, 2, 2, 2]
        self.supported_configs = [18, 34]

        if(self.model_number_type == self.supported_configs[0]):
            self.residual_configuration = [2, 2, 2, 2]
        elif(self.model_number_type == self.supported_configs[1]):
            self.residual_configuration = [3, 4, 6, 3]
        else:
            raise Exception(f"Currently, only supported configs are ResNets: {self.supported_configs}, add another configuration to use it.")

        # 7x7 convolution of stride
        self.input_convolution = nn.Conv2d(in_channels=num_channels, out_channels=num_feats, kernel_size=3, stride=1, padding=1)

        self.BN = nn.BatchNorm2d(num_feats)
        self.relu = nn.ReLU()


        self.resBlocks_64 = nn.Sequential(
            *[ResidualBlock(64, 64, stride = 1) for _ in range(self.residual_configuration[0])]
        )

        self.resBlock_64_128 = ResidualBlock(64, 128, stride = 2)
        self.resBlocks_128 = nn.Sequential(
            *[ResidualBlock(128, 128, stride = 1) for _ in range(self.residual_configuration[1] - 1)]
        )

        self.resBlock_128_256 = ResidualBlock(128, 256, stride = 2)
        self.resBlocks_256 = nn.Sequential(
            *[ResidualBlock(256, 256, stride = 1) for _ in range(self.residual_configuration[2] - 1)]
        )

        self.resBlock_256_512 = ResidualBlock(256, 512, stride = 2)
        self.resBlocks_512 = nn.Sequential(
            *[ResidualBlock(512, 512, stride = 1) for _ in range(self.residual_configuration[3] - 1)]
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1) # 1 so we take the entire dimension

        self.fc_layer = nn.Linear(512, 2)


    def forward(self, x):
        # input_convolution of 3x3 and a stride of 1, the inputs are too small for a 7x7 conv as in the paper
        x = self.input_convolution(x)
        x = self.BN(x)
        x = self.relu(x)

        # sequential(residual blocks * num_blocks)
        x = self.resBlocks_64(x)

        x = self.resBlock_64_128(x)
        x = self.resBlocks_128(x)

        x = self.resBlock_128_256(x)
        x = self.resBlocks_256(x)

        x = self.resBlock_256_512(x)
        x = self.resBlocks_512(x)
        # adaptive pooling -> gives the output size result with one givem tuple (H, W), or a square image of input size S
        x = self.global_avg_pool(x)
        # fc layer
        x = torch.flatten(x, start_dim=1)
        x = self.fc_layer(x)

        return x