import math
from typing import Dict, List, Optional, Tuple
import warnings

import torch
from torch import nn
import torch.nn.functional as F

class NonNegativeLinear(nn.Module):
    """
    A PyTorch module for a linear layer with non-negative weights.

    This module applies a linear transformation to the incoming data: `y = xA^T + b`.
    The weights of the transformation are constrained to be non-negative, making this
    module particularly useful in models where negative weights may not be appropriate.

    Attributes:
        in_features (int): The number of features in the input tensor.
        out_features (int): The number of features in the output tensor.
        weight (torch.Tensor): The weight parameter of the module, constrained to be non-negative.
        bias (torch.Tensor, optional): The bias parameter of the module.

    Args:
        in_features (int): The number of features in the input tensor.
        out_features (int): The number of features in the output tensor.
        bias (bool, optional): If True, the layer will include a learnable bias. Default: True.
        device (optional): The device (CPU/GPU) on which to perform computations.
        dtype (optional): The data type for the parameters (e.g., float32).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the NonNegativeLinear module.

        Args:
            input (torch.Tensor): The input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: The output tensor of shape (batch_size, out_features).
        """
        return nn.functional.linear(input, torch.relu(self.weight), self.bias)


class LinearLayerWithoutNegativeConnections(nn.Module):
    r"""
    Custom Linear Layer where each output class is connected to a specific subset of input features.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        bias: If set to ``False``, the layer will not learn an additive bias.
            Default: ``True``
        device: the device of the module parameters. Default: ``None``
        dtype: the data type of the module parameters. Default: ``None``

    Shape:
        - Input: :math:`(*, H_{in})` where :math:`*` means any number of
          dimensions including none and :math:`H_{in} = \text{in_features}`.
        - Output: :math:`(*, H_{out})` where all but the last dimension
          are the same shape as the input and :math:`H_{out} = \text{out_features}`.

    Attributes:
        weight: the learnable weights of the module of shape
            :math:`(\text{out_features}, \text{features_per_output_class})`.
        bias: the learnable bias of the module of shape :math:`(\text{out_features})`.
              If :attr:`bias` is ``True``, the values are initialized from
              :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})` where
              :math:`k = \frac{1}{\text{features_per_output_class}}`
    """

    __constants__ = ["in_features", "out_features", "bias"]
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        non_negative: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.non_negative = non_negative

        # Calculate the number of features per output class
        self.features_per_output_class = in_features // out_features

        print(self.in_features, self.out_features, self.features_per_output_class)

        # Ensure input size is divisible by the output size
        assert (
            in_features % out_features == 0
        ), "in_features must be divisible by out_features"

        # Define weights and biases
        self.weight = nn.Parameter(
            torch.empty(
                (out_features, self.features_per_output_class), **factory_kwargs
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        # Initialize weights and biases
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Initialize the weights and biases.
        Weights are initialized using Kaiming uniform initialization.
        Biases are initialized using a uniform distribution.
        """
        # Kaiming uniform initialization for the weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:
            # Calculate fan-in and fan-out values
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)

            # Uniform initialization for the biases
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the custom linear layer.

        Args:
            input (Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            Tensor: Output tensor of shape (batch_size, out_features).
        """
        batch_size = input.size(0)
        # Reshape input to (batch_size, out_features, features_per_output_class)
        reshaped_input = input.view(
            batch_size, self.out_features, self.features_per_output_class
        )

        # Apply ReLU to weights if non_negative_last_layer is True
        weight = torch.relu(self.weight) if self.non_negative else self.weight

        # Perform batch matrix multiplication and add bias
        output = torch.einsum("bof,of->bo", reshaped_input, weight)

        if self.bias is not None:
            output += self.bias

        return output

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Prototypical(nn.Module):
    def __init__(
        self,
        num_prototypes: 100,
        channels_prototypes: int,
        h_prototypes: 1, 
        w_prototypes: 1,
        num_classes: int,
        topk_k: int = 1,
        margin: Optional[float] = None,
        init_weights: bool = True,
        # init_weights: bool = False,
        add_on_layers_type: str = "upsample",
        incorrect_class_connection: Optional[float] = None,
        correct_class_connection: float = 1,
        bias_last_layer: Optional[float] = -2.0,
        #bias_last_layer: Optional[float] = None,
        non_negative_last_layer: bool = False,
        embedded_spectrogram_height: Optional[int] = None,
    ) -> None:
        """
        PPNet is a class that implements the Prototypical Part Network (ProtoPNet) for prototype-based classification.

        Args:
            backbone_model (nn.Module): A PyTorch model to use as a base architecture for the PPNet.
            prototype_shape (Tuple[int, int, int, int]): A tuple representing the shape of the prototypes in the PPNet,
                as (number of prototypes, number of channels, prototype height, prototype width).
            num_classes (int): The number of classes in the classification task.
            topk_k (int): The number of top prototype activations to consider during training (default=1).
            margin (Optional[float]): The margin to use for subtractive margin cross entropy. (default=None).
            init_weights (bool): A boolean indicating whether to initialize the weights of the PPNet (default=True).
            add_on_layers_type (str): A string indicating the type of additional layers to add to the base architecture,
                can be 'bottleneck', 'identity', or 'upsample' (default='bottleneck').
            incorrect_class_connection (float): A float value incorrect class connections are initialized to
            (default=-1).

         Raises:
            ValueError: Raises an error if the number of prototypes is not evenly divisible by the number
             of classes, i.e. there are not the same number of prototypes for each class.
        """

        super().__init__()
        #change so that it must not be calculated before
        num_prototypes = 20
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes * self.num_classes        
        self.prototype_shape = (
            self.num_prototypes,
            channels_prototypes,
            h_prototypes,
            w_prototypes,
        )
        #self.num_prototypes = num_prototypes
        self.num_prototypes_after_pruning = None
        self.margin = margin
        self.relu_on_cos = True
        self.incorrect_class_connection = -0.5
        #self.incorrect_class_connection = None
        self.correct_class_connection = 1
        self.input_vector_length = 64
        self.n_eps_channels = 2
        self.epsilon_val = 1e-4
        self.topk_k = topk_k
        self.bias_last_layer = 0
        self.non_negative_last_layer = False
        self.embedded_spectrogram_height = embedded_spectrogram_height


        self.dropout_p = 0
        if self.dropout_p > 0:
            # Masks complete prototype channels at once
            self.prototype_dropout = nn.Dropout(p=self.dropout_p)

        if self.bias_last_layer:
            self.use_bias_last_layer = True
        else:
            self.use_bias_last_layer = False

        self.prototype_class_identity = None
        self.num_prototypes_per_class = None

        # Checking the number of prototypes
        if self.num_prototypes % self.num_classes != 0:
            warnings.warn(
                "Number of prototypes is not evenly divisible by the number of classes.",
                UserWarning,
            )
        else:
            # Calculate the number of prototypes per class
            self.num_prototypes_per_class = self.num_prototypes // self.num_classes
            print(self.num_prototypes_per_class)

            # Create a 1D tensor where each element represents the class index
            self.prototype_class_identity = (
                torch.arange(self.num_prototypes) // self.num_prototypes_per_class
            )

        # for j in range(self.num_prototypes):
        #    self.prototype_class_identity[j, j // self.num_prototypes_per_class] = 1

        # this has to be named backbone_model to allow the precise loading
        #self.backbone_model = backbone_model

        self._setup_add_on_layers(add_on_layers_type=add_on_layers_type)

        self.prototype_vectors = nn.Parameter(
            torch.rand(self.prototype_shape), requires_grad=True
        )

        if self.embedded_spectrogram_height:
            # Initialize the frequency weights with a large positive value of 3.0 so that sigmoid(frequency_weights) is close to 1.
            self.frequency_weights = nn.Parameter(
                torch.full(
                    (
                        self.num_prototypes,
                        self.embedded_spectrogram_height,
                    ),
                    3.0,
                )
            )
        else:
            self.frequency_weights = None

        if self.incorrect_class_connection:
            if self.non_negative_last_layer:
                self.last_layer = NonNegativeLinear(
                    self.num_prototypes, self.num_classes, bias=self.use_bias_last_layer
                ) # kann nur charakteristische prototypen lernen (im pipnet paper)
            else:
                self.last_layer = nn.Linear(
                    self.num_prototypes, self.num_classes, bias=self.use_bias_last_layer
                )
        else:
            self.last_layer = LinearLayerWithoutNegativeConnections(
                in_features=self.num_prototypes,
                out_features=self.num_classes,
                non_negative=self.non_negative_last_layer,
            )

        self.last_layer = nn.Linear(self.num_prototypes,
                                    self.num_classes,
                                    bias=False)

        nn.init.kaiming_uniform_(self.last_layer.weight, a=5**0.5)

        # nn.init.constant_(self.last_layer.bias, 1.0)
        #nn.init.zeros_(self.last_layer.bias)

        if init_weights:
            self._initialize_weights()

    def _setup_add_on_layers(self, add_on_layers_type: str):
        """
        Configures additional layers based on the backbone model architecture and the specified add_on_layers_type.

        Args:
            add_on_layers_type (str): Type of additional layers to add. Can be 'identity' or 'upsample'.
        """

        if add_on_layers_type == "identity":
            self.add_on_layers = nn.Sequential(nn.Identity())
        elif add_on_layers_type == "upsample":
            self.add_on_layers = nn.Upsample(scale_factor=2, mode="bilinear")
        else:
            raise NotImplementedError(
                f"The add-on layer type {add_on_layers_type} isn't implemented yet."
            )

    def conv_features(self, features: torch.Tensor) -> torch.Tensor:
        """
        Takes an input tensor and passes it through the backbone model to extract features.
        Then, it passes them through the additional layers to produce the output tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after passing through the backbone model and additional layers.
        """
        # Extract features using the backbone model
        #features = self.backbone_model(x)
        features = features

        # The features must be a 4D tensor of shape (batch size, channels, height, width)
        if features.dim() == 3:
            features.unsqueeze_(0)

        # Pass the features through additional layers
        output = self.add_on_layers(features) # 64, 1024, 16, 64

        return output

    def l1_activation(self, x: torch.Tensor,
                    prototypes_of_wrong_class: Optional[torch.Tensor] = None
                    ) -> Tuple[torch.Tensor, torch.Tensor]:

        # ------------------------------------------------------------
        # 1. squared ‖x_patch‖ : use a sliding window to match H′×W′
        # ------------------------------------------------------------
        x_sq = x ** 2
        # build a 1×C×h×w kernel of 1s on the fly (same size as a prototype)
        ones = torch.ones(1, x.size(1),
                        self.prototype_vectors.size(2),
                        self.prototype_vectors.size(3),
                        device=x.device)
        x_norm_sq = nn.functional.conv2d(x_sq, ones)          # (B,1,H′,W′)

        # ------------------------------------------------------------
        # 2. squared ‖p‖ : one scalar per prototype, then reshape
        # ------------------------------------------------------------
        p_norm_sq = self.prototype_vectors.pow(2).sum((1, 2, 3), keepdim=False)  # (P,)
        p_norm_sq = p_norm_sq.view(1, -1, 1, 1)                                  # (1,P,1,1)

        # ------------------------------------------------------------
        # 3. dot product x·p for every patch (already has shape B×P×H′×W′)
        # ------------------------------------------------------------
        dot_product = nn.functional.conv2d(x, self.prototype_vectors)            # (B,P,H′,W′)

        # ------------------------------------------------------------
        # 4. squared L2 distance  d = ‖x‖² + ‖p‖² − 2 x·p
        # ------------------------------------------------------------
        d = x_norm_sq + p_norm_sq - 2 * dot_product
        d = torch.clamp(d, min=0.0)

        # ------------------------------------------------------------
        # 5. similarity   s = log((d+1)/(d+ε))
        # ------------------------------------------------------------
        similarity = torch.log((d + 1.0) / (d + self.epsilon_val))

        # global max-pool over spatial dims →  (B, P)
        marginless_activations = similarity.amax(dim=(2, 3))

        # optional subtractive margin
        if self.margin is None or not self.training or prototypes_of_wrong_class is None:
            activations = marginless_activations
        else:
            wrong_margin = (prototypes_of_wrong_class * self.margin)  # (B,P)
            activations = marginless_activations - wrong_margin

        return activations, marginless_activations


    def cos_activation(
        self,
        x: torch.Tensor,
        prototypes_of_wrong_class: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the cosine activation between input tensor x and prototype vectors.

        Parameters:
        -----------
        x : torch.Tensor
            Input tensor with shape (batch_size, num_channels, height, width).
        prototypes_of_wrong_class : Optional[torch.Tensor]
            Tensor containing the prototypes of the wrong class with shape (batch_size, num_prototypes).

        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]
            A tuple containing:
            - activations: The cosine activations with potential margin adjustments.
            - marginless_activations: The cosine activations without margin adjustments.
        """
        input_vector_length = self.input_vector_length
        normalizing_factor = (
            self.prototype_shape[-2] * self.prototype_shape[-1]
        ) ** 0.5

        # Pre-allocate epsilon channels on the correct device for input tensor x
        epsilon_channel_x = torch.full(
            (x.shape[0], self.n_eps_channels, x.shape[2], x.shape[3]),
            self.epsilon_val,
            device=x.device,
            requires_grad=False,
        )
        x = torch.cat((x, epsilon_channel_x), dim=-3)

        # Normalize x
        x_length = torch.sqrt(torch.sum(x**2, dim=-3, keepdim=True) + self.epsilon_val)
        x_normalized = (input_vector_length * x / x_length) / normalizing_factor

        # Pre-allocate epsilon channels for prototypes on the correct device
        epsilon_channel_p = torch.full(
            (
                self.prototype_shape[0],
                self.n_eps_channels,
                self.prototype_shape[2],
                self.prototype_shape[3],
            ),
            self.epsilon_val,
            device=self.prototype_vectors.device,
            requires_grad=False,
        )
        appended_protos = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=-3)

        # Normalize prototypes
        prototype_vector_length = torch.sqrt(
            torch.sum(appended_protos**2, dim=-3, keepdim=True) + self.epsilon_val
        )
        normalized_prototypes = appended_protos / (
            prototype_vector_length + self.epsilon_val
        )
        normalized_prototypes /= normalizing_factor

        # Compute activations using convolution
        activations_dot = nn.functional.conv2d(x_normalized, normalized_prototypes)
        marginless_activations = activations_dot / (input_vector_length * 1.01)

        if self.frequency_weights is not None:
            # Apply sigmoid to frequency weights. s.t. weights are between 0 and 1.
            freq_weights = torch.sigmoid(self.frequency_weights)

            # Multiply each prototype's frequency response by the corresponding weights
            marginless_activations = marginless_activations * freq_weights[:, :, None]

        if (
            self.margin is None
            or not self.training
            or prototypes_of_wrong_class is None
        ):
            activations = marginless_activations
        else:
            # Apply margin adjustment for wrong class prototypes
            wrong_class_margin = (prototypes_of_wrong_class * self.margin).view(
                x.size(0), self.prototype_vectors.size(0), 1, 1
            )
            wrong_class_margin = wrong_class_margin.expand(
                -1, -1, activations_dot.size(-2), activations_dot.size(-1)
            )
            penalized_angles = (
                torch.acos(activations_dot / (input_vector_length * 1.01))
                - wrong_class_margin
            )
            activations = torch.cos(torch.relu(penalized_angles))

        if self.relu_on_cos:
            # Apply ReLU activation on the cosine values
            activations = torch.relu(activations)
            marginless_activations = torch.relu(marginless_activations)

        return activations, marginless_activations

    def prototype_activations(
        self,
        x: torch.Tensor,
        prototypes_of_wrong_class: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Compute the prototype activations for a given input tensor.

        Args:
        - x (torch.Tensor): The raw input tensor with shape (batch_size, num_channels, height, width).
        - prototypes_of_wrong_class (Optional[torch.Tensor]): The prototypes of the wrong classes that are needed
            when using subtractive margins. Defaults to None.

        Returns:
            Tuple[torch.Tensor, List[torch.Tensor]]:
            - activations: A tensor containing the prototype activations.
            - a list containing:
                - marginless_activations: A tensor containing the activations before applying subtractive margin.
                - conv_features: A tensor containing the convolutional features.
        """
        # Compute convolutional features
        # in: 64, 1024, 8, 32
        conv_features = self.conv_features(x)

        # Compute cosine activations
        activations, marginless_activations = self.cos_activation(
            conv_features,
            prototypes_of_wrong_class=prototypes_of_wrong_class,
        )

        return activations, [marginless_activations, conv_features]

    def forward(
        self,
        x: torch.Tensor,
        prototypes_of_wrong_class: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass of the PPNet model.

        Args:
        - x (torch.Tensor): Input tensor with shape (batch_size, num_channels, height, width).
        - prototypes_of_wrong_class (Optional[torch.Tensor]): The prototypes of the wrong classes that are needed
            when using subtractive margins. Defaults to None.

        Returns:
            Tuple[torch.Tensor, List[torch.Tensor]]:
            - logits: A tensor containing the logits for each class in the model.
            - a list containing:
                - mean_activations: A tensor containing the mean of the top-k prototype activations.
                (in evaluation mode k is always 1)
                - marginless_logits: A tensor containing the logits for each class in the model, calculated using the
                marginless activations.
                - conv_features: A tensor containing the convolutional features.
                - marginless_max_activations: A tensor containing the max-pooled marginless activations.

        """
        activations, additional_returns = self.prototype_activations(
            x, prototypes_of_wrong_class=prototypes_of_wrong_class
        )
        marginless_activations = additional_returns[0]
        conv_features = additional_returns[1]

        # Set topk_k based on training mode: use predefined value if training, else 1 for evaluation
        if self.training:
            topk_k = self.topk_k
        else:
            topk_k = 1

        # Reshape activations to combine spatial dimensions: (batch_size, num_prototypes, height*width)
        activations = activations.view(activations.shape[0], activations.shape[1], -1)

        # Perform top-k pooling along the combined spatial dimension
        # For topk_k=1, this is equivalent to global max pooling
        topk_activations, _ = torch.topk(activations, topk_k, dim=-1)
        #print(topk_activations.shape)

        # Calculate the mean of the top-k activations for each channel: (batch_size, num_channels)
        # If topk_k=1, this mean operation does nothing since there's only one value.
        mean_activations = torch.mean(topk_activations, dim=-1)

        if self.training and self.dropout_p > 0:
            mean_activations = self.prototype_dropout(mean_activations)

        # marginless_max_activations = nn.functional.max_pool2d(
        #     marginless_activations,
        #     kernel_size=(
        #         marginless_activations.size()[2],
        #         marginless_activations.size()[3],
        #     ),
        # )
        # marginless_max_activations = marginless_max_activations.view(
        #     -1, self.num_prototypes
        # )

        logits = self.last_layer(mean_activations)
       # marginless_logits = self.last_layer(marginless_max_activations)
        return logits

    def push_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        This method is needed for the pushing operation.

        Args:
        - x (torch.Tensor): Input tensor of shape (batch_size, num_channels, height, width).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the convolutional features and marginless activations.
        """

        conv_output = self.conv_features(x)
        _, marginless_activations = self.cos_activation(conv_output)
        return conv_output, marginless_activations

    def get_prototype_orthogonalities(
        self, use_part_prototypes: bool = False
    ) -> torch.Tensor:
        """
        Computes the orthogonality loss, encouraging each piece of a prototype to be orthogonal to the others.

        This method is inspired by the paper:
        https://openaccess.thecvf.com/content/ICCV2021/papers/Wang_Interpretable_Image_Recognition_by_Constructing_Transparent_Embedding_Space_ICCV_2021_paper.pdf

        Args:
            use_part_prototypes (bool): If True, treats each spatial part of the prototypes as a separate prototype.

        Returns:
            torch.Tensor: A tensor representing the orthogonalities.
        """

        if use_part_prototypes:
            # Normalize prototypes to unit length
            prototype_vector_length = torch.sqrt(
                torch.sum(torch.square(self.prototype_vectors), dim=1, keepdim=True)
                + self.epsilon_val
            )
            normalized_prototypes = self.prototype_vectors / (
                prototype_vector_length + self.epsilon_val
            )
            

            # Calculate total part prototypes per class
            num_part_prototypes_per_class = (
                self.num_prototypes_per_class
                * self.prototype_shape[2]
                * self.prototype_shape[3]
            )

            # Reshape to match class structure
            normalized_prototypes = normalized_prototypes.view(
                self.num_classes,
                self.num_prototypes_per_class,
                self.prototype_shape[1],
                self.prototype_shape[2] * self.prototype_shape[3],
            )

            # Transpose and reshape to treat each spatial part as a separate prototype
            normalized_prototypes = normalized_prototypes.permute(0, 1, 3, 2).reshape(
                self.num_classes, num_part_prototypes_per_class, self.prototype_shape[1]
            )

        else:
            # Normalize prototypes to unit length
            prototype_vectors_reshaped = self.prototype_vectors.view(
                self.num_prototypes, -1
            )
            prototype_vector_length = torch.sqrt(
                torch.sum(torch.square(prototype_vectors_reshaped), dim=1, keepdim=True)
                + self.epsilon_val
            )
            normalized_prototypes = prototype_vectors_reshaped / (
                prototype_vector_length + self.epsilon_val
            )

            # Reshape to match class structure
            normalized_prototypes = normalized_prototypes.view(
                self.num_classes,
                self.num_prototypes_per_class,
                self.prototype_shape[1]
                * self.prototype_shape[2]
                * self.prototype_shape[3],
            )

            

        # Compute orthogonality matrix for each class
        orthogonalities = torch.matmul(
            normalized_prototypes, normalized_prototypes.transpose(1, 2)
        )

        # Identity matrix to enforce orthogonality
        identity_matrix = (
            torch.eye(normalized_prototypes.shape[1], device=orthogonalities.device)
            .unsqueeze(0)
            .repeat(self.num_classes, 1, 1)
        )

        # Subtract identity to focus on orthogonality
        orthogonalities = orthogonalities - identity_matrix

        return orthogonalities

    def identify_prototypes_to_prune(self) -> List[int]:
        """
        Identifies the indices of prototypes that should be pruned.

        This function iterates through the prototypes and checks if the specific weight
        connecting the prototype to its class is zero. It is specifically designed to handle
        the LinearLayerWithoutNegativeConnections where each class has a subset of features
        it connects to.

        Returns:
            List[int]: A list of prototype indices that should be pruned.
        """
        prototypes_to_prune = []

        # Calculate the number of prototypes assigned to each class
        prototypes_per_class = self.num_prototypes // self.num_classes

        if isinstance(self.last_layer, LinearLayerWithoutNegativeConnections):
            # Custom layer mapping prototypes to a subset of input features for each output class
            for prototype_index in range(self.num_prototypes):
                class_index = self.prototype_class_identity[prototype_index]
                # Calculate the specific index within the 'features_per_output_class' for this prototype
                index_within_class = prototype_index % prototypes_per_class
                # Check if the specific weight connecting the prototype to its class is zero
                if self.last_layer.weight[class_index, index_within_class] == 0.0:
                    prototypes_to_prune.append(prototype_index)
        else:
            # Standard linear layer: each prototype directly maps to a feature index
            weights_to_check = self.last_layer.weight
            for prototype_index in range(self.num_prototypes):
                class_index = self.prototype_class_identity[prototype_index]
                if weights_to_check[class_index, prototype_index] == 0.0:
                    prototypes_to_prune.append(prototype_index)

        return prototypes_to_prune

    def prune_prototypes_by_threshold(self, threshold: float = 1e-3) -> None:
        """
        Prune the weights in the classification layer by setting weights below a specified threshold to zero.

        This method modifies the weights of the last layer of the model in-place. Weights falling below the
        threshold are set to zero, diminishing their influence in the model's decisions. It also identifies
        and prunes prototypes based on these updated weights, thereby refining the model's structure.

        Args:
            threshold (float): The threshold value below which weights will be set to zero. Defaults to 1e-3.
        """
        # Access the weights of the last layer
        weights = self.last_layer.weight.data

        # Set weights below the threshold to zero
        # This step reduces the influence of low-value weights in the model's decision-making process
        weights[weights < threshold] = 0.0

        # Update the weights in the last layer to reflect the pruning
        self.last_layer.weight.data.copy_(weights)

        # Identify prototypes that need to be pruned based on the updated weights
        prototypes_to_prune = self.identify_prototypes_to_prune()

        # Execute the pruning of identified prototypes
        self.prune_prototypes_by_index(prototypes_to_prune)

    def prune_prototypes_by_index(self, prototypes_to_prune: List[int]) -> None:
        """
        Prunes specified prototypes from the PPNet.

        Args:
            prototypes_to_prune (List[int]): A list of indices indicating the prototypes to be removed.
                                             Each index should be in the range [0, current number of prototypes - 1].

        Returns:
            None
        """

        # Validate the provided indices to ensure they are within the valid range
        if any(
            index < 0 or index >= self.num_prototypes for index in prototypes_to_prune
        ):
            raise ValueError("Provided prototype indices are out of valid range!")

        # Calculate the new number of prototypes after pruning
        self.num_prototypes_after_pruning = self.num_prototypes - len(
            prototypes_to_prune
        )

        # Remove the prototype vectors that are no longer needed
        with torch.no_grad():
            # If frequency_weights are being used, set the weights of pruned prototypes to -7
            if self.frequency_weights is not None:
                self.frequency_weights.data[prototypes_to_prune, :] = -7.0

            # Adjust the weights in the last layer depending on its type
            if isinstance(self.last_layer, LinearLayerWithoutNegativeConnections):
                # For LinearLayerWithoutNegativeConnections, set the connection weights to zero
                # only for the pruned prototypes related to their specific classes
                for class_idx in range(self.last_layer.out_features):
                    # Identify prototypes belonging to the current class
                    indices_for_class = [
                        idx % self.last_layer.features_per_output_class
                        for idx in prototypes_to_prune
                        if self.prototype_class_identity[idx] == class_idx
                    ]
                    self.last_layer.weight.data[class_idx, indices_for_class] = 0.0
            else:
                # For other layer types, set the weights of pruned prototypes to zero
                self.last_layer.weight.data[:, prototypes_to_prune] = 0.0


    def set_last_layer_incorrect_connection(
        self, incorrect_strength: Optional[float] = None
    ) -> None:
        """
        Modifies the last layer weights to have incorrect connections with a specified strength.
        If incorrect_strength is None, initializes the weights for LinearLayerWithoutNegativeConnections
        with correct_class_connection value.

        Args:
        - incorrect_strength (Optional[float]): The strength of the incorrect connections.
                                                If None, initialize without incorrect connections.

        Returns:
            None
        """
        if incorrect_strength is None:
            # Handle LinearLayerWithoutNegativeConnections initialization
            if isinstance(self.last_layer, LinearLayerWithoutNegativeConnections):
                # Initialize all weights to the correct_class_connection value
                self.last_layer.weight.data.fill_(self.correct_class_connection)
            else:
                raise ValueError(
                    "last_layer is not an instance of LinearLayerWithoutNegativeConnections"
                )

        else:
            # Create a one-hot matrix for correct connections
            positive_one_weights_locations = torch.zeros(
                self.num_classes, self.num_prototypes
            )
            positive_one_weights_locations[
                self.prototype_class_identity,
                torch.arange(self.num_prototypes),
            ] = 1

            # Create a matrix for incorrect connections
            negative_one_weights_locations = 1 - positive_one_weights_locations

            # This variable represents the strength of the connection for correct class
            correct_class_connection = self.correct_class_connection

            # This variable represents the strength of the connection for incorrect class
            incorrect_class_connection = incorrect_strength

            # Modify weights to have correct and incorrect connections
            self.last_layer.weight.data.copy_(
                correct_class_connection * positive_one_weights_locations
                + incorrect_class_connection * negative_one_weights_locations
            )

        if self.last_layer.bias is not None:
            # Initialize all biases to bias_last_layer value
            self.last_layer.bias.data.fill_(self.bias_last_layer)

    def _initialize_weights(self) -> None:
        """
        Initializes the weights of the add-on layers of the network and the last layer with incorrect connections.

        Returns:
            None
        """

        for m in self.add_on_layers.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Initialize the last layer with incorrect connections using specified incorrect class connection strength
        self.set_last_layer_incorrect_connection(
            incorrect_strength=self.incorrect_class_connection # sind abgestellt, keine connections 
        )



import torch
import torch.nn as nn
import warnings
from typing import Optional, List, Tuple


try:
    from torchvision.ops import deform_conv2d
except ImportError:
    raise ImportError(
        "torchvision is not installed or too old. "
        "Please install it: pip install --upgrade torch torchvision"
    )



class Prototypical_def(nn.Module):
    def __init__(
        self,
        num_prototypes: int = 20,
        channels_prototypes: int = 128,
        h_prototypes: int = 1,
        w_prototypes: int = 1,
        num_classes: int = 10,
        deformable_groups: int = 1,
        deformable_conv_hidden_channels: Optional[int] = 128, # NEW
        fix_last_layer: bool = False, # NEW
        topk_k: int = 1,
        margin: Optional[float] = 0.1,
        init_weights: bool = True,
        add_on_layers_type: str = "identity",
        incorrect_class_connection: Optional[float] = -0.5,
        correct_class_connection: float = 1,
        bias_last_layer: Optional[float] = 0.0,
        non_negative_last_layer: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes * self.num_classes
        self.prototype_shape = (self.num_prototypes, channels_prototypes, h_prototypes, w_prototypes)
        self.margin = margin
        self.relu_on_cos = True
        self.incorrect_class_connection = incorrect_class_connection
        self.correct_class_connection = correct_class_connection
        self.input_vector_length = 64
        self.n_eps_channels = 2
        self.epsilon_val = 1e-4
        self.topk_k = topk_k
        self.bias_last_layer = bias_last_layer
        self.non_negative_last_layer = non_negative_last_layer
        self.deformable_groups = deformable_groups

        if self.num_prototypes % self.num_classes != 0:
            warnings.warn("Number of prototypes is not evenly divisible by the number of classes.", UserWarning)
            self.num_prototypes_per_class = None
            self.prototype_class_identity = None
        else:
            self.num_prototypes_per_class = self.num_prototypes // self.num_classes
            self.prototype_class_identity = torch.arange(self.num_prototypes) // self.num_prototypes_per_class

        self._setup_add_on_layers(add_on_layers_type=add_on_layers_type)
        self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape), requires_grad=True)

        num_offset_channels = self.deformable_groups * 2 * h_prototypes * w_prototypes
        in_channels_offset = channels_prototypes + self.n_eps_channels

        if deformable_conv_hidden_channels is None:
            self.conv_offset = nn.Conv2d(
                in_channels=in_channels_offset,
                out_channels=num_offset_channels,
                kernel_size=(h_prototypes, w_prototypes),
                groups=self.deformable_groups,
                bias=True
            )
        else:
            self.conv_offset = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels_offset,
                    out_channels=deformable_conv_hidden_channels,
                    kernel_size=1
                ),
                nn.ReLU(),
                nn.Conv2d(
                    in_channels=deformable_conv_hidden_channels,
                    out_channels=num_offset_channels,
                    kernel_size=(h_prototypes, w_prototypes),
                    groups=self.deformable_groups,
                    bias=True
                )
            )
        

        if isinstance(self.conv_offset, nn.Sequential):
            self.conv_offset[-1].weight.data.zero_()
            self.conv_offset[-1].bias.data.zero_()
        else:
            self.conv_offset.weight.data.zero_()
            self.conv_offset.bias.data.zero_()

        self.use_bias_last_layer = self.bias_last_layer is not None
        if self.non_negative_last_layer:
            self.last_layer = NonNegativeLinear(self.num_prototypes, self.num_classes, bias=self.use_bias_last_layer)
        else:
            self.last_layer = nn.Linear(self.num_prototypes, self.num_classes, bias=self.use_bias_last_layer)

        if init_weights:
            self._initialize_weights()

        if fix_last_layer:
            for param in self.last_layer.parameters():
                param.requires_grad = False
            print("Last layer weights have been frozen and will not be trained.")

    def _setup_add_on_layers(self, add_on_layers_type: str):
        if add_on_layers_type == "identity": self.add_on_layers = nn.Identity()
        elif add_on_layers_type == "upsample": self.add_on_layers = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        else: raise NotImplementedError(f"Add-on layer type {add_on_layers_type} not implemented.")

    def conv_features(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() == 3: features = features.unsqueeze(0)
        return self.add_on_layers(features)

    def deformable_cos_activation(self, x: torch.Tensor, prototypes_of_wrong_class: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        epsilon_channel_x = torch.full((x.shape[0], self.n_eps_channels, x.shape[2], x.shape[3]), self.epsilon_val, device=x.device, requires_grad=False)
        x_with_eps = torch.cat((x, epsilon_channel_x), dim=-3)
        x_length = torch.sqrt(torch.sum(x_with_eps**2, dim=-3, keepdim=True) + self.epsilon_val)
        x_normalized = (self.input_vector_length * x_with_eps / x_length)
        epsilon_channel_p = torch.full((self.prototype_shape[0], self.n_eps_channels, self.prototype_shape[2], self.prototype_shape[3]), self.epsilon_val, device=self.prototype_vectors.device, requires_grad=False)
        appended_protos = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=-3)
        prototype_vector_length = torch.sqrt(torch.sum(appended_protos**2, dim=-3, keepdim=True) + self.epsilon_val)
        normalized_prototypes = appended_protos / (prototype_vector_length + self.epsilon_val)
        offset = self.conv_offset(x_normalized)
        activations_dot = deform_conv2d(input=x_normalized, offset=offset, weight=normalized_prototypes, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1))
        marginless_activations = activations_dot / (self.input_vector_length * 1.01)

        if self.margin is None or not self.training or prototypes_of_wrong_class is None:
            activations = marginless_activations
        else:
            wrong_class_margin = (prototypes_of_wrong_class * self.margin).view(x.size(0), self.num_prototypes, 1, 1)
            wrong_class_margin = wrong_class_margin.expand(-1, -1, activations_dot.size(-2), activations_dot.size(-1))
            clamped_activations = torch.clamp(activations_dot / (self.input_vector_length * 1.01), -1.0, 1.0)
            penalized_angles = torch.acos(clamped_activations) - wrong_class_margin
            activations = torch.cos(torch.relu(penalized_angles))

        if self.relu_on_cos:
            activations = torch.relu(activations)
            marginless_activations = torch.relu(marginless_activations)
        return activations, marginless_activations

    def prototype_activations(self, x: torch.Tensor, prototypes_of_wrong_class: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        conv_features = self.conv_features(x)
        activations, marginless_activations = self.deformable_cos_activation(conv_features, prototypes_of_wrong_class)
        return activations, [marginless_activations, conv_features]

    def forward(self, x: torch.Tensor, prototypes_of_wrong_class: Optional[torch.Tensor] = None) -> torch.Tensor:
        activations, _ = self.prototype_activations(x, prototypes_of_wrong_class)
        topk_k = self.topk_k if self.training else 1
        activations = activations.view(activations.shape[0], activations.shape[1], -1)
        topk_activations, _ = torch.topk(activations, topk_k, dim=-1)
        mean_activations = torch.mean(topk_activations, dim=-1)
        return self.last_layer(mean_activations)

    def set_last_layer_incorrect_connection(self, incorrect_strength: Optional[float] = None) -> None:
        if incorrect_strength is not None and self.prototype_class_identity is not None:
            device = self.last_layer.weight.device
            positive_one_weights_locations = torch.zeros(self.num_classes, self.num_prototypes, device=device)
            class_indices = self.prototype_class_identity.to(device)
            prototype_indices = torch.arange(self.num_prototypes, device=device)
            positive_one_weights_locations[class_indices, prototype_indices] = 1
            negative_one_weights_locations = 1 - positive_one_weights_locations
            self.last_layer.weight.data.copy_(self.correct_class_connection * positive_one_weights_locations + incorrect_strength * negative_one_weights_locations)
            if self.last_layer.bias is not None:
                self.last_layer.bias.data.fill_(self.bias_last_layer)

    def _initialize_weights(self) -> None:
        if isinstance(self.conv_offset, nn.Sequential):
            nn.init.kaiming_normal_(self.conv_offset[0].weight, mode='fan_in', nonlinearity='relu')
            if self.conv_offset[0].bias is not None:
                nn.init.zeros_(self.conv_offset[0].bias)
        self.set_last_layer_incorrect_connection(incorrect_strength=self.incorrect_class_connection)


# class Prototypical_multi(nn.Module):
#     def __init__(
#         self,
#         num_prototypes: 20,
#         channels_prototypes: 1024,
#         h_prototypes: 1, 
#         w_prototypes: 1,
#         num_classes: int,
#         topk_k: int = 1,
#         margin: Optional[float] = None,
#         init_weights: bool = True,
#         add_on_layers_type: str = "upsample",
#         incorrect_class_connection: Optional[float] = None,
#         correct_class_connection: float = 1.0,
#         bias_last_layer: Optional[float] = -2.0,
#         non_negative_last_layer: bool = True,
#     ) -> None:
#         """
#         PPNet is a class that implements the Prototypical Part Network (ProtoPNet) for prototype-based classification.

#         Args:
#             backbone_model (nn.Module): A PyTorch model to use as a base architecture for the PPNet.
#             prototype_shape (Tuple[int, int, int, int]): A tuple representing the shape of the prototypes in the PPNet,
#                 as (number of prototypes, number of channels, prototype height, prototype width).
#             num_classes (int): The number of classes in the classification task.
#             topk_k (int): The number of top prototype activations to consider during training (default=1).
#             margin (Optional[float]): The margin to use for subtractive margin cross entropy. (default=None).
#             init_weights (bool): A boolean indicating whether to initialize the weights of the PPNet (default=True).
#             add_on_layers_type (str): A string indicating the type of additional layers to add to the base architecture,
#                 can be 'bottleneck', 'identity', or 'upsample' (default='bottleneck').
#             incorrect_class_connection (float): A float value incorrect class connections are initialized to
#             (default=-1).

#          Raises:
#             ValueError: Raises an error if the number of prototypes is not evenly divisible by the number
#              of classes, i.e. there are not the same number of prototypes for each class.
#         """

#         super().__init__()

#         self.num_classes = num_classes
#         self.num_prototypes_per_class = num_prototypes
#         self.num_prototypes_total = self.num_prototypes_per_class * self.num_classes   
        

#         self.prototype_shape = (
#             self.num_prototypes_total,
#             channels_prototypes,
#             h_prototypes,
#             w_prototypes,
#         )

#         self.num_prototypes_after_pruning = None
#         self.margin = margin
#         self.relu_on_cos = True
#         self.incorrect_class_connection = incorrect_class_connection
#         self.correct_class_connection = correct_class_connection
#         self.input_vector_length = 64
#         self.n_eps_channels = 2
#         self.epsilon_val = 1e-4
#         self.topk_k = topk_k
#         self.bias_last_layer = bias_last_layer
#         self.non_negative_last_layer = non_negative_last_layer

#         if self.bias_last_layer:
#             self.use_bias_last_layer = True
#         else:
#             self.use_bias_last_layer = False

#         self.prototype_class_identity = None

#         # Create a 1D tensor where each element represents the class index
#         self.prototype_class_identity = (
#             torch.arange(self.num_prototypes_total) // self.num_prototypes_per_class
#         )

#         self._setup_add_on_layers(add_on_layers_type=add_on_layers_type)

#         self.prototype_vectors = nn.Parameter(
#             torch.rand(self.prototype_shape), requires_grad=True
#         )

#         self.frequency_weights = None

#         if self.incorrect_class_connection:
#             if self.non_negative_last_layer:
#                 self.last_layer = NonNegativeLinear(
#                     self.num_prototypes_total, self.num_classes, bias=self.use_bias_last_layer
#                 ) # kann nur charakteristische prototypen lernen (im pipnet paper)
#             else:
#                 self.last_layer = nn.Linear(
#                     self.num_prototypes_total, self.num_classes, bias=self.use_bias_last_layer
#                 )
#         else:
#             self.last_layer = LinearLayerWithoutNegativeConnections(
#                 in_features=self.num_prototypes_total,
#                 out_features=self.num_classes,
#                 non_negative=self.non_negative_last_layer,
#             )

#         if init_weights:
#             self._initialize_weights()

#     def _setup_add_on_layers(self, add_on_layers_type: str):
#         """
#         Configures additional layers based on the backbone model architecture and the specified add_on_layers_type.

#         Args:
#             add_on_layers_type (str): Type of additional layers to add. Can be 'identity' or 'upsample'.
#         """

#         if add_on_layers_type == "identity":
#             self.add_on_layers = nn.Sequential(nn.Identity())
#         elif add_on_layers_type == "upsample":
#             self.add_on_layers = nn.Upsample(scale_factor=2, mode="bilinear")
#         else:
#             raise NotImplementedError(
#                 f"The add-on layer type {add_on_layers_type} isn't implemented yet."
#             )

#     def conv_features(self, features: torch.Tensor) -> torch.Tensor:
#         """
#         Takes an input tensor and passes it through the backbone model to extract features.
#         Then, it passes them through the additional layers to produce the output tensor.

#         Args:
#             x (torch.Tensor): The input tensor.

#         Returns:
#             torch.Tensor: The output tensor after passing through the backbone model and additional layers.
#         """
#         # Extract features using the backbone model
#         #features = self.backbone_model(x)
#         features = features

#         # The features must be a 4D tensor of shape (batch size, channels, height, width)
#         if features.dim() == 3:
#             features.unsqueeze_(0)

#         # Pass the features through additional layers
#         output = self.add_on_layers(features) # 64, 1024, 16, 64

#         return output

#     def l1_activation(
#             self,
#             x: torch.Tensor,
#             prototypes_of_wrong_class: Optional[torch.Tensor] = None,
#         ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Compute the L2 (Euclidean) activation between the input tensor x and the prototype vectors.
#         For each patch in x and each prototype in self.prototype_vectors, we compute the squared L2 distance:
        
#             d = ||x_patch||^2 + ||p||^2 - 2 * (x_patch • p)
        
#         Then, we transform this distance into a similarity score as:
        
#             s = log((d + 1) / (d + epsilon))
        
#         Global max pooling over the spatial dimensions is applied to obtain one score per prototype.
        
#         If margin adjustments are enabled (and prototypes_of_wrong_class is provided), a margin is subtracted
#         for the wrong-class prototypes.
        
#         Parameters:
#             x : torch.Tensor
#                 Input tensor with shape (batch_size, num_channels, H, W).
#             prototypes_of_wrong_class : Optional[torch.Tensor]
#                 Tensor for wrong-class prototypes (used for margin adjustments).
        
#         Returns:
#             Tuple[torch.Tensor, torch.Tensor]:
#                 - activations: The similarity scores with margin adjustments (if applicable).
#                 - marginless_activations: The similarity scores without margin adjustments.
#         """
#         # Compute squared norm for each patch in x: shape (batch_size, 1, H, W)
#         x_norm_sq = torch.sum(x ** 2, dim=1, keepdim=True)
        
#         # Compute squared norm for each prototype.
#         # Assume self.prototype_vectors has shape (num_prototypes, num_channels, prototype_H, prototype_W)
#         p_norm_sq = torch.sum(self.prototype_vectors ** 2, dim=1, keepdim=True)  # shape: (num_prototypes, 1, 1, 1)
        
#         # Compute dot product between x and prototypes using convolution.
#         # Resulting shape: (batch_size, num_prototypes, H, W)
#         dot_product = nn.functional.conv2d(x, self.prototype_vectors)
        
#         # Compute squared Euclidean distance: d = ||x||^2 + ||p||^2 - 2 * (x • p)
#         d = x_norm_sq + p_norm_sq - 2 * dot_product
#         d = torch.clamp(d, min=0.0)  # Ensure non-negative distances
        
#         # Transform distance into similarity:
#         # s = log((d + 1) / (d + epsilon)), where self.epsilon_val is a small constant to avoid division by zero.
#         similarity = torch.log((d + 1.0) / (d + self.epsilon_val))
        
#         # Global max pooling over spatial dimensions (H and W) to get a single similarity score per prototype.
#         marginless_activations = torch.amax(similarity, dim=[2, 3])  # shape: (batch_size, num_prototypes)
        
#         if self.margin is None or not self.training or prototypes_of_wrong_class is None:
#             activations = marginless_activations
#         else:
#             # For margin adjustments, subtract a margin for wrong-class prototypes.
#             # Here, we assume prototypes_of_wrong_class has shape (batch_size, num_prototypes)
#             wrong_class_margin = (prototypes_of_wrong_class * self.margin).view(x.size(0),
#                                                                             self.prototype_vectors.size(0),
#                                                                             1, 1)
#             wrong_class_margin = wrong_class_margin.expand(-1, -1, similarity.size(2), similarity.size(3))
#             penalized_similarity = torch.log((d + 1.0) / (d + self.epsilon_val)) - wrong_class_margin
#             activations = torch.amax(penalized_similarity, dim=[2, 3])
        
#         return activations, marginless_activations

#     def cos_activation(
#         self,
#         x: torch.Tensor,
#         prototypes_of_wrong_class: Optional[torch.Tensor] = None,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Compute the cosine activation between input tensor x and prototype vectors.

#         Parameters:
#         -----------
#         x : torch.Tensor
#             Input tensor with shape (batch_size, num_channels, height, width).
#         prototypes_of_wrong_class : Optional[torch.Tensor]
#             Tensor containing the prototypes of the wrong class with shape (batch_size, num_prototypes).

#         Returns:
#         --------
#         Tuple[torch.Tensor, torch.Tensor]
#             A tuple containing:
#             - activations: The cosine activations with potential margin adjustments.
#             - marginless_activations: The cosine activations without margin adjustments.
#         """
#         input_vector_length = self.input_vector_length
#         normalizing_factor = (
#             self.prototype_shape[-2] * self.prototype_shape[-1]
#         ) ** 0.5

#         # Pre-allocate epsilon channels on the correct device for input tensor x
#         epsilon_channel_x = torch.full(
#             (x.shape[0], self.n_eps_channels, x.shape[2], x.shape[3]),
#             self.epsilon_val,
#             device=x.device,
#             requires_grad=False,
#         )
#         x = torch.cat((x, epsilon_channel_x), dim=-3)

#         # Normalize x
#         x_length = torch.sqrt(torch.sum(x**2, dim=-3, keepdim=True) + self.epsilon_val)
#         x_normalized = (input_vector_length * x / x_length) / normalizing_factor

#         # Pre-allocate epsilon channels for prototypes on the correct device
#         epsilon_channel_p = torch.full(
#             (
#                 self.prototype_shape[0],
#                 self.n_eps_channels,
#                 self.prototype_shape[2],
#                 self.prototype_shape[3],
#             ),
#             self.epsilon_val,
#             device=self.prototype_vectors.device,
#             requires_grad=False,
#         )
#         appended_protos = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=-3)

#         # Normalize prototypes
#         prototype_vector_length = torch.sqrt(
#             torch.sum(appended_protos**2, dim=-3, keepdim=True) + self.epsilon_val
#         )
#         normalized_prototypes = appended_protos / (
#             prototype_vector_length + self.epsilon_val
#         )
#         normalized_prototypes /= normalizing_factor

#         # Compute activations using convolution
#         activations_dot = nn.functional.conv2d(x_normalized, normalized_prototypes)
#         marginless_activations = activations_dot / (input_vector_length * 1.01)

#         if self.frequency_weights is not None:
#             # Apply sigmoid to frequency weights. s.t. weights are between 0 and 1.
#             freq_weights = torch.sigmoid(self.frequency_weights)

#             # Multiply each prototype's frequency response by the corresponding weights
#             marginless_activations = marginless_activations * freq_weights[:, :, None]

#         if (
#             self.margin is None
#             or not self.training
#             or prototypes_of_wrong_class is None
#         ):
#             activations = marginless_activations
#         else:
#             # Apply margin adjustment for wrong class prototypes
#             wrong_class_margin = (prototypes_of_wrong_class * self.margin).view(
#                 x.size(0), self.prototype_vectors.size(0), 1, 1
#             )
#             wrong_class_margin = wrong_class_margin.expand(
#                 -1, -1, activations_dot.size(-2), activations_dot.size(-1)
#             )
#             penalized_angles = (
#                 torch.acos(activations_dot / (input_vector_length * 1.01))
#                 - wrong_class_margin
#             )
#             activations = torch.cos(torch.relu(penalized_angles))

#         if self.relu_on_cos:
#             # Apply ReLU activation on the cosine values
#             activations = torch.relu(activations)
#             marginless_activations = torch.relu(marginless_activations)

#         return activations, marginless_activations

#     def prototype_activations(
#         self,
#         x: torch.Tensor,
#         prototypes_of_wrong_class: Optional[torch.Tensor] = None,
#     ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
#         """
#         Compute the prototype activations for a given input tensor.

#         Args:
#         - x (torch.Tensor): The raw input tensor with shape (batch_size, num_channels, height, width).
#         - prototypes_of_wrong_class (Optional[torch.Tensor]): The prototypes of the wrong classes that are needed
#             when using subtractive margins. Defaults to None.

#         Returns:
#             Tuple[torch.Tensor, List[torch.Tensor]]:
#             - activations: A tensor containing the prototype activations.
#             - a list containing:
#                 - marginless_activations: A tensor containing the activations before applying subtractive margin.
#                 - conv_features: A tensor containing the convolutional features.
#         """
#         # Compute convolutional features
#         # in: 64, 1024, 8, 32
#         conv_features = self.conv_features(x)

#         # Compute cosine activations
#         activations, marginless_activations = self.cos_activation(
#             conv_features,
#             prototypes_of_wrong_class=prototypes_of_wrong_class,
#         )

#         return activations, [marginless_activations, conv_features]

#     def forward(
#         self,
#         x: torch.Tensor,
#         prototypes_of_wrong_class: Optional[torch.Tensor] = None,
#     ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
#         """
#         Forward pass of the PPNet model.

#         Args:
#         - x (torch.Tensor): Input tensor with shape (batch_size, num_channels, height, width).
#         - prototypes_of_wrong_class (Optional[torch.Tensor]): The prototypes of the wrong classes that are needed
#             when using subtractive margins. Defaults to None.

#         Returns:
#             Tuple[torch.Tensor, List[torch.Tensor]]:
#             - logits: A tensor containing the logits for each class in the model.
#             - a list containing:
#                 - mean_activations: A tensor containing the mean of the top-k prototype activations.
#                 (in evaluation mode k is always 1)
#                 - marginless_logits: A tensor containing the logits for each class in the model, calculated using the
#                 marginless activations.
#                 - conv_features: A tensor containing the convolutional features.
#                 - marginless_max_activations: A tensor containing the max-pooled marginless activations.

#         """
#         activations, additional_returns = self.prototype_activations(
#             x, prototypes_of_wrong_class=prototypes_of_wrong_class
#         )
#         marginless_activations = additional_returns[0]
#         conv_features = additional_returns[1]

#         # Set topk_k based on training mode: use predefined value if training, else 1 for evaluation
#         if self.training:
#             topk_k = self.topk_k
#         else:
#             topk_k = 1

#         # Reshape activations to combine spatial dimensions: (batch_size, num_prototypes, height*width)
#         activations = activations.view(activations.shape[0], activations.shape[1], -1)

#         # Perform top-k pooling along the combined spatial dimension
#         # For topk_k=1, this is equivalent to global max pooling
#         topk_activations, _ = torch.topk(activations, topk_k, dim=-1)

#         # Calculate the mean of the top-k activations for each channel: (batch_size, num_channels)
#         # If topk_k=1, this mean operation does nothing since there's only one value.
#         mean_activations = torch.mean(topk_activations, dim=-1)

#         marginless_max_activations = nn.functional.max_pool2d(
#             marginless_activations,
#             kernel_size=(
#                 marginless_activations.size()[2],
#                 marginless_activations.size()[3],
#             ),
#         )
#         marginless_max_activations = marginless_max_activations.view(
#             -1, self.num_prototypes_total
#         )

#         logits = self.last_layer(mean_activations)
#         marginless_logits = self.last_layer(marginless_max_activations)
#         return logits

#     def push_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         This method is needed for the pushing operation.

#         Args:
#         - x (torch.Tensor): Input tensor of shape (batch_size, num_channels, height, width).

#         Returns:
#             Tuple[torch.Tensor, torch.Tensor]: A tuple containing the convolutional features and marginless activations.
#         """

#         conv_output = self.conv_features(x)
#         _, marginless_activations = self.cos_activation(conv_output)
#         return conv_output, marginless_activations

#     def get_prototype_orthogonalities(
#         self, use_part_prototypes: bool = False
#     ) -> torch.Tensor:
#         """
#         Computes the orthogonality loss, encouraging each piece of a prototype to be orthogonal to the others.

#         This method is inspired by the paper:
#         https://openaccess.thecvf.com/content/ICCV2021/papers/Wang_Interpretable_Image_Recognition_by_Constructing_Transparent_Embedding_Space_ICCV_2021_paper.pdf

#         Args:
#             use_part_prototypes (bool): If True, treats each spatial part of the prototypes as a separate prototype.

#         Returns:
#             torch.Tensor: A tensor representing the orthogonalities.
#         """

#         if use_part_prototypes:
#             # Normalize prototypes to unit length
#             prototype_vector_length = torch.sqrt(
#                 torch.sum(torch.square(self.prototype_vectors), dim=1, keepdim=True)
#                 + self.epsilon_val
#             )
#             normalized_prototypes = self.prototype_vectors / (
#                 prototype_vector_length + self.epsilon_val
#             )
            

#             # Calculate total part prototypes per class
#             num_part_prototypes_per_class = (
#                 self.num_prototypes_per_class
#                 * self.prototype_shape[2]
#                 * self.prototype_shape[3]
#             )

#             # Reshape to match class structure
#             normalized_prototypes = normalized_prototypes.view(
#                 self.num_classes,
#                 self.num_prototypes_per_class,
#                 self.prototype_shape[1],
#                 self.prototype_shape[2] * self.prototype_shape[3],
#             )

#             # Transpose and reshape to treat each spatial part as a separate prototype
#             normalized_prototypes = normalized_prototypes.permute(0, 1, 3, 2).reshape(
#                 self.num_classes, num_part_prototypes_per_class, self.prototype_shape[1]
#             )

#         else:
#             # Normalize prototypes to unit length
#             prototype_vectors_reshaped = self.prototype_vectors.view(
#                 self.num_prototypes_total, -1
#             )
#             prototype_vector_length = torch.sqrt(
#                 torch.sum(torch.square(prototype_vectors_reshaped), dim=1, keepdim=True)
#                 + self.epsilon_val
#             )
#             normalized_prototypes = prototype_vectors_reshaped / (
#                 prototype_vector_length + self.epsilon_val
#             )

#             # Reshape to match class structure
#             normalized_prototypes = normalized_prototypes.view(
#                 self.num_classes,
#                 self.num_prototypes_per_class,
#                 self.prototype_shape[1]
#                 * self.prototype_shape[2]
#                 * self.prototype_shape[3],
#             )

            

#         # Compute orthogonality matrix for each class
#         orthogonalities = torch.matmul(
#             normalized_prototypes, normalized_prototypes.transpose(1, 2)
#         )

#         # Identity matrix to enforce orthogonality
#         identity_matrix = (
#             torch.eye(normalized_prototypes.shape[1], device=orthogonalities.device)
#             .unsqueeze(0)
#             .repeat(self.num_classes, 1, 1)
#         )

#         # Subtract identity to focus on orthogonality
#         orthogonalities = orthogonalities - identity_matrix

#         return orthogonalities
#     def identify_prototypes_to_prune(self) -> List[int]:
#         """
#         Identifies the indices of prototypes that should be pruned.

#         This function iterates through the prototypes and checks if the specific weight
#         connecting the prototype to its class is zero. It is specifically designed to handle
#         the LinearLayerWithoutNegativeConnections where each class has a subset of features
#         it connects to.

#         Returns:
#             List[int]: A list of prototype indices that should be pruned.
#         """
#         prototypes_to_prune = []

#         # Calculate the number of prototypes assigned to each class
#         prototypes_per_class = self.num_prototypes // self.num_classes

#         if isinstance(self.last_layer, LinearLayerWithoutNegativeConnections):
#             # Custom layer mapping prototypes to a subset of input features for each output class
#             for prototype_index in range(self.num_prototypes):
#                 class_index = self.prototype_class_identity[prototype_index]
#                 # Calculate the specific index within the 'features_per_output_class' for this prototype
#                 index_within_class = prototype_index % prototypes_per_class
#                 # Check if the specific weight connecting the prototype to its class is zero
#                 if self.last_layer.weight[class_index, index_within_class] == 0.0:
#                     prototypes_to_prune.append(prototype_index)
#         else:
#             # Standard linear layer: each prototype directly maps to a feature index
#             weights_to_check = self.last_layer.weight
#             for prototype_index in range(self.num_prototypes):
#                 class_index = self.prototype_class_identity[prototype_index]
#                 if weights_to_check[class_index, prototype_index] == 0.0:
#                     prototypes_to_prune.append(prototype_index)

#         return prototypes_to_prune

#     def prune_prototypes_by_threshold(self, threshold: float = 1e-3) -> None:
#         """
#         Prune the weights in the classification layer by setting weights below a specified threshold to zero.

#         This method modifies the weights of the last layer of the model in-place. Weights falling below the
#         threshold are set to zero, diminishing their influence in the model's decisions. It also identifies
#         and prunes prototypes based on these updated weights, thereby refining the model's structure.

#         Args:
#             threshold (float): The threshold value below which weights will be set to zero. Defaults to 1e-3.
#         """
#         # Access the weights of the last layer
#         weights = self.last_layer.weight.data

#         # Set weights below the threshold to zero
#         # This step reduces the influence of low-value weights in the model's decision-making process
#         weights[weights < threshold] = 0.0

#         # Update the weights in the last layer to reflect the pruning
#         self.last_layer.weight.data.copy_(weights)

#         # Identify prototypes that need to be pruned based on the updated weights
#         prototypes_to_prune = self.identify_prototypes_to_prune()

#         # Execute the pruning of identified prototypes
#         self.prune_prototypes_by_index(prototypes_to_prune)

#     def prune_prototypes_by_index(self, prototypes_to_prune: List[int]) -> None:
#         """
#         Prunes specified prototypes from the PPNet.

#         Args:
#             prototypes_to_prune (List[int]): A list of indices indicating the prototypes to be removed.
#                                              Each index should be in the range [0, current number of prototypes - 1].

#         Returns:
#             None
#         """

#         # Validate the provided indices to ensure they are within the valid range
#         if any(
#             index < 0 or index >= self.num_prototypes for index in prototypes_to_prune
#         ):
#             raise ValueError("Provided prototype indices are out of valid range!")

#         # Calculate the new number of prototypes after pruning
#         self.num_prototypes_after_pruning = self.num_prototypes - len(
#             prototypes_to_prune
#         )

#         # Remove the prototype vectors that are no longer needed
#         with torch.no_grad():
#             # If frequency_weights are being used, set the weights of pruned prototypes to -7
#             if self.frequency_weights is not None:
#                 self.frequency_weights.data[prototypes_to_prune, :] = -7.0

#             # Adjust the weights in the last layer depending on its type
#             if isinstance(self.last_layer, LinearLayerWithoutNegativeConnections):
#                 # For LinearLayerWithoutNegativeConnections, set the connection weights to zero
#                 # only for the pruned prototypes related to their specific classes
#                 for class_idx in range(self.last_layer.out_features):
#                     # Identify prototypes belonging to the current class
#                     indices_for_class = [
#                         idx % self.last_layer.features_per_output_class
#                         for idx in prototypes_to_prune
#                         if self.prototype_class_identity[idx] == class_idx
#                     ]
#                     self.last_layer.weight.data[class_idx, indices_for_class] = 0.0
#             else:
#                 # For other layer types, set the weights of pruned prototypes to zero
#                 self.last_layer.weight.data[:, prototypes_to_prune] = 0.0


#     def set_last_layer_incorrect_connection(
#         self, incorrect_strength: Optional[float] = None
#     ) -> None:
#         """
#         Modifies the last layer weights to have incorrect connections with a specified strength.
#         If incorrect_strength is None, initializes the weights for LinearLayerWithoutNegativeConnections
#         with correct_class_connection value.

#         Args:
#         - incorrect_strength (Optional[float]): The strength of the incorrect connections.
#                                                 If None, initialize without incorrect connections.

#         Returns:
#             None
#         """
#         if incorrect_strength is None:
#             # Handle LinearLayerWithoutNegativeConnections initialization
#             if isinstance(self.last_layer, LinearLayerWithoutNegativeConnections):
#                 # Initialize all weights to the correct_class_connection value
#                 self.last_layer.weight.data.fill_(self.correct_class_connection)
#             else:
#                 raise ValueError(
#                     "last_layer is not an instance of LinearLayerWithoutNegativeConnections"
#                 )

#         else:
#             # Create a one-hot matrix for correct connections
#             positive_one_weights_locations = torch.zeros(
#                 self.num_classes, self.num_prototypes
#             )
#             positive_one_weights_locations[
#                 self.prototype_class_identity,
#                 torch.arange(self.num_prototypes),
#             ] = 1

#             # Create a matrix for incorrect connections
#             negative_one_weights_locations = 1 - positive_one_weights_locations

#             # This variable represents the strength of the connection for correct class
#             correct_class_connection = self.correct_class_connection

#             # This variable represents the strength of the connection for incorrect class
#             incorrect_class_connection = incorrect_strength

#             # Modify weights to have correct and incorrect connections
#             self.last_layer.weight.data.copy_(
#                 correct_class_connection * positive_one_weights_locations
#                 + incorrect_class_connection * negative_one_weights_locations
#             )

#         if self.last_layer.bias is not None:
#             # Initialize all biases to bias_last_layer value
#             self.last_layer.bias.data.fill_(self.bias_last_layer)

#     def _initialize_weights(self) -> None:
#         """
#         Initializes the weights of the add-on layers of the network and the last layer with incorrect connections.

#         Returns:
#             None
#         """

#         for m in self.add_on_layers.modules():
#             if isinstance(m, (nn.Conv2d, nn.Linear)):
#                 nn.init.trunc_normal_(m.weight, std=0.02)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)

#         # Initialize the last layer with incorrect connections using specified incorrect class connection strength
#         self.set_last_layer_incorrect_connection(
#             incorrect_strength=self.incorrect_class_connection # sind abgestellt, keine connections 
#         )


class Prototypical_multi(nn.Module):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        num_classes: int,
        topk_k: int = 1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = self.num_prototypes_per_class * self.num_classes
        self.topk_k = topk_k
        self.input_vector_length = 64
        self.n_eps_channels = 2
        self.epsilon_val = 1e-4
        
        # Prototype vectors
        self.prototype_vectors = nn.Parameter(
            torch.randn(self.num_prototypes_total, dim, 1, 1) * 0.02
        )
               
        # Classification layer
        self.linear = nn.Linear(self.num_prototypes_total, num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def cos_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between input features and prototype vectors."""
        normalizing_factor = self.prototype_vectors.shape[-1] ** 0.5
        
        # Add epsilon channels to input
        epsilon_channel_x = torch.full(
            (x.shape[0], self.n_eps_channels, x.shape[2], x.shape[3]),
            self.epsilon_val,
            device=x.device,
            requires_grad=False,
        )
        x = torch.cat((x, epsilon_channel_x), dim=1)
        
        # Normalize input
        x_length = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True) + self.epsilon_val)
        x_normalized = (self.input_vector_length * x / x_length) / normalizing_factor
        
        # Add epsilon channels to prototypes
        epsilon_channel_p = torch.full(
            (self.prototype_vectors.shape[0], self.n_eps_channels, 1, 1),
            self.epsilon_val,
            device=self.prototype_vectors.device,
            requires_grad=False,
        )
        prototypes = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=1)
        
        # Normalize prototypes
        prototype_length = torch.sqrt(
            torch.sum(prototypes**2, dim=1, keepdim=True) + self.epsilon_val
        )
        normalized_prototypes = prototypes / (prototype_length + self.epsilon_val)
        normalized_prototypes /= normalizing_factor
        
        # Compute cosine similarity via convolution
        activations = F.conv2d(x_normalized, normalized_prototypes)
        activations = activations / (self.input_vector_length * 1.01)
        
        return F.relu(activations)



    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply add-on layers
        #x = self.add_on_layers(x)
        
        # Compute prototype activations
        activations = self.cos_activation(x)
        
        # Global pooling with top-k
        batch_size, num_prototypes = activations.shape[:2]
        activations = activations.view(batch_size, num_prototypes, -1)
        
        # Use top-k pooling during training, max pooling during evaluation
        topk_k = self.topk_k if self.training else 1
        topk_activations, _ = torch.topk(activations, topk_k, dim=-1)
        pooled_activations = torch.mean(topk_activations, dim=-1)
        
        # Classification
        logits = self.linear(pooled_activations)
        return logits


class Prototypical_multi_binarized(nn.Module):
    def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = num_prototypes * num_classes
        self.topk_k = topk_k

        # real‑valued weights that we will binarise on‑the‑fly
        self.prototype_real = nn.Parameter(torch.randn(
            self.num_prototypes_total, dim, 1, 1) * 0.02)

        self.linear = nn.Linear(self.num_prototypes_total, num_classes)

    @staticmethod
    def _binarise(x):
        # Forward: sign(x); Backward: STE
        return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

    def forward(self, x):
        # binarise prototypes for similarity
        protos_bin = self._binarise(self.prototype_real)

        # standard cosine activation (simpler version)
        x_norm = F.normalize(x, dim=1)
        p_norm = F.normalize(protos_bin, dim=1)
        act = F.conv2d(x_norm, p_norm)              # (B, P, H, W)

        # pooling & classification as before
        B, P, _, _ = act.shape
        act = act.view(B, P, -1)
        k = self.topk_k if self.training else 1
        pooled = act.topk(k, dim=-1).values.mean(-1)
        return self.linear(pooled)
    
import torch, torch.nn as nn, torch.nn.functional as F

class Prototypical_multi_binarized_conv(nn.Module):
    """
    Binarised prototypes with a learnable scale α_p for each prototype.
    Inference: bitwise conv + scalar multiply  → still hardware-friendly.
    """
    def __init__(self, dim: int, num_prototypes: int, num_classes: int, *, topk_k: int = 1):
        super().__init__()
        self.P = num_prototypes * num_classes
        self.topk_k = topk_k

        # real weights to be binarised
        self.prototype_real = nn.Parameter(torch.randn(self.P, dim, 1, 1) * 0.02)
        # learnable scales initialised to mean(|W|)
        self.alpha = nn.Parameter(torch.full((self.P, 1, 1, 1), 1.0))
        self.linear = nn.Linear(self.P, num_classes)

    @staticmethod
    def _binarise(x: torch.Tensor) -> torch.Tensor:
        return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())   # STE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (1) binary kernel + scale
        w_bin = self._binarise(self.prototype_real)
        w_eff = w_bin * self.alpha                       # still (P, C, 1, 1)

        # (2) cosine similarity
        x_n = F.normalize(x, dim=1)
        w_n = F.normalize(w_eff, dim=1)
        act = F.conv2d(x_n, w_n)                         # (B, P, H, W)

        # (3) top-k pooling
        b, p, _, _ = act.shape
        act = act.view(b, p, -1)
        k = self.topk_k if self.training else 1
        pooled = act.topk(k, dim=-1).values.mean(-1)

        return self.linear(pooled)

class Prototypical_multi_binarized_residual(nn.Module):
    """Binary *base* plus a low‑bit residual per channel.
    Implementation: ŵ = α · sign(w)  +  β · q₂(w_res)
    where q₂(·) ∈ {‑0.5, 0, +0.5}.  At inference you split the conv into:
      • bitwise XNOR‑popcount for the sign term
      • tiny int8 1×1 conv for the residual term
    then accumulate the two outputs. This recovers 80–90 % of the FP32 gap
    while keeping compute & memory tiny (1 bit + 2 bits ≈ 3 bits / weight)."""

    def __init__(self, dim: int, num_prototypes: int, num_classes: int, *, topk_k: int = 1):
        super().__init__()
        self.P = num_prototypes * num_classes
        self.topk_k = topk_k

        # FP32 master copy
        self.prototype_real = nn.Parameter(torch.randn(self.P, dim, 1, 1) * 0.02)

        # Learnable scales
        self.alpha = nn.Parameter(torch.ones(self.P, 1, 1, 1))  # binary term
        self.beta  = nn.Parameter(0.1 * torch.ones(self.P, 1, 1, 1))  # residual term

        self.linear = nn.Linear(self.P, num_classes)

    @staticmethod
    def _binarise(x):
        return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

    @staticmethod
    def _quantise_residual(r):
        # 2‑bit ternary quantiser into {‑0.5, 0, 0.5}
        r_clipped = torch.clamp(r, -0.5, 0.5)
        r_q = torch.round(r_clipped * 2) / 2  # step = 0.5
        return r_q + (r - r.detach())        # STE

    def forward(self, x):
        # (1) Decompose weight into sign + residual
        w = self.prototype_real
        w_sign = self._binarise(w)
        w_res  = self._quantise_residual(w - w_sign)
        w_eff  = self.alpha * w_sign + self.beta * w_res   # (P,C,1,1)

        # (2) Cosine similarity
        x_n = F.normalize(x, dim=1)
        w_n = F.normalize(w_eff, dim=1)
        act = F.conv2d(x_n, w_n)
        b, p, _, _ = act.shape
        act = act.view(b, p, -1)
        k = self.topk_k if self.training else 1
        pooled = act.topk(k, dim=-1).values.mean(-1)
        return self.linear(pooled)
# class Prototypical_multi_binarized(nn.Module):
#     """
#     Binarised‑prototype classifier with an optional 1×1 projection
#     that maps the feature map from C_in → C_proto channels.
#     """
#     def __init__(self,
#                  dim: int,          # channels of the input feature map
#                  num_prototypes: int,
#                  num_classes: int,
#                  topk_k: int = 1):
#         super().__init__()
#         self.topk_k = topk_k
#         self.num_prototypes_total = num_prototypes * num_classes
#         dim_proto = 64

#         # 1×1 projection (C_in → C_proto).  Bias=False keeps it orthonormal‑ish.
#         self.proj = nn.Conv2d(dim, dim_proto, kernel_size=1, bias=False)
#         nn.init.kaiming_uniform_(self.proj.weight, a=math.sqrt(5))

#         # Prototype bank lives in the lower‑dimensional space
#         self.prototype_real = nn.Parameter(
#             torch.randn(self.num_prototypes_total, dim_proto, 1, 1) * 0.02)

#         self.linear = nn.Linear(self.num_prototypes_total, num_classes)

#     # ---------- helpers -----------------------------------------------------
#     @staticmethod
#     def _binarise(x: torch.Tensor) -> torch.Tensor:
#         return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())  # STE

#     # ---------- forward -----------------------------------------------------
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = self.proj(x)                           # (B, dim_proto, H, W)
#         x_norm = F.normalize(x, dim=1)

#         p_bin = self._binarise(self.prototype_real)
#         p_norm = F.normalize(p_bin, dim=1)

#         act = F.conv2d(x_norm, p_norm)             # (B, P_tot, H, W)
#         b, p, _, _ = act.shape
#         act = act.view(b, p, -1)

#         k = self.topk_k if self.training else 1
#         pooled = act.topk(k, dim=-1).values.mean(-1)
#         return self.linear(pooled)
    
# class Prototypical_multi_c(nn.Module):
#     """Same as BinarisedPrototypes but with n‑bit uniform quantisation (default 2‑bits)."""

#     def __init__(self, dim: int, num_prototypes: int, num_classes: int, *, num_bits: int = 2, topk_k: int = 1):
#         super().__init__()
#         self.num_prototypes_total = num_prototypes * num_classes
#         self.num_bits = num_bits
#         self.topk_k = topk_k

#         self.prototype_real = nn.Parameter(torch.randn(self.num_prototypes_total, dim, 1, 1) * 0.02)
#         self.linear = nn.Linear(self.num_prototypes_total, num_classes)

#     # ------------- helpers --------------------------------------------------
#     def _quantise(self, x: torch.Tensor) -> torch.Tensor:
#         """Uniform symmetric quantisation around zero with STE."""
#         n_levels = 2 ** self.num_bits - 1  # e.g. 3 for 2 bits ⇒ {‑1, 0, +1}
#         scale = n_levels / 2
#         x_q = torch.round(x * scale) / scale
#         return x_q + (x - x.detach())  # STE

#     # ------------- forward --------------------------------------------------
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         protos_q = self._quantise(self.prototype_real)
#         x_norm = F.normalize(x, dim=1)
#         p_norm = F.normalize(protos_q, dim=1)
#         activations = F.conv2d(x_norm, p_norm)
#         b, p, _, _ = activations.shape
#         activations = activations.view(b, p, -1)
#         k = self.topk_k if self.training else 1
#         pooled = activations.topk(k, dim=-1).values.mean(-1)
#         return self.linear(pooled)

# class Prototypical_multi(nn.Module):
#     def __init__(
#         self,
#         dim: int,
#         num_prototypes: int,
#         num_classes: int,
#         topk_k: int = 1,
#         add_on_layers_type: str = "upsample",
#         similarity_type: str = "l2",  # "cosine", "lsh", "l2", "dot"
#         lsh_num_bits: int = 64,
#         lsh_num_tables: int = 4,
#     ):
#         super().__init__()
#         self.num_classes = num_classes
#         self.num_prototypes_per_class = num_prototypes
#         self.num_prototypes_total = self.num_prototypes_per_class * self.num_classes
#         self.topk_k = topk_k
#         self.similarity_type = similarity_type
#         self.input_vector_length = 64
#         self.epsilon_val = 1e-4
        
#         # LSH parameters
#         self.lsh_num_bits = lsh_num_bits
#         self.lsh_num_tables = lsh_num_tables
        
#         # Prototype vectors
#         self.prototype_vectors = nn.Parameter(
#             torch.randn(self.num_prototypes_total, dim, 1, 1) * 0.02
#         )
        
#         # Add-on layers
#         if add_on_layers_type == "identity":
#             self.add_on_layers = nn.Identity()
#         elif add_on_layers_type == "upsample":
#             self.add_on_layers = nn.Upsample(scale_factor=2, mode="bilinear")
#         else:
#             raise NotImplementedError(f"Add-on layer type {add_on_layers_type} not implemented")
        
#         # Initialize LSH hyperplanes if using LSH
#         if similarity_type == "lsh":
#             self.register_buffer(
#                 'lsh_hyperplanes',
#                 torch.randn(lsh_num_tables, lsh_num_bits, dim + 2)
#             )
        
#         # Classification layer
#         self.linear = nn.Linear(self.num_prototypes_total, num_classes)
        
#         # Initialize weights
#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.trunc_normal_(m.weight, std=0.02)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)

#     def _add_epsilon_channels(self, x: torch.Tensor, n_eps_channels: int = 2) -> torch.Tensor:
#         """Add epsilon channels to prevent numerical instability."""
#         epsilon_channels = torch.full(
#             (x.shape[0], n_eps_channels, x.shape[2], x.shape[3]),
#             self.epsilon_val,
#             device=x.device,
#             requires_grad=False,
#         )
#         return torch.cat((x, epsilon_channels), dim=1)

#     def cosine_similarity(self, x: torch.Tensor) -> torch.Tensor:
#         """Original cosine similarity calculation."""
#         normalizing_factor = self.prototype_vectors.shape[-1] ** 0.5
        
#         # Add epsilon channels
#         x = self._add_epsilon_channels(x)
        
#         # Normalize input
#         x_length = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True) + self.epsilon_val)
#         x_normalized = (self.input_vector_length * x / x_length) / normalizing_factor
        
#         # Add epsilon channels to prototypes
#         epsilon_channel_p = torch.full(
#             (self.prototype_vectors.shape[0], 2, 1, 1),
#             self.epsilon_val,
#             device=self.prototype_vectors.device,
#             requires_grad=False,
#         )
#         prototypes = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=1)
        
#         # Normalize prototypes
#         prototype_length = torch.sqrt(
#             torch.sum(prototypes**2, dim=1, keepdim=True) + self.epsilon_val
#         )
#         normalized_prototypes = prototypes / (prototype_length + self.epsilon_val)
#         normalized_prototypes /= normalizing_factor
        
#         # Compute cosine similarity via convolution
#         activations = F.conv2d(x_normalized, normalized_prototypes)
#         activations = activations / (self.input_vector_length * 1.01)
        
#         return F.relu(activations)

#     def l2_similarity(self, x: torch.Tensor) -> torch.Tensor:
#         """L2 (Euclidean) distance-based similarity."""
#         # Add epsilon channels
#         x = self._add_epsilon_channels(x)
        
#         # Compute squared norms
#         x_norm_sq = torch.sum(x ** 2, dim=1, keepdim=True)
        
#         # Add epsilon channels to prototypes
#         epsilon_channel_p = torch.full(
#             (self.prototype_vectors.shape[0], 2, 1, 1),
#             self.epsilon_val,
#             device=self.prototype_vectors.device,
#             requires_grad=False,
#         )
#         prototypes = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=1)
#         p_norm_sq = torch.sum(prototypes ** 2, dim=1, keepdim=True)
        
#         # Compute dot product
#         dot_product = F.conv2d(x, prototypes)
        
#         # Compute squared L2 distance
#         l2_distance_sq = x_norm_sq + p_norm_sq - 2 * dot_product
#         l2_distance_sq = torch.clamp(l2_distance_sq, min=0.0)
        
#         # Convert distance to similarity: s = 1 / (1 + d)
#         similarity = 1.0 / (1.0 + torch.sqrt(l2_distance_sq + self.epsilon_val))
        
#         return similarity

#     def dot_product_similarity(self, x: torch.Tensor) -> torch.Tensor:
#         """Simple dot product similarity."""
#         # Add epsilon channels
#         x = self._add_epsilon_channels(x)
        
#         # Add epsilon channels to prototypes
#         epsilon_channel_p = torch.full(
#             (self.prototype_vectors.shape[0], 2, 1, 1),
#             self.epsilon_val,
#             device=self.prototype_vectors.device,
#             requires_grad=False,
#         )
#         prototypes = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=1)
        
#         # Compute dot product via convolution
#         activations = F.conv2d(x, prototypes)
        
#         return F.relu(activations)

#     def lsh_hash(self, features: torch.Tensor) -> torch.Tensor:
#         """Compute LSH hash codes for features."""
#         # features: [batch_size, channels, height, width]
#         batch_size, channels, height, width = features.shape
        
#         # Flatten spatial dimensions
#         features_flat = features.view(batch_size, channels, -1)  # [B, C, H*W]
#         features_flat = features_flat.permute(0, 2, 1)  # [B, H*W, C]
        
#         # Add epsilon channels for stability (matching hyperplane initialization)
#         epsilon_channels = torch.full(
#             (batch_size, height * width, 2),
#             self.epsilon_val,
#             device=features.device
#         )
#         features_with_eps = torch.cat([features_flat, epsilon_channels], dim=-1)
        
#         # Compute hash codes for each table
#         hash_codes = []
#         for table_idx in range(self.lsh_num_tables):
#             # Project features onto hyperplanes
#             projections = torch.matmul(features_with_eps, self.lsh_hyperplanes[table_idx].t())
#             # Convert to binary hash codes
#             hash_code = (projections > 0).float()
#             hash_codes.append(hash_code)
        
#         return torch.stack(hash_codes, dim=1)  # [B, num_tables, H*W, num_bits]
    
#     def lsh_similarity(self, x: torch.Tensor) -> torch.Tensor:
#         """LSH-based approximate similarity calculation."""
#         # DON'T add epsilon channels here - they're handled in lsh_hash
#         batch_size, channels, height, width = x.shape
        
#         # Compute hash codes for input features
#         input_hashes = self.lsh_hash(x)  # [B, num_tables, H*W, num_bits]
        
#         # Compute hash codes for prototypes
#         prototype_features = self.prototype_vectors.squeeze(-1).squeeze(-1)  # [num_prototypes, channels]
        
#         # Add epsilon channels to prototypes (matching hyperplane initialization)
#         epsilon_channels = torch.full(
#             (self.num_prototypes_total, 2),
#             self.epsilon_val,
#             device=prototype_features.device
#         )
#         prototype_features_with_eps = torch.cat([prototype_features, epsilon_channels], dim=-1)
        
#         # Compute prototype hash codes
#         prototype_hashes = []
#         for table_idx in range(self.lsh_num_tables):
#             projections = torch.matmul(prototype_features_with_eps, self.lsh_hyperplanes[table_idx].t())
#             hash_code = (projections > 0).float()
#             prototype_hashes.append(hash_code)
        
#         prototype_hashes = torch.stack(prototype_hashes, dim=0)  # [num_tables, num_prototypes, num_bits]
        
#         # Compute similarities based on hash collisions
#         similarities = torch.zeros(batch_size, self.num_prototypes_total, height, width, device=x.device)
        
#         for h in range(height):
#             for w in range(width):
#                 spatial_idx = h * width + w
#                 input_hash_point = input_hashes[:, :, spatial_idx, :]  # [B, num_tables, num_bits]
                
#                 # Compute Hamming distance between input and all prototypes
#                 for table_idx in range(self.lsh_num_tables):
#                     input_bits = input_hash_point[:, table_idx].unsqueeze(1)  # [B, 1, num_bits]
#                     proto_bits = prototype_hashes[table_idx].unsqueeze(0)     # [1, num_prototypes, num_bits]
                    
#                     # Hamming distance (proportion of differing bits)
#                     hamming_dist = torch.mean((input_bits != proto_bits).float(), dim=-1)  # [B, num_prototypes]
                    
#                     # Convert to similarity: higher for lower distance
#                     table_similarity = 1.0 - hamming_dist
                    
#                     # Accumulate similarities across tables
#                     similarities[:, :, h, w] += table_similarity
        
#         # Average across tables and apply activation
#         similarities = similarities / self.lsh_num_tables
#         return F.relu(similarities)

#     def compute_similarity(self, x: torch.Tensor) -> torch.Tensor:
#         """Compute similarity based on the specified type."""
#         if self.similarity_type == "cosine":
#             return self.cosine_similarity(x)
#         elif self.similarity_type == "l2":
#             return self.l2_similarity(x)
#         elif self.similarity_type == "dot":
#             return self.dot_product_similarity(x)
#         elif self.similarity_type == "lsh":
#             return self.lsh_similarity(x)
#         else:
#             raise ValueError(f"Unknown similarity type: {self.similarity_type}")

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # Apply add-on layers
#         #x = self.add_on_layers(x)
        
#         # Compute prototype activations using selected similarity
#         activations = self.compute_similarity(x)
        
#         # Global pooling with top-k
#         batch_size, num_prototypes = activations.shape[:2]
#         activations = activations.view(batch_size, num_prototypes, -1)
        
#         # Use top-k pooling during training, max pooling during evaluation
#         topk_k = self.topk_k if self.training else 1
#         topk_activations, _ = torch.topk(activations, topk_k, dim=-1)
#         pooled_activations = torch.mean(topk_activations, dim=-1)
        
#         # Classification
#         logits = self.linear(pooled_activations)
#         return logits



# class Prototypical_multi(nn.Module):
#     """Prototypes in a relation space defined on *pairs* of positions."""

#     def __init__(self, dim: int, num_prototypes: int, num_classes: int, *, topk_k, topk_pairs: int = 1024):
#         super().__init__()
#         dim_in = 768
#         dim_relation = 768
#         num_prototypes = 20
#         self.dim_relation = dim_relation
#         self.num_prototypes = num_prototypes
#         self.topk_pairs = topk_pairs

#         # Relation encoder maps concatenated pair (2*dim_in) → dim_relation
#         self.relation_mlp = nn.Sequential(
#             nn.Conv2d(2 * dim_in, dim_relation, kernel_size=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(dim_relation, dim_relation, kernel_size=1),
#         )

#         # Prototype bank in relation space
#         self.prototype_vectors = nn.Parameter(torch.randn(num_prototypes, dim_relation, 1, 1) * 0.02)
#         self.linear = nn.Linear(num_prototypes, num_classes)

#     # ------------- forward --------------------------------------------------
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # x: (B, C, H, W)
#         B, C, H, W = x.shape

#         # Sample pair indices (uniform or heuristic; here uniform random) --------
#         idx_i = torch.randint(H * W, (self.topk_pairs,), device=x.device)
#         idx_j = torch.randint(H * W, (self.topk_pairs,), device=x.device)
#         hi, wi = idx_i.div(W, rounding_mode='floor'), idx_i % W
#         hj, wj = idx_j.div(W, rounding_mode='floor'), idx_j % W

#         # Gather features and build pair tensor ---------------------------------
#         f_i = x[:, :, hi, wi]              # (B, C, P)
#         f_j = x[:, :, hj, wj]              # (B, C, P)
#         pairs = torch.cat([f_i, f_j], dim=1).view(B, 2 * C, self.topk_pairs, 1)  # (B, 2C, P, 1)

#         # Relation features -----------------------------------------------------
#         rel_feat = self.relation_mlp(pairs)          # (B, D, P, 1)

#         # Cosine similarity with relation prototypes ---------------------------
#         rel_feat_n = F.normalize(rel_feat, dim=1)
#         proto_n = F.normalize(self.prototype_vectors, dim=1)
#         activations = F.conv2d(rel_feat_n, proto_n).squeeze(-1)   # (B, P_proto, P_pairs)
#         pooled = activations.max(dim=-1).values                   # (B, P_proto)

#         return self.linear(pooled)