import torch
import torch.nn.functional as F

from detectron2.modeling import Backbone


class Dinov2(Backbone):

    def __init__(
        self, 
        vit_size, 
        img_size,
        freeze_at=-1,
        out_feature="last_blk", 
    ):
        super().__init__()

        if out_feature != "last_blk":
            raise NotImplementedError

        VIT_SIZE_2_FEAT_VECT_DIM = {"s": 384, "b": 768, "l": 1024, "g": 1536}
        if vit_size not in VIT_SIZE_2_FEAT_VECT_DIM.keys():
            raise Exception
        self._embed_dim = VIT_SIZE_2_FEAT_VECT_DIM[vit_size]

        assert isinstance(img_size, int)    
        img_h, img_w = img_size, img_size
        self.PATCH_SIZE = 16
        assert img_h % self.PATCH_SIZE == img_w % self.PATCH_SIZE == 0 
        self._img_h, self._img_w = img_h, img_w
        
        self._out_feature_channels = {out_feature: self._embed_dim}
        self._out_feature_strides = {out_feature: self.PATCH_SIZE}
        self._out_features = [out_feature]

        self._dinov2 = torch.hub.load(
            "facebookresearch/dinov2", f"dinov2_vit{vit_size}14"
        )

        # interpolate patch embedding filter from 14x14 to 16x16
        self._dinov2.patch_embed.proj.weight = torch.nn.Parameter(
            F.interpolate(
                self._dinov2.patch_embed.proj.weight, 
                (self.PATCH_SIZE, self.PATCH_SIZE), 
                mode="bicubic", align_corners=False
            )
        )
        # adjust parameters
        self._dinov2.patch_embed.img_size = self._img_h, self._img_w
        self._dinov2.patch_embed.patch_size = self.PATCH_SIZE, self.PATCH_SIZE
        self._dinov2.patch_embed.patches_resolution = (
            self._img_h // self.PATCH_SIZE, self._img_w // self.PATCH_SIZE
        )
        self._dinov2.patch_embed.num_patches = \
            self._img_h // self.PATCH_SIZE * self._img_w // self.PATCH_SIZE
        self._dinov2.patch_embed.proj.kernel_size = self._dinov2.patch_embed.patch_size
        self._dinov2.patch_embed.proj.stride = self._dinov2.patch_embed.patch_size
        self._dinov2.patch_size = self.PATCH_SIZE

        assert isinstance(freeze_at, int)
        if freeze_at == -1:
            # everything freezed
            for params in self._dinov2.parameters():
                params.requires_grad = False
        elif freeze_at == 0:
            # everything unfreezed
            pass
        elif freeze_at <= len(self._dinov2.blocks):
            # freeze up to freeze_at-th block
            for params in self._dinov2.patch_embed.parameters():
                params.required_grad = False
            for bl in self._dinov2.blocks[:freeze_at]:
                for params in bl.parameters():
                    params.requires_grad = False
            if freeze_at == len(self._dinov2.blocks):
                for params in self._dinov2.norm.parameters():
                    params.requires_grad = False
        else:
            raise ValueError
            

    def forward(self, x):
        b_size, _, img_h, img_w = x.shape 
        assert img_h == self._img_h and img_w == self._img_w

        n_tokens_h, n_tokens_w = img_h // self.PATCH_SIZE, img_w // self.PATCH_SIZE

        features = self._dinov2.forward_features(x)["x_norm_patchtokens"]

        assert features.ndim == 3 and features.shape[2]  == self._embed_dim
        features = features.reshape(
            b_size, n_tokens_h, n_tokens_w, self._embed_dim
        )
        outputs = {self._out_features[0]: features.permute(0, 3, 1, 2)}

        return outputs


